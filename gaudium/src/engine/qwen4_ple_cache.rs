//! Exclusive hot-row caches. The checkpoint remains authoritative for every row.
use super::qwen4_ple::splitmix64;

pub(super) const ROW: usize = 256;
const WIDTH: usize = 1 << 20;
const WITNESSES: usize = 1 << 17;
const RAM_MIN: u8 = 2;
const HBM_MIN: u8 = 3;
pub(super) const MAX_PROMOTIONS: usize = 64;
// Includes the sketch, exact repeat witnesses, and allocator/page rounding for all fixed arrays.
pub(super) const FIXED: u64 = (2 * WIDTH + 8 * WITNESSES + 128 * 1024) as u64;
// One 24-byte Clock slot, a four-byte free-list entry and up to four bucket bytes.
// The fixed-size directory never grows or rehashes while serving.
pub(super) const SLOT_META: u64 = 32;

struct Sketch {
    words: Vec<u64>,
    witness: Vec<u64>,
    width: usize,
    accesses: u64,
    window: u64,
    halvings: u64,
}

impl Sketch {
    fn new(width: usize, witnesses: usize, window: u64) -> Self {
        Self {
            words: vec![0; width / 4],
            witness: vec![0; witnesses],
            width,
            accesses: 0,
            window,
            halvings: 0,
        }
    }
    fn cells(&self, row: u32) -> [(usize, u32); 4] {
        std::array::from_fn(|lane| {
            let hash = splitmix64(u64::from(row) ^ (lane as u64).wrapping_mul(0x9e3779b97f4a7c15));
            let c = lane * self.width + (hash as usize & (self.width - 1));
            (c / 16, ((c % 16) * 4) as u32)
        })
    }
    fn estimate(&self, row: u32) -> u8 {
        self.cells(row)
            .iter()
            .map(|&(i, s)| ((self.words[i] >> s) & 15) as u8)
            .min()
            .unwrap()
    }
    fn record(&mut self, row: u32) -> u8 {
        if self.accesses == self.window {
            for w in &mut self.words {
                *w = (*w >> 1) & 0x7777_7777_7777_7777;
            }
            self.halvings += 1;
            self.accesses = 0;
        }
        self.accesses += 1;
        let mut min = 15;
        for (i, s) in self.cells(row) {
            let n = ((self.words[i] >> s) & 15) as u8;
            if n < 15 {
                self.words[i] += 1u64 << s;
            }
            min = min.min((n + 1).min(15));
        }
        min
    }
    /// Four sketch collisions can inflate even the first observation. A tagged
    /// witness can forget a repeat on collision, but can never invent one.
    // TODO(rusty-bends-overhaul): a matching full row tag witnesses every qualifying repeat.
    fn witnessed(&mut self, row: u32) -> u8 {
        let i = splitmix64(u64::from(row)) as usize & (self.witness.len() - 1);
        let tag = (u64::from(row) + 1) << 2;
        let old = self.witness[i];
        let n = if old & !3 == tag {
            ((old & 3) + 1).min(3)
        } else {
            1
        };
        self.witness[i] = tag | n;
        n as u8
    }
}

#[derive(Clone, Copy, Default)]
struct Slot {
    row: u32,
    referenced: bool,
    next: u32,
    step: u64,
}

struct Clock {
    buckets: Vec<u32>,
    slots: Vec<Slot>,
    free: Vec<u32>,
    capacity: usize,
    hand: usize,
}

impl Clock {
    fn new(capacity: usize) -> Result<Self, String> {
        let buckets = vec![0; capacity.div_ceil(4).max(1).next_power_of_two()];
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(capacity)
            .map_err(|e| format!("PLE clock slots: {e}"))?;
        let mut free = Vec::new();
        free.try_reserve_exact(capacity)
            .map_err(|e| format!("PLE clock free slots: {e}"))?;
        Ok(Self {
            buckets,
            slots,
            free,
            capacity,
            hand: 0,
        })
    }
    fn bucket(&self, row: u32) -> usize {
        splitmix64(row.into()) as usize & (self.buckets.len() - 1)
    }
    fn find(&self, row: u32) -> Option<u32> {
        let mut link = self.buckets[self.bucket(row)];
        while link != 0 {
            let i = link - 1;
            let s = &self.slots[i as usize];
            if s.row == row {
                return Some(i);
            }
            link = s.next;
        }
        None
    }
    fn unlink(&mut self, row: u32) -> Option<u32> {
        let bucket = self.bucket(row);
        let mut link = self.buckets[bucket];
        let mut prev: Option<usize> = None;
        while link != 0 {
            let i = link - 1;
            let slot = self.slots[i as usize];
            if slot.row == row {
                if let Some(p) = prev {
                    self.slots[p].next = slot.next;
                } else {
                    self.buckets[bucket] = slot.next;
                }
                return Some(i);
            }
            prev = Some(i as usize);
            link = slot.next;
        }
        None
    }
    fn touch(&mut self, row: u32, step: u64) -> Option<u32> {
        let i = self.find(row)?;
        self.slots[i as usize].referenced = true;
        self.slots[i as usize].step = step;
        Some(i)
    }
    fn remove(&mut self, row: u32) {
        if let Some(i) = self.unlink(row) {
            self.free.push(i);
        }
    }
    // TODO(rusty-bends-overhaul): every published index names its row until the step finishes.
    fn insert(
        &mut self,
        row: u32,
        freq: u8,
        sketch: &Sketch,
        step: u64,
    ) -> Option<(u32, Option<u32>)> {
        if self.capacity == 0 {
            return None;
        }
        let mut evicted = None;
        let index = if let Some(i) = self.free.pop() {
            i as usize
        } else if self.slots.len() < self.capacity {
            self.slots.push(Slot::default());
            self.slots.len() - 1
        } else {
            // Bounded sweep keeps a decode step independent of a multi-million-row cache's size.
            let mut chosen = None;
            for _ in 0..(2 * self.capacity).min(128) {
                let i = self.hand;
                self.hand = (i + 1) % self.capacity;
                let s = &mut self.slots[i];
                if step != 0 && s.step == step {
                    continue;
                }
                if s.referenced {
                    s.referenced = false;
                    continue;
                }
                if freq > sketch.estimate(s.row) {
                    chosen = Some(i);
                }
                break;
            }
            let i = chosen?;
            evicted = Some(self.slots[i].row);
            self.unlink(self.slots[i].row);
            i
        };
        let bucket = self.bucket(row);
        self.slots[index] = Slot {
            next: self.buckets[bucket],
            row,
            referenced: true,
            step,
        };
        self.buckets[bucket] = index as u32 + 1;
        Some((index as u32, evicted))
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Stats {
    pub hbm_hits: u64,
    pub max_hbm_slot: u32,
    pub ram_hits: u64,
    pub nvme_hits: u64,
    pub cold_skips: u64,
    pub ram_admissions: u64,
    pub ram_rejections: u64,
    pub hbm_promotions: u64,
    pub hbm_rejections: u64,
    pub ram_evictions: u64,
    pub hbm_evictions: u64,
    pub sketch_halvings: u64,
}

#[derive(Default)]
pub(super) struct Batch {
    pub host: Vec<u8>,
    pub indices: Vec<i32>,
    /// (packed source row, device slot); each source stays pinned until the stream drains.
    pub uploads: Vec<(usize, u32)>,
}

pub(super) struct HotCache {
    sketch: Sketch,
    hbm: Clock,
    ram: Clock,
    data: Vec<u8>,
    step: u64,
    pub stats: Stats,
}

impl HotCache {
    pub fn new(hbm: usize, ram: usize) -> Result<Self, String> {
        let bytes = ram.checked_mul(ROW).ok_or("PLE RAM size overflow")?;
        // The OS supplies zero pages lazily. Access only initialized slots.
        let data = vec![0u8; bytes];
        Ok(Self {
            sketch: Sketch::new(WIDTH, WITNESSES, 8 * (hbm + ram).max(65536) as u64),
            hbm: Clock::new(hbm)?,
            ram: Clock::new(ram)?,
            data,
            step: 0,
            stats: Stats::default(),
        })
    }
    fn admit_ram(&mut self, row: u32, freq: u8, bytes: &[u8]) {
        if self.ram.capacity == 0 {
            return;
        }
        if let Some((i, victim)) = self.ram.insert(row, freq, &self.sketch, 0) {
            let off = i as usize * ROW;
            self.data[off..off + ROW].copy_from_slice(bytes);
            self.stats.ram_admissions += 1;
            self.stats.ram_evictions += u64::from(victim.is_some());
        } else {
            self.stats.ram_rejections += 1;
        }
    }
    #[cfg(test)]
    fn lookup(
        &mut self,
        rows: &[u32],
        read: impl Fn(u32, &mut [u8]) -> Result<(), String>,
        promotion_limit: usize,
    ) -> Result<Batch, String> {
        self.lookup_prefetched(rows, |_| {}, read, promotion_limit)
    }

    pub fn lookup_prefetched(
        &mut self,
        rows: &[u32],
        mut prefetch: impl FnMut(u32),
        read: impl Fn(u32, &mut [u8]) -> Result<(), String>,
        promotion_limit: usize,
    ) -> Result<Batch, String> {
        self.step = self.step.checked_add(1).ok_or("PLE cache step overflow")?;
        for &row in rows {
            self.hbm.touch(row, self.step);
        }
        let mut batch = Batch {
            host: vec![0; rows.len() * ROW],
            indices: Vec::with_capacity(rows.len()),
            uploads: Vec::new(),
        };
        // Bound lookahead on large prefills. Probe without touching the clocks or sketch.
        // A promotion or eviction can still change the actual hits within this window.
        const WINDOW: usize = 128;
        for (k, &row) in rows.iter().enumerate() {
            if k.is_multiple_of(WINDOW) {
                for &r in rows[k..].iter().take(WINDOW) {
                    if self.hbm.find(r).is_none() && self.ram.find(r).is_none() {
                        prefetch(r);
                    }
                }
            }
            let freq = self.sketch.record(row);
            let repeats = self.sketch.witnessed(row);
            if let Some(slot) = self.hbm.touch(row, self.step) {
                self.stats.hbm_hits += 1;
                self.stats.max_hbm_slot = self.stats.max_hbm_slot.max(slot);
                batch.indices.push(slot as i32);
                continue;
            }
            let dst = &mut batch.host[k * ROW..(k + 1) * ROW];
            let ram = self.ram.touch(row, 0);
            if let Some(slot) = ram {
                let off = slot as usize * ROW;
                dst.copy_from_slice(&self.data[off..off + ROW]);
                self.stats.ram_hits += 1;
            } else {
                read(row, dst)?;
                self.stats.nvme_hits += 1;
            }
            let mut index = -1;
            if repeats >= HBM_MIN && freq >= HBM_MIN && self.hbm.capacity > 0 {
                let promoted = (batch.uploads.len() < promotion_limit)
                    .then(|| self.hbm.insert(row, freq, &self.sketch, self.step))
                    .flatten();
                if let Some((slot, victim)) = promoted {
                    self.ram.remove(row);
                    batch.uploads.push((k, slot));
                    index = slot as i32;
                    self.stats.hbm_promotions += 1;
                    if let Some(old) = victim {
                        self.stats.hbm_evictions += 1;
                        let old_freq = self.sketch.estimate(old);
                        if self.ram.capacity > 0 && old_freq >= RAM_MIN {
                            let mut bytes = [0; ROW];
                            read(old, &mut bytes)?;
                            self.admit_ram(old, old_freq, &bytes);
                        }
                    }
                } else {
                    self.stats.hbm_rejections += 1;
                }
            }
            if index < 0 && ram.is_none() {
                if repeats < 2 || freq < RAM_MIN {
                    self.stats.cold_skips += 1;
                } else {
                    self.admit_ram(row, freq, dst);
                }
            }
            batch.indices.push(index);
        }
        self.stats.sketch_halvings = self.sketch.halvings;
        Ok(batch)
    }
    // A failed lookup or DMA may have published slots whose data never reached the
    // device. Invalidate them before any later lookup can use the aborted step.
    pub fn invalidate_device(&mut self) {
        self.hbm.buckets.fill(0);
        self.hbm.slots.clear();
        self.hbm.free.clear();
        self.hbm.hand = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn read(r: u32, dst: &mut [u8]) -> Result<(), String> {
        for (i, b) in dst.iter_mut().enumerate() {
            *b = (r.wrapping_mul(31) as usize + i) as u8;
        }
        Ok(())
    }
    #[test]
    fn packed_histogram() {
        let mut s = Sketch::new(16, 8, 20);
        for n in 1..=20 {
            assert_eq!(s.record(8), n.min(15));
            assert_eq!(s.estimate(8), n.min(15));
        }
        s.record(9);
        assert_eq!(s.estimate(8), 7);
        assert_eq!(s.halvings, 1);
    }
    #[test]
    fn prefetch_skips_both_tiers_and_preserves_promotions_across_windows() {
        let mut plain = HotCache::new(4, 5).unwrap();
        let mut ahead = HotCache::new(4, 5).unwrap();
        for cache in [&mut plain, &mut ahead] {
            cache.lookup(&[1, 1, 1, 2, 2], read, MAX_PROMOTIONS).unwrap();
            assert!(cache.hbm.find(1).is_some() && cache.ram.find(2).is_some());
        }
        let mut advised = Vec::new();
        let mut rows = vec![1, 2, 3];
        rows.extend((0..400).map(|i| 3 + (i / 3) % 37));
        for _ in 0..3 {
            let a = plain.lookup(&rows, read, MAX_PROMOTIONS).unwrap();
            let b = ahead
                .lookup_prefetched(&rows, |r| advised.push(r), read, MAX_PROMOTIONS)
                .unwrap();
            assert_eq!(a.indices, b.indices);
            assert_eq!(a.uploads, b.uploads);
            assert_eq!(a.host, b.host);
            assert_eq!(plain.stats.nvme_hits, ahead.stats.nvme_hits);
            assert_eq!(plain.stats.ram_hits, ahead.stats.ram_hits);
            assert_eq!(plain.stats.hbm_hits, ahead.stats.hbm_hits);
        }
        assert_eq!(advised[0], 3);
        assert!(advised.contains(&39));
    }

    #[test]
    fn multi_hit_eviction_and_step_pins() {
        let mut c = HotCache::new(1, 1).unwrap();
        assert!(c
            .lookup(&[1], read, MAX_PROMOTIONS)
            .unwrap()
            .uploads
            .is_empty());
        assert!(c.ram.free.len() == c.ram.slots.len());
        assert!(c
            .lookup(&[1], read, MAX_PROMOTIONS)
            .unwrap()
            .uploads
            .is_empty());
        assert!(c.ram.find(1).is_some());
        assert_eq!(
            c.lookup(&[1], read, MAX_PROMOTIONS).unwrap().uploads,
            [(0, 0)]
        );
        assert!(c.ram.free.len() == c.ram.slots.len());
        c.lookup(&[2, 2, 2], read, MAX_PROMOTIONS).unwrap(); // equal frequency loses
        assert!(c.hbm.find(1).is_some());
        let b = c.lookup(&[1, 2, 2, 2], read, MAX_PROMOTIONS).unwrap();
        assert_eq!(b.indices, [0, -1, -1, -1]);
        let b = c.lookup(&[2], read, MAX_PROMOTIONS).unwrap();
        assert_eq!(b.uploads, [(0, 0)]);
        assert!(c.ram.find(1).is_some());
    }
    #[test]
    fn collisions_cannot_invent_repeats() {
        let mut c = HotCache::new(4, 4).unwrap();
        c.sketch = Sketch::new(16, 8, u64::MAX);
        c.sketch.words.fill(u64::MAX);
        assert_eq!(c.sketch.estimate(73), 15);
        for n in 1..=3 {
            let batch = c.lookup(&[73], read, MAX_PROMOTIONS).unwrap();
            assert_eq!(c.ram.find(73).is_some(), n == 2);
            assert_eq!(batch.uploads.len(), usize::from(n == 3));
        }
    }

    #[test]
    fn one_step_bounds_promotions_and_invalidated_slots_are_reread() {
        let mut c = HotCache::new(96, 96).unwrap();
        let rows: Vec<_> = (0..96).collect();
        for _ in 0..2 {
            assert!(c
                .lookup(&rows, read, MAX_PROMOTIONS)
                .unwrap()
                .uploads
                .is_empty());
        }
        let batch = c.lookup(&rows, read, MAX_PROMOTIONS).unwrap();
        assert_eq!(batch.uploads.len(), MAX_PROMOTIONS);
        assert_eq!(c.stats.hbm_hits, 0);
        c.invalidate_device();
        let retry = c.lookup(&rows, read, MAX_PROMOTIONS).unwrap();
        assert_eq!(retry.uploads.len(), MAX_PROMOTIONS);
        assert_eq!(c.stats.hbm_hits, 0);
        for &(k, _) in &retry.uploads {
            let mut expected = [0; ROW];
            read(rows[k], &mut expected).unwrap();
            assert_eq!(&retry.host[k * ROW..(k + 1) * ROW], expected);
        }
    }
    #[test]
    fn scan_cannot_admit_or_promote_new_rows() {
        let mut c = HotCache::new(16, 32).unwrap();
        for key in 0..48 {
            for _ in 0..(3 + 48 / (key + 1)) {
                c.lookup(&[key], read, MAX_PROMOTIONS).unwrap();
            }
        }
        let before = c.stats;
        let resident: Vec<u32> = (0..48)
            .filter(|&k| c.hbm.find(k).is_some() || c.ram.find(k).is_some())
            .collect();
        for key in 100..100100 {
            c.lookup(&[key], read, MAX_PROMOTIONS).unwrap();
        }
        assert_eq!(c.stats.ram_admissions, before.ram_admissions);
        assert_eq!(c.stats.hbm_promotions, before.hbm_promotions);
        assert_eq!(c.stats.cold_skips - before.cold_skips, 100000);
        assert!(resident
            .iter()
            .all(|k| c.hbm.find(*k).is_some() || c.ram.find(*k).is_some()));
    }
}
