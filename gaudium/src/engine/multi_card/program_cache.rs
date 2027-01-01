//! Shared model-agnostic prepared-program LRU cache and context-length bucketing.
//!
//! Used by both `Pipeline` and `TensorSplit` multi-card layouts (and `N = 1`) across Direct-SCAL
//! families so prepared `PreparedDag` bundles are compiled once per `(lane, width, ctx_bucket, ...)`
//! and reused across steps while enforcing explicit command-pool eviction and teardown release.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

use super::sram_guard::SramFlightGuard;

/// Verifies that no device program is currently in flight on this card before releasing
/// SCAL command-pool pages from any [`PreparedProgramCache`].
///
/// Fails closed when [`SramFlightGuard::is_idle`] is `false` so asynchronous or overlapping
/// submissions can never have their backing command pages freed while hardware reads them.
// TODO(proof #1217): `ensure_idle_for_eviction(guard).is_ok()` iff `guard.is_idle()`.
pub fn ensure_idle_for_eviction(guard: &SramFlightGuard) -> Result<(), String> {
    if guard.is_idle() {
        Ok(())
    } else {
        Err(format!(
            "refusing command-page eviction while {} program(s) are in flight on this card",
            guard.in_flight_count()
        ))
    }
}

/// Default maximum cached stage programs per card (at ~80 command pages per Flash stage entry,
/// 48 entries use ~3,840 / 32,206 pages = ~12% of pool, covering 4 lanes x T∈{1,2,3,4} at ctx=512,
/// 4 lanes x T∈{1,4} at ctx∈{2048,8192}, plus 16 slots of headroom for long-context buckets).
pub const DEFAULT_CACHE_CAPACITY: usize = 48;

/// Minimum free SCAL shared command pages required before compiling a new cached program;
/// callers evict LRU entries cleanly via [`PreparedProgramCache::evict_lru`] when below this.
pub const MIN_FREE_CMD_PAGES_FOR_COMPILE: usize = 4_096;

/// Power-of-2 context-length buckets up to 1,048,576 tokens (keeps cache size tiny while
/// avoiding per-token recompilation of dynamic-masking search/attention graphs).
pub const CTX_BUCKETS: [u32; 9] = [
    512,
    2_048,
    8_192,
    32_768,
    65_536,
    131_072,
    262_144,
    524_288,
    1_048_576,
];

/// Maps `active_tokens = cur_pos + sub_rows` to the smallest valid power-of-2 bucket
/// `<= capacity_len` (always a multiple of 128).
// TODO(proof #1217): `active_tokens <= bucket <= capacity_len` and `bucket % 128 == 0`.
pub fn ctx_bucket_for(active_tokens: u64, capacity_len: u32) -> Result<u32, String> {
    if active_tokens == 0 || active_tokens > u64::from(capacity_len) {
        return Err(format!(
            "active_tokens {active_tokens} out of bounds for capacity_len {capacity_len}"
        ));
    }
    let want = active_tokens as u32;
    for &b in &CTX_BUCKETS {
        let clamped = b.min(capacity_len);
        if clamped >= want {
            return Ok(clamped);
        }
    }
    Ok(capacity_len)
}

/// Telemetry counters for [`PreparedProgramCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProgramCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub entries: usize,
}

// A common sequence orders the two LRUs sharing a command pool. Only the order matters.
static USES: AtomicU64 = AtomicU64::new(0);

/// Model-agnostic bounded LRU cache of prepared device programs with explicit release callbacks
/// and reference-counted active-entry pins.
///
/// Safety invariant: every evicted or replaced entry is passed to `release_one`, no pinned or
/// spared entry is evicted while protected, and [`PreparedProgramCache::release_all`] releases
/// every remaining entry before `DagSession::close`.
// TODO(proof #1217): `entries.len() <= capacity`, `order.len() == entries.len()`,
// no key with `pins[k] > 0` or in `spare` is evicted by LRU/room/unpinned release or replaced by
// `try_insert_miss`, and every inserted `V` is released exactly once via `release_one` on
// eviction, replacement, or close.
pub struct PreparedProgramCache<K: Ord + Clone, V> {
    capacity: usize,
    entries: BTreeMap<K, V>,
    order: VecDeque<(K, u64)>,
    pins: BTreeMap<K, u32>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl<K: Ord + Clone, V> PreparedProgramCache<K, V> {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: BTreeMap::new(),
            order: VecDeque::new(),
            pins: BTreeMap::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Reference-counted pin protecting `key` from LRU eviction, cross-cache `make_room`,
    /// `release_unpinned`, and replacement by `try_insert_miss` across re-entrant scopes
    /// (e.g., an active prefill segment or MoE pass interrupted by a writing step).
    pub fn pin(&mut self, key: K) -> u32 {
        let count = self.pins.entry(key).or_insert(0);
        *count = count.checked_add(1).expect("program cache pin count overflow");
        *count
    }

    /// Decrements the pin count for `key`, returning `true` if `key` was pinned and `false` if
    /// no pin was held.
    pub fn unpin(&mut self, key: K) -> bool {
        let Some(count) = self.pins.get_mut(&key) else {
            return false;
        };
        if *count <= 1 {
            self.pins.remove(&key);
        } else {
            *count -= 1;
        }
        true
    }

    /// Returns whether `key` currently holds at least one active pin.
    pub fn is_pinned(&self, key: &K) -> bool {
        self.pins.get(key).copied().unwrap_or(0) > 0
    }

    /// Number of distinct keys currently pinned in this cache.
    pub fn pinned_count(&self) -> usize {
        self.pins.len()
    }

    fn is_protected(&self, key: &K, spare: &[K]) -> bool {
        self.is_pinned(key) || spare.contains(key)
    }

    pub fn stats(&self) -> ProgramCacheStats {
        ProgramCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            entries: self.entries.len(),
        }
    }

    pub fn contains(&self, key: &K) -> bool {
        self.entries.contains_key(key)
    }

    /// Read-only lookup without mutating LRU order (allows borrowing multiple resident entries
    /// simultaneously for a joined `run_sequence`).
    pub fn get_ref(&self, key: &K) -> Option<&V> {
        self.entries.get(key)
    }

    /// Inspect resident programs without touching their age or counting a cache hit.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries.iter()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Removes and returns `key` if resident and currently unpinned (`!self.is_pinned(key)`),
    /// preserving `order.len() == entries.len()` without incrementing `evictions` (used to roll
    /// back an incomplete optional secondary-width prewarm batch).
    pub fn remove_if_unpinned(&mut self, key: &K) -> Option<V> {
        if self.is_pinned(key) || !self.entries.contains_key(key) {
            return None;
        }
        self.order.retain(|(k, _)| k != key);
        self.entries.remove(key)
    }

    /// Evicts the least-recently-used entry via `release_one`, returning `true` if one was evicted.
    pub fn evict_lru(&mut self, release_one: impl FnMut(V)) -> bool {
        self.evict_lru_sparing(&[], release_one)
    }

    /// The same, but never evicts any pinned entry or any entry of `spare`: the programs a launch
    /// or re-entrant scope runs together.
    // TODO(proof #1217): no entry in `spare` or `self.pins` is evicted; `false` iff no
    // unprotected entry is left.
    pub fn evict_lru_sparing(&mut self, spare: &[K], release_one: impl FnMut(V)) -> bool {
        self.evict_matching(spare, |_| true, release_one)
    }

    fn evict_matching(
        &mut self,
        spare: &[K],
        matches: impl Fn(&K) -> bool,
        mut release_one: impl FnMut(V),
    ) -> bool {
        let Some(at) = self.order.iter().position(|(k, _)| !self.is_protected(k, spare) && matches(k)) else {
            return false;
        };
        let Some(evict_v) = self.order.remove(at).and_then(|(k, _)| self.entries.remove(&k)) else {
            return false;
        };
        self.evictions += 1;
        release_one(evict_v);
        true
    }

    fn evict_matching_entry(
        &mut self,
        spare: &[K],
        matches: impl Fn(&K, &V) -> bool,
        mut release_one: impl FnMut(V),
    ) -> bool {
        let Some(at) = self.order.iter().position(|(k, _)| {
            !self.is_protected(k, spare) && self.entries.get(k).is_some_and(|v| matches(k, v))
        }) else {
            return false;
        };
        let Some(evict_v) = self.order.remove(at).and_then(|(k, _)| self.entries.remove(&k)) else {
            return false;
        };
        self.evictions += 1;
        release_one(evict_v);
        true
    }

    /// Like [`Self::make_room_if_idle`], evicting only unprotected entries satisfying `matches`
    /// in LRU order until `room(on)` holds. Entries where `matches` is `false` remain untouched.
    // TODO(proof #1217): only idle, unpinned, unspared entries with `matches(k, v)` are evicted,
    // each released exactly once via `release_one`.
    pub fn make_room_matching_if_idle<S>(
        &mut self,
        flight: &SramFlightGuard,
        spare: &[K],
        matches: impl Fn(&K, &V) -> bool,
        on: &mut S,
        room: impl Fn(&S) -> bool,
        mut release_one: impl FnMut(&mut S, V),
    ) -> Result<bool, String> {
        if room(on) {
            return Ok(true);
        }
        ensure_idle_for_eviction(flight)?;
        while !room(on) {
            if !self.evict_matching_entry(spare, &matches, |v| release_one(on, v)) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Evicts the least recently used unprotected programs, never a pinned key or one of `spare`,
    /// until `room` holds. `false`: this cache has none left to give up and there is still no
    /// room. `on`: what the programs live on.
    pub fn make_room<S>(
        &mut self,
        spare: &[K],
        on: &mut S,
        room: impl Fn(&S) -> bool,
        mut release_one: impl FnMut(&mut S, V),
    ) -> bool {
        while !room(on) {
            if !self.evict_lru_sparing(spare, |v| release_one(on, v)) {
                return false;
            }
        }
        true
    }

    /// Like [`Self::make_room`], but fails closed via [`ensure_idle_for_eviction`] before freeing
    /// any entry whenever `room(on)` does not already hold. When `room(on)` already holds, returns
    /// `Ok(true)` without evicting.
    pub fn make_room_if_idle<S>(
        &mut self,
        flight: &SramFlightGuard,
        spare: &[K],
        on: &mut S,
        room: impl Fn(&S) -> bool,
        release_one: impl FnMut(&mut S, V),
    ) -> Result<bool, String> {
        if room(on) {
            return Ok(true);
        }
        ensure_idle_for_eviction(flight)?;
        Ok(self.make_room(spare, on, room, release_one))
    }

    fn oldest(&self, spare: &[K]) -> Option<u64> {
        self.order.iter().find(|(k, _)| !self.is_protected(k, spare)).map(|&(_, age)| age)
    }

    /// Reclaim pages from the older of two caches' eligible entries. A tile can cycle through
    /// every expert block without ever reusing one if only the expert cache makes room.
    // TODO(proof #1217): only idle, unpinned, unspared entries leave, exactly once each.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn make_room_by_age_if_idle<S, L: Ord + Clone, W>(
        &mut self,
        other: &mut PreparedProgramCache<L, W>,
        flight: &SramFlightGuard,
        spare: &[K],
        spare_other: &[L],
        on: &mut S,
        room: impl Fn(&S) -> bool,
        mut release: impl FnMut(&mut S, V),
        mut release_other: impl FnMut(&mut S, W),
    ) -> Result<bool, String> {
        if room(on) {
            return Ok(true);
        }
        ensure_idle_for_eviction(flight)?;
        loop {
            let evicted = match (self.oldest(spare), other.oldest(spare_other)) {
                (None, None) => return Ok(false),
                (Some(a), b) if b.is_none_or(|age| a < age) => {
                    self.evict_lru_sparing(spare, |v| release(on, v))
                }
                _ => other.evict_lru_sparing(spare_other, |v| release_other(on, v)),
            };
            if !evicted || room(on) {
                return Ok(evicted);
            }
        }
    }

    /// Releases every resident entry that is neither pinned nor in `spare`, returning the number
    /// of evicted entries (`0` iff every resident entry is protected).
    pub fn release_unpinned(&mut self, spare: &[K], mut release_one: impl FnMut(V)) -> usize {
        let mut count = 0usize;
        while self.evict_lru_sparing(spare, &mut release_one) {
            count += 1;
        }
        count
    }

    /// Like [`Self::release_unpinned`], failing closed via [`ensure_idle_for_eviction`] before
    /// releasing any unprotected entry. Returns `Ok(0)` without error when no unprotected entry
    /// exists to release.
    pub fn release_unpinned_if_idle(
        &mut self,
        flight: &SramFlightGuard,
        spare: &[K],
        release_one: impl FnMut(V),
    ) -> Result<usize, String> {
        if !self.order.iter().any(|(k, _)| !self.is_protected(k, spare)) {
            return Ok(0);
        }
        ensure_idle_for_eviction(flight)?;
        Ok(self.release_unpinned(spare, release_one))
    }

    /// Releases every unpinned entry for which `should_release(key, val)` returns `true`, failing
    /// closed when `flight` reports in-flight work. Retains all non-matching entries and their LRU
    /// order untouched.
    // TODO(proof #1217): releases only idle, unpinned entries matching `should_release`, each once,
    // keeping `order.len() == entries.len()` and leaving all other entries and pins intact.
    #[cfg(any(test, feature = "rapid-stage"))]
    pub fn release_matching_if_idle<S>(
        &mut self,
        flight: &SramFlightGuard,
        on: &mut S,
        mut should_release: impl FnMut(&K, &V) -> bool,
        mut release_one: impl FnMut(&mut S, V),
    ) -> Result<usize, String> {
        let mut to_remove = Vec::new();
        for (k, _) in &self.order {
            if !self.is_pinned(k) {
                if let Some(v) = self.entries.get(k) {
                    if should_release(k, v) {
                        to_remove.push(k.clone());
                    }
                }
            }
        }
        if to_remove.is_empty() {
            return Ok(0);
        }
        ensure_idle_for_eviction(flight)?;
        let remove_set: std::collections::BTreeSet<&K> = to_remove.iter().collect();
        self.order.retain(|(k, _)| !remove_set.contains(k));
        let mut released = 0usize;
        for k in to_remove {
            if let Some(v) = self.entries.remove(&k) {
                self.evictions += 1;
                release_one(on, v);
                released += 1;
            }
        }
        Ok(released)
    }

    /// Marks `key` as most-recently-used without counting a hit; `false` when it is not resident.
    pub fn keep(&mut self, key: &K) -> bool {
        let resident = self.contains(key);
        if resident {
            self.touch(key.clone());
        }
        resident
    }

    /// Marks `key` as most-recently-used and returns `&V`, incrementing `hits`.
    pub fn get_hit(&mut self, key: &K) -> Option<&V> {
        if self.entries.contains_key(key) {
            self.hits += 1;
            self.touch(key.clone());
            self.entries.get(key)
        } else {
            None
        }
    }

    /// On count pressure prefer the oldest eligible matching victim, falling back to normal LRU.
    /// An existing key follows the usual replacement rules even at capacity.
    // TODO(proof #1217): every release is idle and unprotected, and failure returns the
    // incoming value without changing any resident program, age or counter.
    pub(crate) fn try_insert_preferring_if_idle(
        &mut self,
        flight: &SramFlightGuard,
        key: K,
        value: V,
        spare: &[K],
        prefer_evict: impl Fn(&K) -> bool,
        mut release_one: impl FnMut(V),
    ) -> Result<&V, (V, String)> {
        let replacing = self.contains(&key);
        if replacing || self.entries.len() >= self.capacity {
            if let Err(e) = ensure_idle_for_eviction(flight) {
                return Err((value, e));
            }
            if !replacing {
                self.evict_matching(spare, prefer_evict, &mut release_one);
            }
        }
        self.try_insert_miss(key, value, spare, release_one)
    }

    /// Inserts a newly prepared program for `key`, strictly honoring pinned keys and `spare`.
    ///
    /// Fails closed (returning ownership of `value` so the caller can release device pages cleanly)
    /// when:
    /// 1. `key` is already resident and currently pinned or in `spare`, OR
    /// 2. the cache is at capacity and every resident entry is pinned or in `spare`.
    // TODO(proof #1217): `try_insert_miss` never evicts or overwrites a protected entry
    // and never exceeds `self.capacity`; on `Err((v, _))` ownership of `v` is returned intact.
    pub fn try_insert_miss(
        &mut self,
        key: K,
        value: V,
        spare: &[K],
        mut release_one: impl FnMut(V),
    ) -> Result<&V, (V, String)> {
        if self.entries.contains_key(&key) {
            if self.is_protected(&key, spare) {
                return Err((
                    value,
                    "refusing to replace a pinned or spared resident cache entry".to_string(),
                ));
            }
            if let Some(old) = self.entries.remove(&key) {
                self.order.retain(|(k, _)| k != &key);
                release_one(old);
            }
        }
        while self.entries.len() >= self.capacity {
            if !self.evict_lru_sparing(spare, &mut release_one) {
                return Err((
                    value,
                    format!(
                        "cannot insert into program cache (capacity {}): all resident entries are pinned or spared",
                        self.capacity
                    ),
                ));
            }
        }
        self.misses += 1;
        self.record_use(key.clone());
        self.entries.insert(key.clone(), value);
        Ok(self.entries.get(&key).expect("just inserted"))
    }

    /// Inserts a newly prepared program for `key`, evicting the LRU unprotected entry first via
    /// `release_one` if at capacity. Increments `misses`.
    ///
    /// Callers holding pinned/spared entries should prefer [`Self::try_insert_miss`] so a full
    /// cache of protected entries fails closed instead of falling back to FIFO eviction.
    pub fn insert_miss(&mut self, key: K, value: V, mut release_one: impl FnMut(V)) -> &V {
        self.misses += 1;
        if let Some(old) = self.entries.remove(&key) {
            self.order.retain(|(k, _)| k != &key);
            release_one(old);
        }
        while self.entries.len() >= self.capacity {
            if self.evict_lru_sparing(&[], &mut release_one) {
                continue;
            }
            if let Some((evict_k, _)) = self.order.pop_front() {
                if let Some(evict_v) = self.entries.remove(&evict_k) {
                    self.evictions += 1;
                    release_one(evict_v);
                }
            } else {
                break;
            }
        }
        self.record_use(key.clone());
        self.entries.insert(key.clone(), value);
        self.entries.get(&key).expect("just inserted")
    }

    /// Releases every cached program cleanly in FIFO order. Must be called before `DagSession::close`
    /// after draining all device queues. Clears any remaining pin markers.
    pub fn release_all(&mut self, mut release_one: impl FnMut(V)) {
        while let Some((k, _)) = self.order.pop_front() {
            if let Some(v) = self.entries.remove(&k) {
                release_one(v);
            }
        }
        for (_, v) in std::mem::take(&mut self.entries) {
            release_one(v);
        }
        self.pins.clear();
    }

    fn record_use(&mut self, key: K) {
        self.order.push_back((key, USES.fetch_add(1, Ordering::Relaxed)));
    }

    fn touch(&mut self, key: K) {
        self.order.retain(|(k, _)| k != &key);
        self.record_use(key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctx_buckets_round_up_cleanly_and_reject_out_of_bounds() {
        assert_eq!(ctx_bucket_for(1, 131_072).unwrap(), 512);
        assert_eq!(ctx_bucket_for(512, 131_072).unwrap(), 512);
        assert_eq!(ctx_bucket_for(513, 131_072).unwrap(), 2_048);
        assert_eq!(ctx_bucket_for(131_072, 131_072).unwrap(), 131_072);
        assert_eq!(ctx_bucket_for(1_048_576, 1_048_576).unwrap(), 1_048_576);
        assert!(ctx_bucket_for(0, 131_072).is_err());
        assert!(ctx_bucket_for(131_073, 131_072).is_err());
    }

    /// Programs prepared for one launch stay together, whatever else has to go and in what order they
    /// were used before.
    #[test]
    fn programs_of_one_launch_are_not_evicted_for_each_other() {
        let mut cache: PreparedProgramCache<u32, u32> = PreparedProgramCache::new(3);
        let mut released = Vec::new();
        for k in [1, 2, 3] {
            cache.insert_miss(k, k * 10, |v| released.push(v));
        }
        // 1 is the oldest, and the launch being prepared runs it beside 4
        assert!(cache.keep(&1) && !cache.keep(&4));
        cache.insert_miss(4, 40, |v| released.push(v));
        assert_eq!(released, [20]);
        assert!(cache.evict_lru_sparing(&[1, 4], |v| released.push(v)));
        assert!(!cache.evict_lru_sparing(&[1, 4], |v| released.push(v)));
        assert_eq!(released, [20, 30]);
        assert!(cache.contains(&1) && cache.contains(&4) && cache.stats().evictions == 2);
        cache.release_all(|v| released.push(v));
        assert_eq!(released, [20, 30, 10, 40]);
    }

    /// A long prompt with a large picture leaves few command pages. Preparing the draft program of a
    /// launch must then not take the prime program prepared for it just before ("cached MTP Prime
    /// vanished", a failed request); the programs that read prompts give up theirs instead.
    #[test]
    fn a_launch_keeps_its_programs_when_command_pages_run_low() {
        const PAGES: usize = 100;
        const NEEDS: usize = 40;
        let (prime, draft) = (1u32, 2u32);
        let room = |free: &usize| *free >= NEEDS;
        let give = |free: &mut usize, pages: usize| *free += pages;
        // (what the drafter ran before, what reads prompts; each program's pages)
        for (older, reading) in [(vec![7], vec![]), (vec![7, 8], vec![30, 30]), (vec![], vec![30, 30, 20])] {
            let mut free = PAGES;
            let mut mtp: PreparedProgramCache<u32, usize> = PreparedProgramCache::new(32);
            let mut prefill: PreparedProgramCache<u32, usize> = PreparedProgramCache::new(32);
            // the prime program is the oldest of all: an earlier step ran it
            for k in std::iter::once(prime).chain(older.iter().copied()) {
                free -= 10;
                mtp.insert_miss(k, 10, |v| panic!("{v}"));
            }
            for (k, &pages) in (0u32..).zip(&reading) {
                free -= pages.min(free);
                prefill.insert_miss(k, pages, |v| panic!("{v}"));
            }
            // something else holds the rest, down to fewer pages than a program needs
            free = free.min(NEEDS - 15);

            assert!(mtp.keep(&prime));
            let fits = prefill.make_room(&[], &mut free, room, give) || mtp.make_room(&[prime], &mut free, room, give);
            assert!(mtp.contains(&prime), "{older:?} {reading:?}");
            assert_eq!((fits, free >= NEEDS), (!reading.is_empty(), fits));
            // the drafter's programs stay whole where a reading one gives enough
            assert_eq!(mtp.stats().entries, if fits { 1 + older.len() } else { 1 });
            mtp.insert_miss(draft, 10, |v| panic!("{v}"));
            assert!(mtp.get_hit(&prime).is_some() && mtp.get_hit(&draft).is_some());

            // without sparing it, the same shortage takes the prime program: the fault this guards
            let mut short = 0;
            mtp.make_room(&[], &mut short, room, give);
            assert!(!mtp.contains(&prime));
        }
    }

    #[test]
    fn lru_eviction_and_release_all_release_every_program_exactly_once() {
        let mut cache: PreparedProgramCache<u32, u32> = PreparedProgramCache::new(2);
        let mut released = Vec::new();
        cache.insert_miss(1, 10, |v| released.push(v));
        cache.insert_miss(2, 20, |v| released.push(v));
        assert_eq!(cache.get_hit(&1), Some(&10));
        cache.insert_miss(3, 30, |v| released.push(v));
        assert_eq!(released, vec![20]);
        assert!(cache.evict_lru(|v| released.push(v)));
        assert_eq!(released, vec![20, 10]);
        cache.release_all(|v| released.push(v));
        assert_eq!(released, vec![20, 10, 30]);
        assert!(cache.is_empty());
        assert!(!cache.evict_lru(|v| released.push(v)));
    }

    /// Wide-prefill MoE caches (`wide_moe_cache`) and stale context-bucket prefill caches
    /// (`prefill_cache`) must yield command pages before uncached tail compute / new decode
    /// compiles fail, while strictly sparing an actively executing prefill bucket key.
    #[test]
    fn wide_moe_and_prefill_caches_yield_pages_while_sparing_active_prefill() {
        let mut free: usize = 10;
        let need: usize = 40;
        let room = |f: &usize| *f >= need;
        let give = |f: &mut usize, pages: usize| *f += pages;

        let mut wide: PreparedProgramCache<u32, usize> = PreparedProgramCache::new(64);
        let mut prefill: PreparedProgramCache<u32, usize> = PreparedProgramCache::new(16);
        let mut decode: PreparedProgramCache<u32, usize> = PreparedProgramCache::new(48);

        // Active prefill key=131_072 sits beside stale prefill key=8_192 and 2 wide-MoE entries.
        wide.insert_miss(1, 10, |_| panic!("unexpected"));
        wide.insert_miss(2, 10, |_| panic!("unexpected"));
        prefill.insert_miss(8_192, 15, |_| panic!("unexpected"));
        prefill.insert_miss(131_072, 20, |_| panic!("unexpected"));
        decode.insert_miss(512, 10, |_| panic!("unexpected"));

        // Scenario 1: compiling another wide-MoE block during active 131K prefill must evict
        // wide (20) + stale 8K prefill (15) to reach `need` (40) while sparing active 131K & decode.
        let ok = wide.make_room(&[], &mut free, room, give)
            || prefill.make_room(&[131_072], &mut free, room, give)
            || decode.make_room(&[], &mut free, room, give);
        assert!(ok && free >= need);
        assert!(wide.is_empty());
        assert!(!prefill.contains(&8_192) && prefill.contains(&131_072));
        assert!(decode.contains(&512));

        // Scenario 2: uncached tail `run_compute_dag` / new decode compile (no spared prefill)
        // reclaims remaining prefill and decode pages cleanly.
        free = 10;
        let ok2 = wide.make_room(&[], &mut free, room, give)
            || prefill.make_room(&[], &mut free, room, give)
            || decode.make_room(&[], &mut free, room, give);
        assert!(ok2 && free >= need);
        assert!(prefill.is_empty());
        assert!(decode.is_empty());
    }

    #[test]
    fn preferred_eviction_obeys_pins_spares_and_flight_even_on_replacement() {
        use super::super::sram_guard::SramRange;

        let mut guard = SramFlightGuard::new();
        let mut cache = PreparedProgramCache::new(4);
        let mut released = Vec::new();
        for i in 1..=4 {
            cache.try_insert_miss(i, i, &[], |_| unreachable!()).unwrap();
        }
        cache.pin(1);
        let before = cache.stats();
        let ticket = guard.begin_submit("reading", &[SramRange::new("test", 0, 4096).unwrap()]).unwrap();
        for key in [3, 5] {
            let (value, err) = cache.try_insert_preferring_if_idle(
                &guard, key, 9, &[2], |_| true, |_| unreachable!(),
            ).unwrap_err();
            assert_eq!(value, 9);
            assert!(err.contains("in flight"));
        }
        guard.mark_drained(ticket).unwrap();
        for key in [1, 2, 5] {
            let (value, err) = cache.try_insert_preferring_if_idle(
                &guard, key, 10, &[2, 3, 4], |_| true, |_| unreachable!(),
            ).unwrap_err();
            assert_eq!(value, 10);
            assert!(err.contains("pinned or spared"));
        }
        assert_eq!(cache.stats(), before);
        // Both eligible victims are live. Prefer 4, then fall back to the oldest when
        // every preferred victim is protected. Replacement takes no second victim.
        for (key, value) in [(5, 5), (6, 6), (5, 7)] {
            cache.try_insert_preferring_if_idle(
                &guard, key, value, &[2], |k| *k != 3 && *k <= 4, |v| released.push(v),
            ).unwrap();
        }
        assert_eq!(released, [4, 3, 5]);
        assert_eq!(cache.stats().evictions, 2);
        assert!(cache.is_pinned(&1) && cache.contains(&1) && cache.contains(&2));
        cache.unpin(1);
        cache.release_all(|v| released.push(v));
        released.sort_unstable();
        assert_eq!(released, [1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn ensure_idle_for_eviction_accepts_idle_and_refuses_in_flight() {
        use super::super::sram_guard::SramRange;

        let mut guard = SramFlightGuard::new();
        assert!(ensure_idle_for_eviction(&guard).is_ok());

        let r = SramRange::new("active_stage", 0, 4096).unwrap();
        let ticket = guard.begin_submit("prefill_tile", &[r]).unwrap();
        let err = ensure_idle_for_eviction(&guard).unwrap_err();
        assert!(err.contains("in flight"), "unexpected error: {err}");

        guard.mark_drained(ticket).unwrap();
        assert!(ensure_idle_for_eviction(&guard).is_ok());
    }

    #[test]
    fn pinned_entries_survive_evict_make_room_release_unpinned_and_try_insert_miss() {
        let mut cache: PreparedProgramCache<u32, u32> = PreparedProgramCache::new(2);
        let mut released = Vec::new();
        cache.insert_miss(1, 10, |v| released.push(v));
        cache.insert_miss(2, 20, |v| released.push(v));

        // Nested double-pin on key 1; unmatched unpin on key 99 returns false.
        assert_eq!(cache.pin(1), 1);
        assert_eq!(cache.pin(1), 2);
        assert!(cache.is_pinned(&1) && !cache.is_pinned(&2));
        assert!(!cache.unpin(99));

        // evict_lru and make_room skip pinned key 1 and evict key 2 only.
        assert!(cache.evict_lru(|v| released.push(v)));
        assert_eq!(released, [20]);
        assert!(!cache.evict_lru(|v| released.push(v)));
        assert!(cache.contains(&1));

        // Refill slot 2 and pin it too: cache is now at capacity with ALL entries pinned.
        cache.try_insert_miss(3, 30, &[], |v| released.push(v)).unwrap();
        assert_eq!(cache.pin(3), 1);
        assert_eq!(cache.pinned_count(), 2);

        // Negative test 1: try_insert_miss refuses to replace a pinned resident key and returns ownership.
        let err_dup = cache.try_insert_miss(1, 111, &[], |v| released.push(v)).unwrap_err();
        assert_eq!(err_dup.0, 111);
        assert!(err_dup.1.contains("pinned or spared"));
        assert_eq!(cache.get_ref(&1), Some(&10));

        // Negative test 2: try_insert_miss refuses insertion when all capacity slots are pinned.
        let err_full = cache.try_insert_miss(4, 40, &[], |v| released.push(v)).unwrap_err();
        assert_eq!(err_full.0, 40);
        assert!(err_full.1.contains("all resident entries are pinned or spared"));
        assert_eq!(cache.stats().entries, 2);
        assert!(cache.contains(&1) && cache.contains(&3));

        // Negative test 3: release_unpinned frees 0 entries while both are pinned.
        assert_eq!(cache.release_unpinned(&[], |v| released.push(v)), 0);

        // Single unpin on key 1 keeps it pinned (count 2 -> 1); second unpin allows eviction.
        assert!(cache.unpin(1));
        assert!(cache.is_pinned(&1));
        assert_eq!(cache.release_unpinned(&[], |v| released.push(v)), 0);
        assert!(cache.unpin(1));
        assert!(!cache.is_pinned(&1));
        assert_eq!(cache.release_unpinned(&[], |v| released.push(v)), 1);
        assert_eq!(released, [20, 10]);
        assert!(cache.contains(&3));

        assert!(cache.unpin(3));
        assert_eq!(cache.pinned_count(), 0);
        cache.release_all(|v| released.push(v));
        assert_eq!(released, [20, 10, 30]);
    }

    #[test]
    fn make_room_if_idle_and_release_unpinned_if_idle_refuse_eviction_while_in_flight() {
        use super::super::sram_guard::SramRange;

        let mut guard = SramFlightGuard::new();
        let mut cache: PreparedProgramCache<u32, usize> = PreparedProgramCache::new(4);
        cache.insert_miss(1, 20, |_| panic!("unexpected"));
        cache.insert_miss(2, 20, |_| panic!("unexpected"));
        let mut free: usize = 50;

        let r = SramRange::new("v2_sram_b", 0, 4096).unwrap();
        let ticket = guard.begin_submit("in_flight_moe", &[r]).unwrap();

        // When room already holds, make_room_if_idle succeeds without evicting anything.
        let ok_already = cache
            .make_room_if_idle(&guard, &[], &mut free, |f| *f >= 40, |f, p| *f += p)
            .unwrap();
        assert!(ok_already && cache.stats().entries == 2);

        // Negative test: when room is insufficient while in flight, refuse eviction and free 0 entries.
        free = 10;
        let err_room = cache
            .make_room_if_idle(&guard, &[], &mut free, |f| *f >= 40, |f, p| *f += p)
            .unwrap_err();
        assert!(err_room.contains("in flight"));
        assert_eq!(cache.stats().entries, 2);
        assert_eq!(free, 10);

        // Negative test: release_unpinned_if_idle also refuses eviction while in flight.
        let mut released = Vec::new();
        let err_rel = cache
            .release_unpinned_if_idle(&guard, &[], |v| released.push(v))
            .unwrap_err();
        assert!(err_rel.contains("in flight"));
        assert!(released.is_empty() && cache.stats().entries == 2);

        // Once hardware drains, both helpers succeed cleanly.
        guard.mark_drained(ticket).unwrap();
        assert!(
            cache
                .make_room_if_idle(&guard, &[], &mut free, |f| *f >= 40, |f, p| *f += p)
                .unwrap()
        );
        assert_eq!(free, 50);
        assert!(cache.is_empty());
    }

    #[test]
    fn a_repeated_tile_keeps_its_full_expert_pass_under_page_pressure() {
        // Simulate the end of a different prompt. Only a fraction of a 28-block pass fits
        // unless we can retire idle prompt programs. Counts are synthetic command pages.
        let guard = SramFlightGuard::new();
        let room = |free: &usize| *free >= MIN_FREE_CMD_PAGES_FOR_COMPILE;
        let give = |free: &mut usize, pages: usize| *free += pages;
        for (resident, cost) in [(18, 160), (2, 264)] {
            let mut wide = PreparedProgramCache::new(64);
            let mut tiles = PreparedProgramCache::new(16);
            for key in 0..3 {
                tiles.try_insert_miss(key, 3500, &[], |_| unreachable!()).unwrap();
            }
            tiles.pin(2);
            for block in 0..resident {
                wide.try_insert_miss(block, cost, &[], |_| unreachable!()).unwrap();
            }
            let mut free = MIN_FREE_CMD_PAGES_FOR_COMPILE - 1;
            let initial = free + resident * cost + 3 * 3500;
            for pass in 0..6 {
                for block in 0..28 {
                    if wide.get_hit(&block).is_none() {
                        assert_eq!(pass, 0);
                        assert!(wide.make_room_by_age_if_idle(
                            &mut tiles, &guard, &[], &[], &mut free, room, give, give,
                        ).unwrap());
                        assert!(room(&free));
                        wide.try_insert_miss(block, cost, &[], |_| unreachable!()).unwrap();
                        free -= cost;
                    }
                }
                assert!(tiles.is_pinned(&2) && tiles.contains(&2));
                assert_eq!(wide.stats().entries, 28);
                assert_eq!(wide.stats().evictions, 0);
            }
            tiles.unpin(2);
            wide.release_all(|pages| free += pages);
            tiles.release_all(|pages| free += pages);
            assert_eq!(free, initial);
        }
    }

    #[test]
    fn shared_age_respects_hits_pins_spares_and_in_flight_programs() {
        use super::super::sram_guard::SramRange;
        let mut guard = SramFlightGuard::new();
        let mut a = PreparedProgramCache::new(4);
        let mut b = PreparedProgramCache::new(4);
        for key in [1, 3, 5] {
            a.try_insert_miss(key, key, &[], |_| unreachable!()).unwrap();
            b.try_insert_miss(key + 1, key + 1, &[], |_| unreachable!()).unwrap();
        }
        a.pin(1);
        b.pin(6);
        assert!(a.keep(&3));
        let give = |log: &mut Vec<u32>, item| log.push(item);
        let mut log = Vec::new();
        let r = SramRange::new("busy", 0, 4096).unwrap();
        let ticket = guard.begin_submit("busy", &[r]).unwrap();
        let mut reclaim = |guard: &SramFlightGuard, log: &mut Vec<u32>, n| {
            a.make_room_by_age_if_idle(
                &mut b, guard, &[5], &[2], log, |l| l.len() >= n, give, give,
            )
        };
        assert!(reclaim(&guard, &mut log, 0).unwrap());
        assert!(reclaim(&guard, &mut log, 1).unwrap_err().contains("in flight"));
        assert!(log.is_empty());
        guard.mark_drained(ticket).unwrap();
        assert!(reclaim(&guard, &mut log, 1).unwrap());
        assert_eq!(log, [4]);
        assert!(!reclaim(&guard, &mut log, 3).unwrap());
        assert_eq!(log, [4, 3]);
        assert!(a.contains(&1) && a.contains(&5) && b.contains(&2) && b.contains(&6));
    }

    #[test]
    fn reentrant_tilebreak_decode_and_mtp_preserve_active_prefill_and_wide_moe() {
        let guard = SramFlightGuard::new();
        let mut free: usize = 10;
        let need: usize = 40;
        let room = |f: &usize| *f >= need;
        let give = |f: &mut usize, pages: usize| *f += pages;

        let mut wide: PreparedProgramCache<u32, usize> = PreparedProgramCache::new(64);
        let mut prefill: PreparedProgramCache<u32, usize> = PreparedProgramCache::new(16);
        let mut decode: PreparedProgramCache<u32, usize> = PreparedProgramCache::new(48);
        let mut mtp: PreparedProgramCache<u32, usize> = PreparedProgramCache::new(32);

        // Active 131K prefill (key=131) + active wide MoE block (key=3) are pinned during TileBreak;
        // stale 8K prefill (key=8) and stale wide MoE (key=1,2) sit beside them.
        prefill.insert_miss(8, 15, |_| panic!("unexpected"));
        prefill.insert_miss(131, 25, |_| panic!("unexpected"));
        prefill.pin(131);
        wide.insert_miss(1, 10, |_| panic!("unexpected"));
        wide.insert_miss(2, 10, |_| panic!("unexpected"));
        wide.insert_miss(3, 15, |_| panic!("unexpected"));
        wide.pin(3);
        mtp.insert_miss(10, 10, |_| panic!("unexpected"));
        mtp.pin(10); // Prime key pinned for writing step inside TileBreak
        decode.insert_miss(512, 10, |_| panic!("unexpected"));

        // Re-entrant writing step inside TileBreak compiles a new MTP draft program:
        // stale prefill (15) + stale wide (20) bring free 10 -> 45 >= 40 while sparing pinned 131, 3, 10.
        let ok = prefill.make_room_if_idle(&guard, &[], &mut free, room, give).unwrap()
            || wide.make_room_if_idle(&guard, &[], &mut free, room, give).unwrap()
            || mtp.make_room_if_idle(&guard, &[], &mut free, room, give).unwrap()
            || decode.make_room_if_idle(&guard, &[], &mut free, room, give).unwrap();
        assert!(ok && free >= need);
        assert!(!prefill.contains(&8) && prefill.contains(&131));
        assert!(!wide.contains(&1) && !wide.contains(&2) && wide.contains(&3));
        assert!(mtp.contains(&10));
        assert!(decode.contains(&512));

        // Even a full fallback release_unpinned_if_idle only frees unprotected decode (512)
        // and leaves pinned 131, 3, and 10 untouched.
        let mut freed_count = 0usize;
        freed_count += prefill.release_unpinned_if_idle(&guard, &[], |p| free += p).unwrap();
        freed_count += wide.release_unpinned_if_idle(&guard, &[], |p| free += p).unwrap();
        freed_count += mtp.release_unpinned_if_idle(&guard, &[], |p| free += p).unwrap();
        freed_count += decode.release_unpinned_if_idle(&guard, &[], |p| free += p).unwrap();
        assert_eq!(freed_count, 1);
        assert!(prefill.contains(&131) && wide.contains(&3) && mtp.contains(&10));

        // Second fallback returns 0 across all caches -> bounded retry termination (no loop).
        let freed_again = prefill.release_unpinned_if_idle(&guard, &[], |_| {}).unwrap()
            + wide.release_unpinned_if_idle(&guard, &[], |_| {}).unwrap()
            + mtp.release_unpinned_if_idle(&guard, &[], |_| {}).unwrap()
            + decode.release_unpinned_if_idle(&guard, &[], |_| {}).unwrap();
        assert_eq!(freed_again, 0);

        // Unpin on scope exit; release_all cleanly tears down remaining entries.
        assert!(mtp.unpin(10) && wide.unpin(3) && prefill.unpin(131));
        assert_eq!(prefill.pinned_count() + wide.pinned_count() + mtp.pinned_count(), 0);
    }

    #[test]
    fn coupled_mtp_four_key_beside_set_survives_capacity_and_page_pressure() {
        let guard = SramFlightGuard::new();
        let mut mtp: PreparedProgramCache<u32, usize> = PreparedProgramCache::new(4);
        let mut released = Vec::new();

        // Populate 2 older entries, then compile and pin Prime(100) + DraftStepListed(0..2).
        mtp.insert_miss(1, 10, |v| released.push(v));
        mtp.insert_miss(2, 10, |v| released.push(v));

        for (i, k) in [100u32, 101, 102, 103].into_iter().enumerate() {
            let mut free = 10usize;
            let _ = mtp
                .make_room_if_idle(&guard, &[], &mut free, |f| *f >= 20, |f, p| {
                    released.push(p);
                    *f += p;
                })
                .unwrap();
            mtp.try_insert_miss(k, 10 + i, &[], |v| released.push(v)).unwrap();
            mtp.pin(k);
        }
        // Older entries 1 & 2 evicted; all 4 pinned coupled-MTP keys stay resident.
        assert_eq!(released, [10, 10]);
        for k in [100, 101, 102, 103] {
            assert!(mtp.contains(&k) && mtp.is_pinned(&k));
        }

        // Negative test: a 5th insert while all 4 slots are pinned fails closed without evicting any.
        let err = mtp.try_insert_miss(104, 99, &[], |v| released.push(v)).unwrap_err();
        assert_eq!(err.0, 99);
        for k in [100, 101, 102, 103] {
            assert!(mtp.contains(&k));
        }

        // Teardown release_all clears pins and releases all 4 remaining entries exactly once.
        mtp.release_all(|v| released.push(v));
        assert_eq!(mtp.pinned_count(), 0);
        assert_eq!(released, [10, 10, 10, 11, 12, 13]);
    }

    #[test]
    fn release_matching_if_idle_evicts_only_matching_unpinned_entries_and_fails_closed_when_busy() {
        use crate::engine::multi_card::sram_guard::SramRange;
        let mut guard = SramFlightGuard::new();
        let mut cache: PreparedProgramCache<Box<u32>, &'static str> = PreparedProgramCache::new(8);
        cache.insert_miss(Box::new(1), "relu", |_| {});
        cache.insert_miss(Box::new(2), "gdp", |_| {});
        cache.insert_miss(Box::new(3), "relu", |_| {});
        cache.insert_miss(Box::new(4), "dsa", |_| {});
        cache.pin(Box::new(3));

        // Busy guard refuses eviction when matching unpinned entry exists.
        let r = SramRange::new("v2_sram_b", 0, 4096).unwrap();
        let ticket = guard.begin_submit("busy", &[r]).unwrap();
        let mut freed = Vec::new();
        let err = cache
            .release_matching_if_idle(&guard, &mut freed, |_, v| *v == "relu", |out, v| out.push(v))
            .unwrap_err();
        assert!(err.contains("in flight"), "{err}");
        assert!(freed.is_empty());
        // No matching entry -> Ok(0) even while busy.
        assert_eq!(
            cache
                .release_matching_if_idle(&guard, &mut freed, |_, v| *v == "none", |out, v| out.push(v))
                .unwrap(),
            0
        );
        guard.mark_drained(ticket).unwrap();

        // Idle guard evicts only unpinned key 1 ("relu"); spares pinned key 3 and non-matching 2, 4.
        let n = cache
            .release_matching_if_idle(&guard, &mut freed, |_, v| *v == "relu", |out, v| out.push(v))
            .unwrap();
        assert_eq!(n, 1);
        assert_eq!(freed, ["relu"]);
        assert!(!cache.contains(&Box::new(1)));
        assert!(cache.contains(&Box::new(2)) && cache.contains(&Box::new(3)) && cache.contains(&Box::new(4)));
        assert_eq!(cache.stats().entries, 3);
        assert_eq!(cache.stats().evictions, 1);
    }
}
