//! Replay a short-context serving matrix using the host bind costs from
//! serving_command_pages_at_sixteen_slots. Keep one complete 1024-row tile
//! and its expert pass resident. Prompt tails and fragmentation vary by run.
use super::*;
use cached::hot_shapes;

const POOL: usize = 31_757;

use crate::engine::nemochonk::cards::decode_cache::residency::{Cost, BINDINGS};

struct Pool {
    trunk: PreparedProgramCache<(usize, u32, u32), usize>,
    packed: PreparedProgramCache<([usize; 4], u32), usize>,
    mtp: PreparedProgramCache<MtpProgramKey, usize>,
    peak: usize,
    prompt: usize,
    old: bool,
}

fn resident<K: Ord + Clone>(cache: &PreparedProgramCache<K, usize>) -> usize {
    cache.iter().map(|(_, n)| n).sum()
}

impl Pool {
    fn pages(&self) -> usize {
        self.prompt + resident(&self.trunk) + resident(&self.packed) + resident(&self.mtp)
    }

    fn stats(&self) -> (u64, u64) {
        (
            self.trunk.stats().evictions + self.packed.stats().evictions,
            self.mtp.stats().evictions,
        )
    }

    // The owner allocates before the LRU inserts. A cold prompt is the first victim.
    fn prepare(&mut self, cost: usize) {
        while self.pages() + cost > POOL {
            assert!(self.old, "new working set displaced a prompt");
            if self.prompt != 0 {
                self.prompt = 0;
            } else {
                assert!(self.mtp.evict_lru(drop) || self.trunk.evict_lru(drop));
            }
        }
        self.peak = self.peak.max(self.pages() + cost);
    }

    fn prime(&mut self, lane: usize, rows: u32) {
        self.draft(
            MtpProgramKey {
                lane,
                ctx_bucket: 0,
                kind: MtpProgramKind::Prime { rows },
            },
            5,
        );
    }

    fn draft(&mut self, key: MtpProgramKey, cost: usize) {
        if self.mtp.get_hit(&key).is_none() {
            self.prepare(cost);
            let limit = if self.old {
                usize::MAX
            } else {
                DEFAULT_PACKED_MAX_COMMAND_PAGES / 2
            };
            retain_program(
                &mut self.mtp,
                &SramFlightGuard::new(),
                key,
                cost,
                &[],
                limit,
                |&n| n,
                drop,
            )
            .unwrap();
        }
    }

    fn scalar(&mut self, key: (usize, u32, u32), costs: Cost) {
        if self.trunk.get_hit(&key).is_none() {
            let pages = costs.scalar[key.2 as usize - 1];
            self.prepare(pages);
            let limit = if self.old { usize::MAX } else { trunk_page_shares(16).0 };
            retain_program(
                &mut self.trunk,
                &SramFlightGuard::new(),
                key,
                pages,
                &[],
                limit,
                |&n| n,
                drop,
            )
            .unwrap();
        }
    }
}

fn replay(cost: Cost, wave: bool, old: bool, nano: bool) -> (usize, usize, u64, u64) {
    let mut pool = Pool {
        trunk: PreparedProgramCache::new(DEFAULT_CACHE_CAPACITY),
        packed: PreparedProgramCache::new(DEFAULT_PACKED_CACHE_CAPACITY),
        mtp: PreparedProgramCache::new(if old { 32 } else { MtpProgramKey::capacity_for_lanes(16) }),
        peak: 0,
        prompt: 0,
        old,
    };
    let buckets = [512, 2048];
    let head_mode = MtpDraftHeadMode::Grouped;
    let chain = |lane, ctx_bucket, searched| MtpProgramKey {
        lane,
        ctx_bucket,
        kind: MtpProgramKind::DraftChain {
            depth: 3,
            head_mode,
            searched,
        },
    };
    if old {
        let others = buckets.into_iter().flat_map(|bucket| {
            [4, 1]
                .into_iter()
                .flat_map(move |width| (1..16).map(move |lane| (lane, bucket, width)))
        });
        let shapes = hot_shapes(1, &buckets, 16)
            .chain(others)
            .take(DEFAULT_CACHE_CAPACITY)
            .collect::<Vec<_>>();
        // Only rank zero has an observed subtotal. Apportion it by the
        // offline shapes' relative costs. New demand uses the full bind cost.
        let total: usize = shapes.iter().map(|k| cost.scalar[k.2 as usize - 1]).sum();
        let mut cumulative = 0;
        for key in shapes {
            if pool.pages() + MIN_FREE_CMD_PAGES_FOR_COMPILE > POOL {
                break;
            }
            let mut pages = cost.scalar[key.2 as usize - 1];
            cumulative += pages;
            if cost == BINDINGS[0] {
                pages = cumulative * 13_087 / total - pool.pages();
            }
            pool.prepare(pages);
            pool.trunk.try_insert_miss(key, pages, &[], drop).unwrap();
        }
    } else {
        for key in hot_shapes(16, &buckets, 16) {
            pool.scalar(key, cost);
        }
    }
    if cost.chain != 0 {
        for lane in 0..if old { 8 } else { 1 } {
            if pool.pages() + MIN_FREE_CMD_PAGES_FOR_COMPILE > POOL {
                break;
            }
            pool.draft(chain(lane, 512, false), cost.chain);
            for rows in 1..=3 {
                if pool.mtp.stats().entries < pool.mtp.capacity() {
                    pool.prime(lane, rows);
                }
            }
            if lane == 0 {
                pool.draft(chain(0, 2048, false), cost.chain);
            }
        }
    }
    let warm = pool.pages();
    let packed_limit = if old {
        DEFAULT_PACKED_MAX_COMMAND_PAGES
    } else {
        trunk_page_shares(16).1
    };
    for batch in [4, 8, 16] {
        for searched in [false, true] {
            for k in [0, 3] {
                pool.prompt = 0;
                pool.prepare(cost.prompt + cost.wide);
                pool.prompt = cost.prompt + cost.wide;
                let mut steady = (0, 0);
                let mut steady_misses = 0;
                for turn in 0..191 {
                    let mut lanes: Vec<_> = (0..batch).collect();
                    // Exercise changing ready subsets under the original wave-off
                    // policy. No order of worker arrivals survived in the job log.
                    if old && !wave && batch > 4 {
                        lanes.rotate_left(turn % batch);
                        lanes.swap(1, 4 + turn / batch % (batch - 4));
                    }
                    for group in lanes.chunks_exact(4) {
                        let ids: [usize; 4] = group.try_into().unwrap();
                        let scalar = wave && batch == 4 && !nano;
                        if k == 3 && cost.chain != 0 {
                            for &lane in group {
                                pool.prime(lane, 1 + ((turn + lane) % 3) as u32);
                            }
                            if scalar {
                                for &lane in group {
                                    pool.draft(chain(lane, 2048, searched), cost.chain);
                                }
                            } else {
                                let keys = ids.map(|lane| MtpBatchLaneKey {
                                    lane: lane as u16,
                                    ctx_bucket: 2048,
                                    searched,
                                });
                                let batch_key = MtpBatchKey::new(&keys, k, head_mode).unwrap();
                                pool.draft(
                                    MtpProgramKey {
                                        lane: 0,
                                        ctx_bucket: 0,
                                        kind: MtpProgramKind::BatchDraftChain(batch_key),
                                    },
                                    cost.draft[searched as usize],
                                );
                            }
                        }
                        if scalar {
                            for lane in ids {
                                pool.scalar((lane, 2048, k + 1), cost);
                            }
                        } else if pool.packed.get_hit(&(ids, k)).is_none() {
                            let pages = cost.packed[(k == 3) as usize];
                            pool.prepare(pages);
                            retain_program(
                                &mut pool.packed,
                                &SramFlightGuard::new(),
                                (ids, k),
                                pages,
                                &[],
                                packed_limit,
                                |&n| n,
                                drop,
                            )
                            .unwrap();
                        }
                    }
                    let misses = pool.trunk.stats().misses + pool.packed.stats().misses + pool.mtp.stats().misses;
                    if turn == 2 {
                        steady = pool.stats();
                        steady_misses = misses;
                    } else if !old && turn > 2 {
                        assert_eq!(
                            (pool.stats(), misses),
                            (steady, steady_misses),
                            "wave={wave} B={batch} K={k}"
                        );
                    }
                }
                if !old && searched && k == 3 {
                    eprintln!(
                        "B={batch} wave={wave} warm={warm} scalar={} packed={} mtp={} tile={} wide={} peak={}",
                        resident(&pool.trunk),
                        resident(&pool.packed),
                        resident(&pool.mtp),
                        cost.prompt,
                        cost.wide,
                        pool.peak
                    );
                }
            }
        }
    }
    let (trunk, mtp) = pool.stats();
    (warm, pool.peak, trunk, mtp)
}

#[test]
fn decode_cache_sixteen_slot_pool_budget() {
    for (rank, cost) in BINDINGS.into_iter().enumerate() {
        for wave in [false, true] {
            let before = replay(cost, wave, true, rank == 4);
            let after = replay(cost, wave, false, rank == 4);
            if rank == 0 {
                assert_eq!(before.0, 13_087);
            }
            assert!(after.0 < before.0 && after.1 <= POOL, "{rank} {after:?}");
            if !wave {
                assert!(after.2 < before.2);
            }
            if cost.chain != 0 {
                assert!(after.3 < before.3);
            }
            eprintln!(
                "pool {rank} wave={wave} (warm, peak, trunk evictions, draft evictions) {before:?} -> {after:?}"
            );
        }
    }
}

#[test]
fn decode_cache_pages_respect_active_and_sibling_programs() {
    for lanes in 1..=16 {
        let (scalar, packed) = trunk_page_shares(lanes);
        assert_eq!(scalar + packed, 2 * DEFAULT_PACKED_MAX_COMMAND_PAGES);
        assert!(packed >= scalar && scalar >= MIN_FREE_CMD_PAGES_FOR_COMPILE);
    }
    let mut cache = PreparedProgramCache::new(4);
    let mut flight = SramFlightGuard::new();
    for i in 0..3 {
        cache.try_insert_miss(i, 8, &[], drop).unwrap();
    }
    cache.pin(0);
    let ticket = flight.begin_submit("verify", &[]).unwrap();
    let mut released = Vec::new();
    let mut insert = |cache: &mut PreparedProgramCache<_, _>, flight: &_| {
        retain_program(cache, flight, 3, 12, &[1], 28, |&n| n, |n| released.push(n))
    };
    assert_eq!(insert(&mut cache, &flight).unwrap_err().0, 12);
    flight.mark_drained(ticket).unwrap();
    insert(&mut cache, &flight).unwrap();
    assert_eq!(released, [8]);
    assert!(cache.contains(&0) && cache.contains(&1) && !cache.contains(&2));
    assert_eq!(resident(&cache), 28);
}
