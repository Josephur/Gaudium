//! Load-time sizing for lanes that keep a contiguous copy of their overwritten
//! state at every position. A shelf also holds whole chunks of each cache.
//! The family chooses cache order, alignment and where the state copies go.
//!
//! A load is sized by one call ([`LaneKeep::retention`]), which takes one chunk of every cache of a shelf together.
//! With the feature `rattle` the Rattle library answers it (`gaudium/rattle/rt/src/retention.rt`, where the sizes
//! have contracts with proofs), and [`sized_in_rust`] is what `GAUDIUM_RATTLE=both` compares it with. Without the
//! feature, and in a process that holds a card, `sized_in_rust` answers alone.
use super::LaneKeep;
use g2cf_exec::arena::Span;

pub(crate) struct Retention {
    /// Index of the first shelf's state, or the end if no shelves were requested.
    pub(crate) lane_places: usize,
    places: usize,
    state_bytes: u64,
    /// Each cache of the load on one shelf, or that it does not fit.
    caches: Vec<Option<u64>>,
    /// Everything together without gaps, or that it does not fit.
    packed: Option<u64>,
}

const OVERFLOW: &str = "Direct lane prefix retention exceeds the addressable size";
const NO_ROWS: &str = "Direct lane cache chunks must contain rows";

/// The sizes of a load, as either language gives them.
#[derive(Debug, PartialEq, Eq)]
struct Sized {
    lane_places: u64,
    places: u64,
    caches: Vec<Option<u64>>,
    packed: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refused {
    NoRows,
    TooLarge,
}

// TODO(rusty-bends-overhaul): every lane has its own slots followed by one position per shelf, without count overflow.
// TODO(rusty-bends-overhaul): each cache of a shelf covers all requested rows rounded up to whole chunks of this cache.
// TODO(rusty-bends-overhaul): all state copies and all caches of every shelf fit in the packed size.
fn sized_in_rust(keep: LaneKeep, lanes: u64, state_bytes: u64, chunk_rows: u64, chunk_bytes: &[u64]) -> Result<Sized, Refused> {
    if chunk_rows == 0 {
        return Err(Refused::NoRows);
    }
    if lanes != 0 && keep.slots > (u64::MAX - keep.shelves) / lanes {
        return Err(Refused::TooLarge);
    }
    let places = keep.places(lanes);
    let state = places.checked_mul(state_bytes).ok_or(Refused::TooLarge)?;
    let shelf_chunks = keep.rows.div_ceil(chunk_rows);
    let caches: Vec<Option<u64>> = chunk_bytes.iter().map(|&bytes| shelf_chunks.checked_mul(bytes)).collect();
    let shelf = caches.iter().try_fold(0u64, |all, &one| all.checked_add(one?));
    let packed = shelf.and_then(|shelf| shelf.checked_mul(keep.shelves)).and_then(|n| n.checked_add(state));
    Ok(Sized { lane_places: places - keep.shelves, places, caches, packed })
}

#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
fn sized_in_rattle(keep: LaneKeep, lanes: u64, state_bytes: u64, chunk_rows: u64, chunk_bytes: &[u64]) -> Result<Sized, Refused> {
    use gaudium_rattle::retention as rt;
    match rt::plan(keep.slots, keep.shelves, keep.rows, lanes, state_bytes, chunk_rows, chunk_bytes) {
        Ok(rt::Sized { lane_places, places, caches, packed }) => Ok(Sized { lane_places, places, caches, packed }),
        Err(rt::Refused::NoRows) => Err(Refused::NoRows),
        Err(rt::Refused::TooLarge) => Err(Refused::TooLarge),
    }
}

#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
#[track_caller]
fn sized(keep: LaneKeep, lanes: u64, state_bytes: u64, chunk_rows: u64, chunk_bytes: &[u64]) -> Result<Sized, Refused> {
    use gaudium_base::both::{self, Part, Same};
    let (rust, rattle) = (|| Same(sized_in_rust(keep, lanes, state_bytes, chunk_rows, chunk_bytes)), || Same(sized_in_rattle(keep, lanes, state_bytes, chunk_rows, chunk_bytes)));
    both::run(Part::Retention, 8 * (6 + chunk_bytes.len()), rust, rattle).0
}

#[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
use sized_in_rust as sized;

impl LaneKeep {
    /// The sizes of what `lanes` lanes keep, with a copy of `state_bytes` at every position and chunks of
    /// `chunk_rows` rows. `chunk_bytes`: one chunk of each cache that a shelf holds, in the family's order.
    #[cfg_attr(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"), track_caller)]
    pub(crate) fn retention(self, lanes: u64, state_bytes: u64, chunk_rows: u64, chunk_bytes: &[u64]) -> Result<Retention, &'static str> {
        let sized = sized(self, lanes, state_bytes, chunk_rows, chunk_bytes).map_err(|why| match why {
            Refused::NoRows => NO_ROWS,
            Refused::TooLarge => OVERFLOW,
        })?;
        Ok(Retention {
            lane_places: usize::try_from(sized.lane_places).map_err(|_| OVERFLOW)?,
            places: usize::try_from(sized.places).map_err(|_| OVERFLOW)?,
            state_bytes,
            caches: sized.caches,
            packed: sized.packed,
        })
    }
}

impl Retention {
    /// Bytes of one shelf's cache `cache`, counted as its chunk was given to [`LaneKeep::retention`].
    pub(crate) fn cache_bytes(&self, cache: usize) -> Result<u64, &'static str> {
        self.caches.get(cache).copied().flatten().ok_or(OVERFLOW)
    }

    /// Bytes needed when the family packs everything together without gaps.
    pub(crate) fn packed_bytes(&self) -> Result<u64, &'static str> {
        self.packed.ok_or(OVERFLOW)
    }

    /// Named layouts reserve the copies before their addresses are known.
    // TODO(rusty-bends-overhaul): one complete state per position, in lane then shelf order.
    pub(crate) fn state_sizes(&self) -> impl ExactSizeIterator<Item = u64> {
        std::iter::repeat_n(self.state_bytes, self.places)
    }

    // TODO(rusty-bends-overhaul): take receives each size in order, stopping on error.
    pub(crate) fn states<E>(&self, take: impl FnMut(u64) -> Result<Span, E>) -> Result<Vec<Span>, E> {
        self.state_sizes().map(take).collect()
    }
}

/// A mark of ordered places for the fixtures of the families: another order, offset or size gives another mark.
#[cfg(test)]
pub(crate) fn mark(places: impl IntoIterator<Item = (u64, u64)>) -> u64 {
    let bytes = places.into_iter().flat_map(|(at, bytes)| [at, bytes]).flat_map(u64::to_le_bytes);
    bytes.fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    const MAX: u64 = u64::MAX;

    #[test]
    fn lane_positions_precede_shelves_with_whole_asymmetric_cache_chunks() {
        let keep = LaneKeep { slots: 2, shelves: 3, rows: 513 };
        let plan = keep.retention(4, 128, 512, &[1024, 512]).unwrap();
        assert_eq!(plan.lane_places, 8);
        assert!(plan.state_sizes().eq([128; 11]));
        let caches = [0, 1].map(|cache| plan.cache_bytes(cache).unwrap());
        assert_eq!(caches, [2048, 1024]);
        let total = plan.packed_bytes().unwrap();
        assert_eq!(total, 11 * 128 + 3 * (2048 + 1024));
        assert_eq!(total, 10_624);
        let mut arena = Arena::hbm(0x1001_6000_8000_0000, total).unwrap();
        let spans = plan.states(|n| arena.persistent(n, 128)).unwrap();
        assert_eq!(spans.len(), 11);
        for (i, span) in spans.iter().enumerate() {
            assert_eq!(span.bytes(), 128);
            assert_eq!(span.address(), arena.backing().address() + i as u64 * 128);
        }
        let mut calls = 0;
        let result = plan.states(|_| {
            calls += 1;
            if calls == 3 {
                Err("full")
            } else {
                Ok(spans[calls - 1])
            }
        });
        assert_eq!(result.unwrap_err(), "full");
        assert_eq!(calls, 3);
    }

    #[test]
    fn disabled_retention_needs_no_space_and_invalid_sizes_are_refused() {
        let none = LaneKeep::default().retention(2, 128, 512, &[0]).unwrap();
        assert_eq!(none.packed_bytes().unwrap(), 0);
        assert!(none.states::<()>(|_| unreachable!()).unwrap().is_empty());
        let keep = LaneKeep { slots: 1, shelves: 2, rows: 1024 };
        assert_eq!(keep.retention(1, 1, 0, &[]).err(), Some(NO_ROWS));
        assert_eq!(keep.retention(MAX, 1, 512, &[]).err(), Some(OVERFLOW));
        assert_eq!(keep.retention(1, MAX, 512, &[]).err(), Some(OVERFLOW));
        // a cache that does not fit is refused where it is asked for, and so is one that the load never named
        let plan = keep.retention(1, 128, 512, &[MAX, 64]).unwrap();
        assert_eq!([0, 1, 2].map(|cache| plan.cache_bytes(cache)), [Err(OVERFLOW), Ok(128), Err(OVERFLOW)]);
        assert_eq!(plan.packed_bytes(), Err(OVERFLOW));
        // one chunk on each of two shelves: the caches together, then on every shelf, then beside the states
        let keep = LaneKeep { rows: 512, ..keep };
        for sizes in [[MAX, 1], [MAX, 0], [MAX / 2, 0]] {
            let plan = keep.retention(1, 128, 512, &sizes).unwrap();
            assert_eq!([0, 1].map(|cache| plan.cache_bytes(cache).unwrap()), sizes);
            assert_eq!(plan.packed_bytes(), Err(OVERFLOW));
        }
    }

    /// A load and what it is sized to: positions of the lanes, all positions, each cache on a shelf, everything packed.
    type Case = ((u64, u64, u64), u64, u64, u64, &'static [u64], Result<(u64, u64, &'static [Option<u64>], Option<u64>), Refused>);

    /// Sizes worked out by hand, for every way of sizing a load. `((slots, shelves, rows), lanes, state, chunk rows,
    /// one chunk of each cache)`.
    const RECORDED: &[Case] = &[
        // the worked example: 11 states of 128 bytes, and on 3 shelves 2 chunks of 1,024 and of 512 bytes
        ((2, 3, 513), 4, 128, 512, &[1024, 512], Ok((8, 11, &[Some(2048), Some(1024)], Some(10_624)))),
        // whole chunks, and one row either side of the end of one
        ((2, 3, 512), 4, 128, 512, &[1024, 512], Ok((8, 11, &[Some(1024), Some(512)], Some(6016)))),
        ((2, 3, 511), 4, 128, 512, &[1024, 512], Ok((8, 11, &[Some(1024), Some(512)], Some(6016)))),
        ((2, 3, 1024), 4, 128, 512, &[1024, 512], Ok((8, 11, &[Some(2048), Some(1024)], Some(10_624)))),
        ((2, 3, 1025), 4, 128, 512, &[1024, 512], Ok((8, 11, &[Some(3072), Some(1536)], Some(15_232)))),
        ((2, 3, 1), 4, 128, 512, &[1024, 512], Ok((8, 11, &[Some(1024), Some(512)], Some(6016)))),
        ((2, 3, 0), 4, 128, 512, &[1024, 512], Ok((8, 11, &[Some(0), Some(0)], Some(1408)))),
        // no positions, no shelves, one shelf, no caches, no lanes, no state
        ((0, 0, 0), 4, 128, 512, &[1024], Ok((0, 0, &[Some(0)], Some(0)))),
        ((0, 2, 600), 4, 128, 512, &[1024], Ok((0, 2, &[Some(2048)], Some(4352)))),
        ((3, 0, 0), 2, 100, 512, &[], Ok((6, 6, &[], Some(600)))),
        ((3, 0, 4096), 2, 100, 512, &[7], Ok((6, 6, &[Some(56)], Some(600)))),
        ((1, 1, 4096), 1, 64, 4096, &[10, 20, 30], Ok((1, 2, &[Some(10), Some(20), Some(30)], Some(188)))),
        ((MAX, 5, 10), 0, 7, 4, &[3], Ok((0, 5, &[Some(9)], Some(80)))),
        ((7, 2, 9), 3, 0, 4, &[5], Ok((21, 23, &[Some(15)], Some(30)))),
        // the largest that fit, and one more
        ((MAX, 0, 0), 1, 1, 1, &[], Ok((MAX, MAX, &[], Some(MAX)))),
        ((MAX - 3, 3, 0), 1, 1, 1, &[], Ok((MAX - 3, MAX, &[], Some(MAX)))),
        ((MAX - 2, 3, 0), 1, 1, 1, &[], Err(Refused::TooLarge)),
        ((MAX, 1, 0), 1, 0, 1, &[], Err(Refused::TooLarge)),
        ((1 << 32, 0, 0), 1 << 31, 1, 1, &[], Ok((1 << 63, 1 << 63, &[], Some(1 << 63)))),
        ((1 << 32, 0, 0), 1 << 32, 0, 1, &[], Err(Refused::TooLarge)),
        ((1 << 32, 0, 0), 1, (1 << 32) - 1, 1, &[], Ok((1 << 32, 1 << 32, &[], Some(MAX - (1 << 32) + 1)))),
        ((1 << 32, 0, 0), 1, 1 << 32, 1, &[], Err(Refused::TooLarge)),
        ((1, 1, 8), 1, MAX / 2, 8, &[1], Ok((1, 2, &[Some(1)], Some(MAX)))),
        ((1, 1, 8), 1, MAX / 2, 8, &[2], Ok((1, 2, &[Some(2)], None))),
        ((1, 1, 8), 1, MAX / 2 + 1, 8, &[], Err(Refused::TooLarge)),
        // chunks of a shelf: as many as rows, one of all rows, two when one row is left over
        ((1, 1, MAX), 1, 0, 1, &[1, 2, 0], Ok((1, 2, &[Some(MAX), None, Some(0)], None))),
        ((1, 1, MAX), 1, 0, MAX, &[MAX, 1], Ok((1, 2, &[Some(MAX), Some(1)], None))),
        ((1, 1, MAX), 1, 0, MAX - 1, &[MAX / 2, MAX / 2 + 1], Ok((1, 2, &[Some(MAX - 1), None], None))),
        ((1, 1, MAX - 1), 1, 0, MAX, &[MAX], Ok((1, 2, &[Some(MAX)], Some(MAX)))),
        // a cache that does not fit, the caches of a shelf, all shelves, and the states beside them
        ((1, 2, 512), 1, 128, 512, &[MAX, 1], Ok((1, 3, &[Some(MAX), Some(1)], None))),
        ((1, 2, 512), 1, 128, 512, &[MAX, 0], Ok((1, 3, &[Some(MAX), Some(0)], None))),
        ((1, 2, 512), 1, 128, 512, &[MAX / 2, 0], Ok((1, 3, &[Some(MAX / 2), Some(0)], None))),
        ((1, 2, 512), 1, 128, 512, &[MAX / 2 - 192, 0], Ok((1, 3, &[Some(MAX / 2 - 192), Some(0)], Some(MAX - 1)))),
        ((1, 2, 512), 1, 128, 512, &[MAX / 2 - 191, 0], Ok((1, 3, &[Some(MAX / 2 - 191), Some(0)], None))),
        ((1, 0, 512), 1, 128, 512, &[MAX, 1], Ok((1, 1, &[Some(MAX), Some(1)], None))),
        ((1, 0, 512), 1, 128, 512, &[MAX, 0], Ok((1, 1, &[Some(MAX), Some(0)], Some(128)))),
        // chunks without rows, before anything else is looked at
        ((2, 3, 513), 4, 128, 0, &[1024, 512], Err(Refused::NoRows)),
        ((MAX, MAX, MAX), MAX, MAX, 0, &[MAX], Err(Refused::NoRows)),
        ((0, 0, 0), 0, 0, 0, &[], Err(Refused::NoRows)),
    ];

    fn recorded(case: &Case) -> (LaneKeep, Result<Sized, Refused>) {
        let &((slots, shelves, rows), .., want) = case;
        let want = want.map(|(lane_places, places, caches, packed)| Sized { lane_places, places, caches: caches.to_vec(), packed });
        (LaneKeep { slots, shelves, rows }, want)
    }

    /// The Rust sizes are the recorded ones, and so is whatever answers a load in this build.
    #[test]
    fn a_load_is_sized_as_recorded() {
        for case in RECORDED {
            let (&(_, lanes, state, chunk_rows, chunk_bytes, _), (keep, want)) = (case, recorded(case));
            assert_eq!(sized_in_rust(keep, lanes, state, chunk_rows, chunk_bytes), want, "{case:?}");
            assert_eq!(sized(keep, lanes, state, chunk_rows, chunk_bytes), want, "{case:?}");
            let asked = keep.retention(lanes, state, chunk_rows, chunk_bytes);
            match want {
                Ok(want) => {
                    let plan = asked.ok().unwrap();
                    assert_eq!((plan.lane_places as u64, plan.state_sizes().len() as u64, plan.packed_bytes().ok()), (want.lane_places, want.places, want.packed), "{case:?}");
                    assert!((0..chunk_bytes.len()).map(|cache| plan.cache_bytes(cache).ok()).eq(want.caches), "{case:?}");
                }
                Err(why) => assert_eq!(asked.err(), Some(if why == Refused::NoRows { NO_ROWS } else { OVERFLOW }), "{case:?}"),
            }
        }
    }

    /// The library in Rattle sizes the recorded loads as recorded, and every other load as Rust does: all
    /// combinations of numbers at the edges of 64 bits, of a chunk and of nothing, and many others.
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn rust_and_rattle_size_every_load_alike() {
        use gaudium_base::both::Dice;
        for case in RECORDED {
            let (&(_, lanes, state, chunk_rows, chunk_bytes, _), (keep, want)) = (case, recorded(case));
            assert_eq!(sized_in_rattle(keep, lanes, state, chunk_rows, chunk_bytes), want, "{case:?}");
        }
        const EDGES: [u64; 20] = [0, 1, 2, 3, 127, 128, 511, 512, 513, 4096, (1 << 32) - 1, 1 << 32, (1 << 32) + 1, MAX / 3, MAX / 2 - 1, MAX / 2, MAX / 2 + 1, MAX - 2, MAX - 1, MAX];
        let (mut dice, mut sized, mut refused) = (Dice(786), 0u32, [0u32; 2]);
        fn number(dice: &mut Dice, kind: usize) -> u64 {
            match kind % 4 {
                0 => EDGES[dice.below(EDGES.len())],
                1 => dice.next() >> dice.below(64),
                2 => dice.below(9) as u64,
                _ => 1 << dice.below(64),
            }
        }
        for turn in 0..400_000u32 {
            // (a turn in four has small numbers only, so that loads which are sized are among them often)
            let kind = |dice: &mut Dice| if turn % 4 == 0 { 2 } else { dice.below(4) };
            let [slots, shelves, rows, lanes, state, chunk_rows] = [(); 6].map(|()| {
                let kind = kind(&mut dice);
                number(&mut dice, kind)
            });
            let chunk_bytes: Vec<u64> = (0..dice.below(5))
                .map(|_| {
                    let kind = kind(&mut dice);
                    number(&mut dice, kind)
                })
                .collect();
            let keep = LaneKeep { slots, shelves, rows };
            let (rust, rattle) = (sized_in_rust(keep, lanes, state, chunk_rows, &chunk_bytes), sized_in_rattle(keep, lanes, state, chunk_rows, &chunk_bytes));
            assert_eq!(rust, rattle, "{keep:?} lanes {lanes} state {state} chunk rows {chunk_rows} chunks {chunk_bytes:?}");
            match rust {
                Ok(_) => sized += 1,
                Err(why) => refused[why as usize] += 1,
            }
        }
        // each answer was among them often
        assert!(sized > 10_000 && refused.iter().all(|&n| n > 10_000), "{sized} sized, {refused:?} refused");
    }
}
