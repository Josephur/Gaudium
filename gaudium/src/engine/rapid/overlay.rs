//! The candidate's programs that are on the card beside the load's own.
//!
//! A candidate's program is prepared beside the program of the load it stands in for, which stays.
//! A timed round needs all of them on the card before its clock starts, so a candidate that does
//! not fit is refused. A token replay meets the programs of every tile width, and on a large model
//! those do not fit a second time. There each is prepared once when the candidate is bound, which
//! shows that it is valid and fits alone. Later the ones used longest ago leave the card when
//! another needs their pages, and come back when the replay meets them again.
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct Overlay<P> {
    /// By the load's own program: the candidate's, and when it was last used.
    held: BTreeMap<u64, (u64, P)>,
    /// The load's programs whose candidate program left the card.
    out: BTreeSet<u64>,
    clock: u64,
    returned: usize,
}

impl<P> Default for Overlay<P> {
    fn default() -> Self {
        Self {
            held: BTreeMap::new(),
            out: BTreeSet::new(),
            clock: 0,
            returned: 0,
        }
    }
}

impl<P> Overlay<P> {
    /// The candidate's program for `key` while it is on the card. Asking counts as a use.
    pub(super) fn held(&mut self, key: u64) -> Option<&P> {
        self.clock += 1;
        let now = self.clock;
        self.held.get_mut(&key).map(|(at, program)| {
            *at = now;
            &*program
        })
    }

    /// Whether the candidate has a program for `key` that left the card.
    pub(super) fn left(&self, key: u64) -> bool {
        self.out.contains(&key)
    }

    /// How often a program came back that had left.
    pub(super) fn returned(&self) -> usize {
        self.returned
    }

    /// Puts the candidate's program for `key` on the card. With `paging`, while `build` is `short`
    /// of room the program used longest ago leaves through `release`. With nothing left to
    /// release, the error of `build` stands: the program fits no arena beside the load.
    // TODO(rusty-bends-overhaul): a program leaves only through `release`, none is held twice,
    // and a failed attempt changes nothing but which programs are on the card.
    pub(super) fn place<C, E>(
        &mut self,
        key: u64,
        paging: bool,
        card: &mut C,
        mut build: impl FnMut(&mut C) -> Result<P, E>,
        short: impl Fn(&E) -> bool,
        mut release: impl FnMut(&mut C, P) -> Result<(), E>,
    ) -> Result<&P, E> {
        if let Some((_, old)) = self.held.remove(&key) {
            release(card, old)?;
        }
        let program = loop {
            match build(card) {
                Err(e) if paging && short(&e) => {
                    let oldest = self.held.iter().min_by_key(|(_, (at, _))| *at).map(|(k, _)| *k);
                    let Some((_, old)) = oldest.and_then(|k| self.held.remove(&k)) else {
                        return Err(e);
                    };
                    self.out.extend(oldest);
                    release(card, old)?;
                }
                built => break built?,
            }
        };
        self.clock += 1;
        self.returned += usize::from(self.out.remove(&key));
        Ok(&self.held.entry(key).or_insert((self.clock, program)).1)
    }

    /// Every program on the card, for its release. None has left afterwards.
    pub(super) fn drain(&mut self) -> Vec<P> {
        self.out.clear();
        std::mem::take(&mut self.held).into_values().map(|(_, program)| program).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Command pages as a session hands them out: a program takes the first free run that holds it.
    struct Arena(Vec<bool>);
    const SHORT: &str = "short";

    impl Arena {
        /// `own` pages of the load in front of `free` pages.
        fn loaded(own: usize, free: usize) -> Self {
            let mut pages = vec![true; own];
            pages.resize(own + free, false);
            Self(pages)
        }
        fn free(&self) -> usize {
            self.0.iter().filter(|used| !**used).count()
        }
        fn take(&mut self, pages: usize) -> Result<(usize, usize), &'static str> {
            let mut run = 0;
            for at in 0..self.0.len() {
                run = if self.0[at] { 0 } else { run + 1 };
                if run == pages {
                    let first = at + 1 - pages;
                    self.0[first..=at].fill(true);
                    return Ok((first, pages));
                }
            }
            Err(SHORT)
        }
        fn give(&mut self, (first, pages): (usize, usize)) -> Result<(), &'static str> {
            assert!(self.0[first..first + pages].iter().all(|used| *used));
            self.0[first..first + pages].fill(false);
            Ok(())
        }
    }

    fn place(o: &mut Overlay<(usize, usize)>, a: &mut Arena, key: u64, pages: usize, paging: bool) -> Result<(), &'static str> {
        o.place(key, paging, a, |a| a.take(pages), |e| *e == SHORT, Arena::give).map(drop)
    }

    /// The prompt programs of a load whose replay met all of them: `(pages, programs)` by tile
    /// width, the widest first, and the pages left free beside them.
    const WIDTHS: [(usize, u64); 5] = [(5589, 9), (3001, 9), (2718, 9), (2521, 9), (106, 1)];
    const FREE: usize = 10_147;

    /// `(key, pages)` of each program, in the order a block of the replay meets them.
    fn programs() -> Vec<(u64, usize)> {
        let mut all = Vec::new();
        for (width, (pages, count)) in WIDTHS.into_iter().enumerate() {
            for i in 0..count {
                let share = pages / count as usize + usize::from(i == 0) * (pages % count as usize);
                all.push((width as u64 * 100 + i, share));
            }
        }
        all
    }

    #[test]
    fn a_timed_candidate_that_does_not_fit_beside_the_load_is_refused() {
        let (mut o, mut a) = (Overlay::default(), Arena::loaded(20_000, FREE));
        let all = programs();
        assert!(all.iter().map(|p| p.1).sum::<usize>() > FREE);
        let bound = all.iter().try_for_each(|&(key, pages)| place(&mut o, &mut a, key, pages, false));
        assert_eq!(bound, Err(SHORT));
        assert_eq!(o.returned(), 0);
        o.drain().into_iter().for_each(|p| a.give(p).unwrap());
        assert_eq!(a.free(), FREE);
    }

    #[test]
    fn a_replay_candidate_larger_than_the_free_pages_binds_and_runs_every_program() {
        let (mut o, mut a) = (Overlay::default(), Arena::loaded(20_000, FREE));
        let all = programs();
        // Binding: each program is on the card once, so each is known to fit.
        for &(key, pages) in &all {
            place(&mut o, &mut a, key, pages, true).unwrap();
            assert!(o.held(key).is_some());
        }
        assert_eq!(o.returned(), 0);
        assert!(all.iter().any(|p| o.left(p.0)));
        // Three blocks of the replay: a program is either on the card or known to have left, and
        // the candidate's own runs wherever the load's is submitted.
        let mut ran = 0;
        for _ in 0..3 {
            for &(key, pages) in &all {
                if o.held(key).is_none() {
                    assert!(o.left(key));
                    place(&mut o, &mut a, key, pages, true).unwrap();
                }
                assert_eq!(o.held(key).map(|p| p.1), Some(pages));
                assert!(!o.left(key));
                ran += 1;
            }
        }
        assert_eq!(ran, 3 * all.len());
        assert!(o.returned() > 0);
        o.drain().into_iter().for_each(|p| a.give(p).unwrap());
        assert_eq!(a.free(), FREE);
        assert!(all.iter().all(|p| !o.left(p.0)));
    }

    #[test]
    fn a_program_that_fits_no_free_run_is_refused_once_nothing_is_left_to_release() {
        let (mut o, mut a) = (Overlay::default(), Arena::loaded(64, 100));
        place(&mut o, &mut a, 1, 60, true).unwrap();
        place(&mut o, &mut a, 2, 30, true).unwrap();
        assert_eq!(place(&mut o, &mut a, 3, 101, true), Err(SHORT));
        // Both gave way before the refusal, and both may come back.
        assert!(o.left(1) && o.left(2) && !o.left(3));
        assert_eq!(a.free(), 100);
        place(&mut o, &mut a, 1, 60, true).unwrap();
        assert_eq!(o.returned(), 1);
    }

    #[test]
    fn the_program_used_longest_ago_leaves_first() {
        let (mut o, mut a) = (Overlay::default(), Arena::loaded(0, 90));
        for key in 1..=3 {
            place(&mut o, &mut a, key, 30, true).unwrap();
        }
        assert!(o.held(1).is_some());
        place(&mut o, &mut a, 4, 30, true).unwrap();
        assert!(o.left(2) && !o.left(1) && !o.left(3));
        // Free pages in pieces do not count: with 3 and 1 gone, 30 pages are free on each side of
        // 4, so it leaves as well before one run holds the new program.
        place(&mut o, &mut a, 5, 60, true).unwrap();
        assert!(o.left(3) && o.left(1) && o.left(4));
        assert!(o.held(5).is_some());
    }
}
