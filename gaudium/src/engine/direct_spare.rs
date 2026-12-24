//! Programs a load has in several sizes: what serves each need, and what found no room.
use std::collections::BTreeMap;

/// What a load has for some of the widths, ascending: a program of a width serves every narrower need.
#[derive(Debug)]
pub(crate) struct ByWidth<T>(Vec<(u32, T)>);

impl<T> Default for ByWidth<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T> ByWidth<T> {
    pub(crate) fn insert(&mut self, width: u32, t: T) {
        let i = self.0.partition_point(|x| x.0 < width);
        self.0.insert(i, (width, t));
    }

    pub(crate) fn widths(&self) -> Vec<u32> {
        self.0.iter().map(|x| x.0).collect()
    }

    /// The entry of the narrowest width that is at least `need`, with its width.
    // TODO(rusty-bends-overhaul): the returned width is at least `need`, and no entry between them
    // is passed over.
    pub(crate) fn serving(&self, need: u32) -> Option<(u32, &T)> {
        self.0.get(self.0.partition_point(|x| x.0 < need)).map(|x| (x.0, &x.1))
    }

    /// The entry of the greatest width up to `most`, with its width.
    pub(crate) fn within(&self, most: u32) -> Option<(u32, &T)> {
        self.0[..self.0.partition_point(|x| x.0 <= most)].last().map(|x| (x.0, &x.1))
    }

    pub(crate) fn values(&self) -> impl Iterator<Item = &T> {
        self.0.iter().map(|x| &x.1)
    }

    pub(crate) fn into_values(self) -> impl Iterator<Item = T> {
        self.0.into_iter().map(|x| x.1)
    }
}

/// The spare programs a load found no room for: by kind, which ones.
#[derive(Default)]
pub(crate) struct LeftOut(BTreeMap<String, Vec<String>>);

impl LeftOut {
    pub(crate) fn add(&mut self, kind: String, which: String) {
        self.0.entry(kind).or_default().push(which);
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl std::fmt::Display for LeftOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.is_empty() {
            return f.write_str("no spare program left out");
        }
        f.write_str("left out for want of command memory:")?;
        for (i, (kind, which)) in self.0.iter().enumerate() {
            write!(f, "{} {kind} {}", if i > 0 { ";" } else { "" }, which.join(" "))?;
        }
        Ok(())
    }
}

/// The order to prepare programs of widths up to `most` in, by what each saves: the widest first,
/// which alone serves every need, then the powers of two, where contexts and the limits of clients
/// end, then the rest. A width saves the difference to the next one there is, for each need it
/// newly serves, and a need counts by its share of replies if every doubling has as many.
// TODO(rusty-bends-overhaul): the order starts with `most` and has every width up to it once.
pub(crate) fn saving_order(most: u32) -> Vec<u32> {
    let mut out: Vec<u32> = (most > 0).then_some(most).into_iter().collect();
    for doubling in [true, false] {
        let mut rest: Vec<u32> = (1..most).filter(|w| w.is_power_of_two() || !doubling).filter(|w| !out.contains(w)).collect();
        while let Some(i) = (0..rest.len()).max_by(|&a, &b| saves(&out, rest[a]).total_cmp(&saves(&out, rest[b]))) {
            out.push(rest.remove(i));
        }
    }
    out
}

/// What a program of width `w` saves beside those of the widths `have` (see [`saving_order`]).
fn saves(have: &[u32], w: u32) -> f64 {
    let next = have.iter().filter(|&&x| x > w).min().copied().unwrap_or(w);
    let below = have.iter().filter(|&&x| x < w).max().copied().unwrap_or(0);
    f64::from(next - w) * (below + 1..=w).map(|n| 1.0 / f64::from(n)).sum::<f64>()
}

/// Merges the `orders` of several kinds of programs, each with the share of the work its kind does:
/// the next one is always the first of a kind's rest that saves the most for all the work. Gives
/// the kind's place in `orders` and the width.
// TODO(rusty-bends-overhaul): every width of every kind is there once, those of a kind in its order.
pub(crate) fn merged(orders: &[(f64, Vec<u32>)]) -> Vec<(usize, u32)> {
    let mut at = vec![0; orders.len()];
    let mut out = vec![];
    loop {
        let mut best: Option<(f64, usize)> = None;
        for (kind, (share, order)) in orders.iter().enumerate() {
            if let Some(&w) = order.get(at[kind]) {
                let worth = if at[kind] == 0 { f64::INFINITY } else { share * saves(&order[..at[kind]], w) };
                if best.is_none_or(|b| worth > b.0) {
                    best = Some((worth, kind));
                }
            }
        }
        let Some((_, kind)) = best else { return out };
        out.push((kind, orders[kind].1[at[kind]]));
        at[kind] += 1;
    }
}

/// Prepares programs of the widths `order` (see [`saving_order`]), each by `make` while there is
/// room, which gets its place in `order`. Without the one of width `most` the load needs `alone`
/// for what no other holds, so that runs once before a narrower program takes room. Returns what
/// there is, and the widths without room.
// TODO(rusty-bends-overhaul): every need up to `most` has a program, or `alone` ran.
pub(crate) fn fill<C, T, E>(
    c: &mut C,
    most: u32,
    order: &[u32],
    mut make: impl FnMut(&mut C, usize) -> Result<Option<T>, E>,
    alone: impl FnOnce(&mut C) -> Result<(), E>,
) -> Result<(ByWidth<T>, Vec<u32>), E> {
    let (mut have, mut left) = (ByWidth::default(), vec![]);
    let mut one = |c: &mut C, i: usize, have: &mut ByWidth<T>| -> Result<(), E> {
        match make(c, i)? {
            Some(t) => have.insert(order[i], t),
            None => left.push(order[i]),
        }
        Ok(())
    };
    let first = usize::from(order.first() == Some(&most));
    (0..first).try_for_each(|i| one(c, i, &mut have))?;
    if have.serving(most).is_none() {
        alone(c)?;
    }
    (first..order.len()).try_for_each(|i| one(c, i, &mut have))?;
    Ok((have, left))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_narrowest_width_that_serves_a_need_is_taken() {
        let mut have = ByWidth::default();
        assert!(have.serving(1).is_none() && have.within(9).is_none());
        for w in [8, 1, 3] {
            have.insert(w, 10 * w);
        }
        assert_eq!(have.widths(), [1, 3, 8]);
        let got: Vec<_> = (0..=9).map(|need| have.serving(need).map(|x| (x.0, *x.1))).collect();
        assert_eq!(got[..4], [Some((1, 10)), Some((1, 10)), Some((3, 30)), Some((3, 30))]);
        assert!(got[4..9].iter().all(|x| *x == Some((8, 80))) && got[9].is_none());
        assert_eq!((have.within(7).map(|x| x.0), have.within(0).map(|x| x.0)), (Some(3), None));
        assert_eq!(have.into_values().collect::<Vec<_>>(), [10, 30, 80]);
    }

    #[test]
    fn the_programs_left_out_are_named_by_kind() {
        let mut l = LeftOut::default();
        assert!(l.is_empty());
        assert_eq!(l.to_string(), "no spare program left out");
        l.add("plain steps over chunks".into(), "3".into());
        l.add("tile 0 layer 5 chunks".into(), "1+4".into());
        l.add("plain steps over chunks".into(), "5".into());
        assert_eq!(l.to_string(), "left out for want of command memory: plain steps over chunks 3 5; tile 0 layer 5 chunks 1+4");
    }

    #[test]
    fn the_widest_program_comes_first_and_every_width_once() {
        assert!(saving_order(0).is_empty());
        for most in 1..=64 {
            let order = saving_order(most);
            assert_eq!(order[0], most);
            let mut all = order.clone();
            all.sort_unstable();
            assert_eq!(all, (1..=most).collect::<Vec<_>>());
            // whatever is left out behind the first, no need is without a program
            for n in 1..=order.len() {
                let mut have = ByWidth::default();
                order[..n].iter().for_each(|&w| have.insert(w, ()));
                assert!((1..=most).all(|need| have.serving(need).is_some_and(|x| x.0 >= need)));
            }
        }
        assert_eq!(saving_order(16)[..8], [16, 4, 8, 2, 1, 12, 6, 10]);
    }

    // Kinds that do as much work take turns, and one that does little comes in where it saves most.
    #[test]
    fn kinds_of_programs_are_merged_by_what_they_save() {
        let powers = vec![64, 16, 4, 32, 8, 2, 1];
        let got = merged(&[(1.0, powers.clone()), (1.0, powers.clone()), (0.125, powers.clone())]);
        assert_eq!(got[..12], [(0, 64), (1, 64), (2, 64), (0, 16), (1, 16), (0, 4), (1, 4), (0, 32), (1, 32), (2, 16), (0, 8), (1, 8)]);
        for kind in 0..3 {
            assert_eq!(got.iter().filter(|x| x.0 == kind).map(|x| x.1).collect::<Vec<_>>(), powers);
        }
        assert_eq!(merged(&[(1.0, saving_order(16))]).into_iter().map(|x| x.1).collect::<Vec<_>>(), saving_order(16));
        assert!(merged(&[]).is_empty() && merged(&[(1.0, vec![])]).is_empty());
    }

    // A pool of `room` pages, where a program of width w takes 100 + 5 w: whatever it holds, every
    // need has a program if the widest one fits, and else the programs `alone`, which were
    // prepared before any narrower one.
    #[test]
    fn every_need_has_a_program_whatever_the_room() -> Result<(), String> {
        const ALONE: u32 = 120;
        for most in [1, 2, 3, 4, 8, 13, 16] {
            let order = saving_order(most);
            for room in (ALONE..3000).step_by(7) {
                for order in [&order[..], &order[1..]] {
                    let mut pool = (room, false);
                    let make = |c: &mut (u32, bool), i: usize| {
                        let pages = 100 + 5 * order[i];
                        Ok(c.0.checked_sub(pages).map(|rest| {
                            c.0 = rest;
                            pages
                        }))
                    };
                    let alone = |c: &mut (u32, bool)| {
                        *c = (c.0.checked_sub(ALONE).ok_or("no room for what the load needs")?, true);
                        Ok::<_, String>(())
                    };
                    let (have, left) = fill(&mut pool, most, order, make, alone)?;
                    assert!(pool.1 || (1..=most).all(|need| have.serving(need).is_some()), "{most} in {room}");
                    assert_eq!(pool.1, have.serving(most).is_none());
                    assert_eq!(have.widths().len() + left.len(), order.len());
                }
            }
        }
        Ok(())
    }
}
