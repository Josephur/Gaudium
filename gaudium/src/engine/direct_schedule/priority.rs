//! A list schedule of one program by the priorities of its operations. It sees the operations, their
//! kinds, the bytes of their matrices and their edges, and no model, shape or address. The engine's
//! own order of decode steps and every candidate of the Rapid runner come from here.
use std::collections::BTreeSet;

/// Priorities of ready operations. Zero keeps the engine's original order.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weights(pub [i32; 6]);

/// The order of ready operations a decode step is launched in: the longest way to the end of the
/// step first, then what the most others wait for, and the other engine than the last one where the
/// ways are about as long. Rapid's name for it is `critical-alternate`.
pub const CRITICAL: Weights = Weights([0, 2, 1, 0, 0, -32]);

/// One operation as the scheduler sees it: `after` are its predecessors, all at lower places.
#[derive(Clone, Debug)]
pub struct Work {
    pub matrix: bool,
    pub bytes: u64,
    pub after: Vec<usize>,
}

/// Topological sort, prioritising matrix work, downstream depth, fanout,
/// matrix size, issue position and staying on the same engine respectively.
// TODO(rusty-bends-overhaul): each original index is issued once after every predecessor, regardless of score.
pub fn issue(work: &[Work], weights: Weights) -> Result<Vec<usize>, String> {
    let n = work.len();
    let mut children = vec![Vec::new(); n];
    let mut left = Vec::with_capacity(n);
    let mut depth = vec![0i64; n];
    let mut ready = BTreeSet::new();
    for (i, node) in work.iter().enumerate().rev() {
        let mut parents = BTreeSet::new();
        for &p in &node.after {
            if p >= i || !parents.insert(p) {
                return Err(format!("invalid edge {p} -> {i}"));
            }
            children[p].push(i);
            depth[p] = depth[p].max(depth[i] + 1);
        }
        if node.after.is_empty() {
            ready.insert(i);
        }
    }
    left.extend(work.iter().map(|w| w.after.len()));
    let [matrix, critical, fan, size, position, locality] = weights.0.map(i64::from);
    let priority: Vec<_> = work
        .iter()
        .enumerate()
        .map(|(i, w)| {
            matrix * i64::from(w.matrix)
                + critical * depth[i]
                + fan * children[i].len() as i64
                + size * i64::from(w.bytes.max(1).ilog2())
                + position * i as i64
        })
        .collect();
    let mut out = Vec::with_capacity(n);
    let mut last = None;
    while let Some(&i) = ready.iter().max_by_key(|&&j| {
        (
            priority[j] + locality * i64::from(last == Some(work[j].matrix)),
            std::cmp::Reverse(j),
        )
    }) {
        ready.remove(&i);
        last = Some(work[i].matrix);
        out.push(i);
        for &c in &children[i] {
            left[c] -= 1;
            if left[c] == 0 {
                ready.insert(c);
            }
        }
    }
    if out.len() != n {
        return Err("incomplete schedule".into());
    }
    Ok(out)
}

// TODO(rusty-bends-overhaul): changing issue order preserves the complete edge set and refuses omissions or duplications.
pub fn mapping(order: &[usize], work: &[Work]) -> Result<Vec<usize>, String> {
    let mut at = vec![usize::MAX; work.len()];
    if order.len() != work.len() {
        return Err("wrong schedule length".into());
    }
    for (new, &old) in order.iter().enumerate() {
        if old >= at.len()
            || at[old] != usize::MAX
            || work[old]
                .after
                .iter()
                .any(|&p| at.get(p).is_none_or(|&x| x >= new))
        {
            return Err(format!("invalid issue at {new}, source {old}"));
        }
        at[old] = new;
    }
    Ok(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph() -> Vec<Work> {
        (0..160)
            .map(|i| Work {
                matrix: i % 2 == 1,
                bytes: 100 * i as u64,
                after: (0..i).filter(|p| (p * 19 + i * 17) % 37 == 0).collect(),
            })
            .collect()
    }

    #[test]
    fn preserve_every_edge_and_refuse_bad_input() {
        let mut w = graph();
        for v in -10..=10 {
            let order = issue(&w, Weights([v, 3, -v, 6, 1, v])).unwrap();
            assert!(mapping(&order, &w).is_ok());
        }
        assert_eq!(
            issue(&w, Weights::default()).unwrap(),
            (0..w.len()).collect::<Vec<_>>()
        );
        assert!(mapping(&[0], &w).is_err());
        assert!(mapping(&vec![0; w.len()], &w).is_err());
        assert!(mapping(&(0..w.len()).rev().collect::<Vec<_>>(), &w).is_err());
        w[0].after = vec![3];
        assert!(issue(&w, Weights::default()).is_err());
        w[0].after.clear();
        w[3].after = vec![2, 2];
        assert!(issue(&w, Weights::default()).is_err());
    }

    /// A schedule of what the same priorities scheduled changes nothing, so a Rapid candidate with the
    /// priorities of the serving order is the control itself.
    #[test]
    fn the_same_priorities_keep_their_own_order() {
        let w = graph();
        let order = issue(&w, CRITICAL).unwrap();
        assert_eq!(order, issue(&w, CRITICAL).unwrap());
        assert!(order.iter().enumerate().any(|(i, &j)| i != j));
        let at = mapping(&order, &w).unwrap();
        let again: Vec<_> = order
            .iter()
            .map(|&i| Work {
                after: w[i].after.iter().map(|&p| at[p]).collect(),
                ..w[i].clone()
            })
            .collect();
        assert_eq!(issue(&again, CRITICAL).unwrap(), (0..w.len()).collect::<Vec<_>>());
    }
}
