//! Start the narrow BA projection first. Its gate can then run while
//! the accelerator computes the much larger QKVZ projection.
//! With separate Z, the recurrence can start once QKV and the gate are ready.
//! A prompt block uses one BA product per group of up to 64 rows.
use super::{DagBinder, Node, NodeIoView, Result, Section};
#[derive(Default)]
pub(super) struct GateOrder {
    // Each run stores old section-local offsets in their new order.
    pub(super) runs: Vec<(usize, &'static [usize])>,
}
pub(super) const SIDE_Z2: &[usize] = &[2, 3, 0, 1, 5, 4];
pub(super) const SIDE_Z4: &[usize] = &[2, 3, 4, 5, 0, 1, 7, 6];
const SIDE2_Q: &[usize] = &[2, 3, 0, 5, 1, 4];
const SIDE2_B: &[usize] = &[1, 2, 0, 4, 3];
const SIDE4_Q: &[usize] = &[2, 3, 4, 5, 0, 7, 1, 6];
// SIDE4_Q with the prep replaced by its two split stages, in that order.
const SIDE4_SPLIT: &[usize] = &[2, 3, 4, 5, 0, 8, 1, 6, 7];
const SIDE4_B: &[usize] = &[1, 2, 3, 4, 0, 6, 5];
const SIDE_Q: &[usize] = &[2, 0, 4, 1, 3]; // BA, QKVZ, gate, scale, prep
pub(super) const SIDE_Z: &[usize] = &[2, 0, 1, 4, 3]; // BA, QKV, Z, gate, prep
const SIDE_B: &[usize] = &[1, 0, 3, 2]; // BA, QKVZ, gate, prep
impl GateOrder {
    // TODO(rusty-bends-overhaul): disjoint, forward-only permutations
    // preserve every inferred tensor and explicit control dependency.
    pub(super) fn inverse(&self, len: usize) -> Result<Vec<usize>> {
        let mut dest = (0..len).collect::<Vec<_>>();
        let mut end = 0;
        for &(start, pattern) in &self.runs {
            if start < end
                || start > len
                || pattern.len() > len - start
                || ![
                    SIDE_Q,
                    SIDE_B,
                    SIDE2_Q,
                    SIDE2_B,
                    SIDE4_Q,
                    SIDE4_SPLIT,
                    SIDE4_B,
                    SIDE_Z,
                    SIDE_Z2,
                    SIDE_Z4,
                ]
                .contains(&pattern)
            {
                return Err("invalid order range".into());
            }
            end = start + pattern.len();
            for (i, &old) in pattern.iter().enumerate() {
                dest[start + old] = start + i;
            }
        }
        Ok(dest)
    }
    pub(super) fn apply(&self, b: &DagBinder<'_>, nodes: Vec<Node>) -> Result<Vec<Node>> {
        if self.runs.is_empty() {
            return Ok(nodes);
        }
        let dest = self.inverse(nodes.len())?;
        let mut out = vec![None; nodes.len()];
        for (old, mut node) in nodes.into_iter().enumerate() {
            let to = dest[old];
            for edge in &mut node.after {
                if *edge >= old || dest[*edge] >= to {
                    return Err(format!("order would reverse edge {} -> {}", *edge, old).into());
                }
                *edge = dest[*edge];
            }
            if out[to].replace(node).is_some() {
                return Err("duplicate order index".into());
            }
        }
        let out = out
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or("unfilled order index")?;
        let edges = out.iter().map(|n| n.after.clone()).collect::<Vec<_>>();
        // The SDK must still accept every view without adding a single
        // dependency. Equality here checks both control and tensor edges.
        let again = b.with_tiled_dependencies(out)?;
        if again.iter().zip(&edges).any(|(n, e)| n.after != *e) {
            return Err("order changed dataflow".into());
        }
        for &(start, pat) in &self.runs {
            if [SIDE_Z, SIDE_Z2, SIDE_Z4].contains(&pat) {
                let offset = start + (pat.len() - 5);
                if matches!(
                    again.get(offset + 5).map(|n| &n.op),
                    Some(super::Operation::DenseF32(_))
                ) {
                    super::chunk::validate(&again, offset)?;
                } else {
                    super::z_split::validate_edges(&again, offset)?;
                }
            }
        }
        Ok(again)
    }
}

pub(super) fn schedule_gates(
    nodes: &[NodeIoView<'_>],
    bounds: &[(usize, std::ops::Range<usize>)],
    sections: &mut [Section],
    width: u32,
    packed: bool,
    native: bool,
    split: bool,
) -> Result<()> {
    // TODO(rusty-bends-overhaul): split stages occur only in a native 256-row
    // FP8 tile, and every one of its DeltaNet layers lowers both splits.
    if split && (!native || packed || width != 256) {
        return Err("split DeltaNet stages outside a native FP8 T256 tile".into());
    }
    let mut layers = 0;
    for (i, n) in nodes.iter().enumerate() {
        let Some((layer, tail)) = n.name.split_once('_') else {
            continue;
        };
        if !layer
            .strip_prefix('L')
            .is_some_and(|a| a.parse::<u32>().is_ok())
        {
            continue;
        }
        if tail != "qkvz_gemm" {
            continue;
        }
        let q = n.guid == "fp8_gemm_bf16";
        if split && !q {
            return Err("split DeltaNet stages need FP8 QKVZ".into());
        }
        let mm = if q { "fp8_gemm_bf16" } else { "gemm" };
        let count = 1 + usize::from(q) + usize::from(packed);
        let (p, first) = &bounds[i];
        let mut next = first.start;
        let mut check = |j: usize, end: &str, guid: &str, calls: usize| -> Result<()> {
            let x = nodes.get(i + j).ok_or("truncated order group")?;
            let (s, span) = &bounds[i + j];
            if x.name != format!("{layer}_{end}")
                || x.guid != guid
                || p != s
                || span.start != next
                || span.len() != calls
            {
                return Err(format!("order signature changed at {}", x.name).into());
            }
            next = span.end;
            Ok(())
        };
        check(0, "qkvz_gemm", mm, count)?;
        let slices = (width as usize).div_ceil(64);
        check(1, "ba_gemm", "gemm", slices)?;
        check(2, "gdn_prep", "gaudium_gdn_prep", 1 + usize::from(split))?;
        check(3, "gdn_gate", "gaudium_gdn_gate", 1)?;
        if split {
            // Only the order of the first four nodes changes. Confirm the
            // rest of the layer still lowers as one recurrence and two output stages.
            check(4, "gdn", "gaudium_gdn_f32", 20 + 4 * slices)?;
            check(5, "gdn_post", "gaudium_gdn_post_fp8", 2)?;
        }
        layers += 1;
        let perm = match (slices, q) {
            (1, true) => SIDE_Q,
            (1 | 2 | 4, false) if packed => {
                check(
                    4,
                    "gdn",
                    if width == 1 || width >= 64 {
                        "gaudium_gdn_f32"
                    } else {
                        "gaudium_gdn_f32r"
                    },
                    if native { 20 + 4 * slices } else { 1 },
                )?;
                check(5, "gdn_post", "gaudium_gdn_post", 1)?;
                match slices {
                    1 => SIDE_Z,
                    2 => SIDE_Z2,
                    4 => SIDE_Z4,
                    _ => unreachable!(),
                }
            }
            (1, false) => SIDE_B,
            (2, true) => SIDE2_Q,
            (2, false) => SIDE2_B,
            (4, true) if split => SIDE4_SPLIT,
            (4, true) => SIDE4_Q,
            (4, false) => SIDE4_B,
            _ => return Err("bad BA slices".into()),
        };
        sections[*p].order.runs.push((first.start, perm));
    }
    if layers != 48 {
        return Err(format!("expected 48 DeltaNet layers, got {layers}").into());
    }
    for part in sections.iter() {
        part.order.inverse(part.len())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_disjoint_gate_moves_are_allowed() {
        for pattern in [
            SIDE_Q,
            SIDE_B,
            SIDE2_Q,
            SIDE2_B,
            SIDE4_Q,
            SIDE4_SPLIT,
            SIDE4_B,
            SIDE_Z,
            SIDE_Z2,
            SIDE_Z4,
        ] {
            let mut schedule = GateOrder {
                runs: vec![(1, pattern)],
            };
            let end = 1 + pattern.len();
            assert!(schedule.inverse(end - 1).is_err());
            let indices = schedule.inverse(end + 1).unwrap();
            assert_eq!((indices[0], indices[end]), (0, end));
            for (new, &old) in pattern.iter().enumerate() {
                assert_eq!(indices[old + 1], new + 1);
            }
            schedule.runs.push((end - 1, pattern));
            assert!(schedule.inverse(2 * end).is_err());
        }
        assert!(GateOrder {
            runs: vec![(0, &[1, 1])]
        }
        .inverse(2)
        .is_err());
    }

    #[test]
    fn split_prep_keeps_the_fp8_issue_order() {
        // QKVZ = 0..2, BA = 2..6, prep = 6, gate = 7. The split prep stages
        // take the prep's single place, A before B. Nothing else moves.
        let expanded = SIDE4_Q
            .iter()
            .flat_map(|&old| match old {
                0..=5 => vec![old],
                6 => vec![6, 7],
                _ => vec![old + 1],
            })
            .collect::<Vec<_>>();
        assert_eq!(expanded, SIDE4_SPLIT);
        let order = GateOrder {
            runs: vec![(3, SIDE4_SPLIT)],
        };
        let dest = order.inverse(3 + SIDE4_SPLIT.len()).unwrap();
        // Prep A precedes prep B, and the gate precedes both.
        assert!(dest[3 + 6] < dest[3 + 7]);
        assert!(dest[3 + 8] < dest[3 + 6]);
        assert!(GateOrder {
            runs: vec![(0, SIDE4_SPLIT)],
        }
        .inverse(SIDE4_SPLIT.len() - 1)
        .is_err());
    }
}
