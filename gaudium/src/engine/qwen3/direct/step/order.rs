//! Start the narrow BA projection first. Its gate can then run while
//! the accelerator computes the much larger QKVZ projection.
//! With separate Z, the recurrence can start once QKV and the gate are ready.
//! A prompt block uses one BA product per group of up to 64 rows.
use super::{DagBinder, Geometry, Node, NodeIoView, Result, Section};
use std::borrow::Cow;
#[derive(Default)]
pub(super) struct GateOrder {
    // Each run stores old section-local offsets in their new order.
    pub(super) runs: Vec<(usize, Cow<'static, [usize]>)>,
    // The recurrence output norm and gate run as two 256-row halves.
    pub(super) halves: bool,
    // QKV and Z are separate products (`z_split`). The pattern alone does not tell: two products of
    // 256 rows each move the same way.
    pub(super) split: bool,
}
pub(super) const SIDE_Z2: &[usize] = &[2, 3, 0, 1, 5, 4];
pub(super) const SIDE_Z4: &[usize] = &[2, 3, 4, 5, 0, 1, 7, 6];
pub(super) const SIDE8_SPLIT: &[usize]=&[2,3,4,5,6,7,8,9,0,12,1,10,11];
// Halved front: QKVZ and scale of rows 0..256 then 256..512, eight BA
// products, the convolution and norm of each half, and the gate. The MME
// runs BA, then both QKVZ halves. The TPC runs the gate, then each half's
// scale, convolution and norm, so the first half's prep overlaps the second
// half's projection.
pub(super) const SIDE8_HALVES: &[usize] = &[4, 5, 6, 7, 8, 9, 10, 11, 0, 2, 16, 1, 12, 13, 3, 14, 15];
// The same with BF16 products, which have no scale: QKVZ of both halves, eight BA products, the
// convolution and norm of each half, and the gate.
pub(super) const SIDE8_DENSE: &[usize] = &[2, 3, 4, 5, 6, 7, 8, 9, 0, 14, 1, 10, 11, 12, 13];
const SIDE4_SPLIT: &[usize] = &[2, 3, 4, 5, 0, 8, 1, 6, 7];
pub(super) const SIDE_Z: &[usize] = &[2, 0, 1, 4, 3]; // BA, QKV, Z, gate, prep

/// The order of a layer whose QKVZ projection is `products` whole products, with the scale of an
/// FP8 weight (`scale`), beside `ba` products of BA: BA, QKVZ, gate, scale, prep.
fn plain(products: usize, ba: usize, scale: bool) -> Vec<usize> {
    let first = products + usize::from(scale);
    let prep = first + ba;
    (first..prep).chain(0..products).chain([prep + 1]).chain(products..first).chain([prep]).collect()
}

/// Whether `pattern` holds every index below its length once.
fn permutes(pattern: &[usize]) -> bool {
    let mut seen = vec![false; pattern.len()];
    !pattern.is_empty() && pattern.iter().all(|&i| seen.get_mut(i).is_some_and(|s| !std::mem::replace(s, true)))
}

impl GateOrder {
    // TODO(rusty-bends-overhaul): disjoint, forward-only permutations
    // preserve every inferred tensor and explicit control dependency.
    pub(super) fn inverse(&self, len: usize) -> Result<Vec<usize>> {
        let mut dest = (0..len).collect::<Vec<_>>();
        let mut end = 0;
        for (start, pattern) in &self.runs {
            let start = *start;
            if start < end || start > len || pattern.len() > len - start || !permutes(pattern) {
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
        let mode = super::chunk::seed_mode();
        for (start, pat) in &self.runs {
            let (start, pat) = (*start, &**pat);
            // A seeded T512 split layer adds AX and X to their seeds. Check
            // the recurrence after this run is still exactly that.
            if [SIDE8_SPLIT, SIDE8_HALVES, SIDE8_DENSE].contains(&pat) && mode != super::chunk::Seed::Base {
                let half = mode == super::chunk::Seed::SeededHalf;
                super::chunk::validate_seeded(&again, start + pat.len(), half, self.halves)?;
            }
            if self.split {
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
    halves: bool,
    geom: &Geometry,
) -> Result<()> {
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
        let mm = if q { "fp8_gemm_bf16" } else { "gemm" };
        // A halved native front issues each QKVZ half with its own scale.
        let front = native && !packed && halves && width == 512;
        let (p, first) = &bounds[i];
        // The 27B's projection is one product. One of other sizes may take a product per 256 rows.
        let count = if front {
            2 * (1 + usize::from(q))
        } else if packed || geom.chunked_recurrence() {
            1 + usize::from(q) + usize::from(packed)
        } else {
            first.len().max(1 + usize::from(q))
        };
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
        let prep = if front { 4 } else { 2 };
        let split= (q || front) && native && matches!(width,256|512) && bounds.get(i+2).is_some_and(|e|e.1.len()==prep);
        check(2,"gdn_prep","gaudium_gdn_prep",if split{prep}else{1})?;
        check(3, "gdn_gate", "gaudium_gdn_gate", 1)?;
        layers += 1;
        let perm = Cow::Borrowed(match (slices, q) {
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
            (8, _) if split && (q || front) => {
                // A seeded layer must still lower as one recurrence, then
                // the two split output stages.
                if super::chunk::seed_mode() != super::chunk::Seed::Base {
                    let calls = super::chunk::recurrence_calls(8, true, super::chunk::seed_rounds());
                    check(4, "gdn", "gaudium_gdn_f32", calls)?;
                    // Norm and gate, once per 256-row half when halved.
                    let post = if q { "gaudium_gdn_post_fp8" } else { "gaudium_gdn_post" };
                    check(5, "gdn_post", post, if halves { 4 } else { 2 })?;
                }
                if !q {
                    SIDE8_DENSE
                } else if front {
                    SIDE8_HALVES
                } else {
                    SIDE8_SPLIT
                }
            }
            (4,true) if split => SIDE4_SPLIT,
            // (a 512-row tile of the native recurrence exists only split)
            (1 | 2 | 4 | 8, _) if !split && (slices < 8 || !geom.chunked_recurrence()) => {
                sections[*p].order.runs.push((first.start, Cow::Owned(plain(count - usize::from(q), slices, q))));
                sections[*p].order.halves = halves;
                continue;
            }
            _ => return Err("bad BA slices".into()),
        });
        sections[*p].order.runs.push((first.start, perm));
        sections[*p].order.split = packed;
        sections[*p].order.halves = halves;
    }
    let recurrent = geom.recurrent().count();
    if layers != recurrent {
        return Err(format!("expected {recurrent} DeltaNet layers, got {layers}").into());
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
        let plain = [
            (plain(1, 1, true), vec![2, 0, 4, 1, 3]),
            (plain(1, 1, false), vec![1, 0, 3, 2]),
            (plain(1, 2, true), vec![2, 3, 0, 5, 1, 4]),
            (plain(1, 2, false), vec![1, 2, 0, 4, 3]),
            (plain(1, 4, true), vec![2, 3, 4, 5, 0, 7, 1, 6]),
            (plain(1, 4, false), vec![1, 2, 3, 4, 0, 6, 5]),
            (plain(2, 4, true), vec![3, 4, 5, 6, 0, 1, 8, 2, 7]),
        ]
        .map(|(made, want)| {
            assert_eq!(made, want);
            made
        });
        let listed = [SIDE8_SPLIT, SIDE8_HALVES, SIDE8_DENSE, SIDE4_SPLIT, SIDE_Z, SIDE_Z2, SIDE_Z4];
        for pattern in listed.into_iter().map(<[usize]>::to_vec).chain(plain) {
            let mut schedule = GateOrder {
                runs: vec![(1, pattern.clone().into())],
                ..Default::default()
            };
            let end = 1 + pattern.len();
            assert!(schedule.inverse(end - 1).is_err());
            let indices = schedule.inverse(end + 1).unwrap();
            assert_eq!((indices[0], indices[end]), (0, end));
            for (new, &old) in pattern.iter().enumerate() {
                assert_eq!(indices[old + 1], new + 1);
            }
            schedule.runs.push((end - 1, pattern.into()));
            assert!(schedule.inverse(2 * end).is_err());
        }
        for wrong in [&[1, 1][..], &[1, 2], &[]] {
            assert!(GateOrder { runs: vec![(0, wrong.into())], ..Default::default() }.inverse(2).is_err());
        }
    }
}
