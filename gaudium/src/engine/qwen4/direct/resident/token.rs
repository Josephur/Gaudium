//! Schedule the single-row token graph. Compact trains follow their
//! publishers at the new physical offsets. Single-tile projections can
//! overlap adjacent TPC launches when all shared operands are read-only.
use super::{
    contract, Authenticated, DagBinder, DagSession, Gemm, Graph, Kernels, Node, Program, Ready,
    Result, StagedKernel, Tensor, Work,
};
use g2cf_exec::packets::dag::ParallelGemm;
use g2cf_exec::tpc::{KernelWindow, Operand, WindowPacking};
use g2cf_mme_desc::{BLayout, Input};
use std::collections::BTreeMap;

// Digest of the ordered TPC text pins and little-endian worker counts.
// A new program, worker grid or text requires rechecking the placements.
const VISITS: [u8; 48] = super::super::abi::pin(
    "0be8ea80a448b6c937c2cc268e8719b21c03729593b81e96c0e92e130e76b79fc7ba4df2ee6a5d3c6c8af17b94e751fa",
);

fn visits(g: &Graph<'_>) -> Result<Vec<(&'static str, u32)>> {
    let mut profile = Vec::new();
    let mut calls = Vec::new();
    for name in g.plan.levels.iter().flatten() {
        let node = g
            .nodes
            .get(name.as_str())
            .ok_or("unknown token operation")?;
        let Some(p) = contract(node.guid) else {
            continue;
        };
        let s = p.space;
        let workers = s
            .grid
            .into_iter()
            .zip(s.box_size)
            .try_fold(1u32, |count, (n, w)| {
                if w == 0 || n < w {
                    return None;
                }
                count.checked_mul(n.div_ceil(w))
            })
            .ok_or("invalid token grid")?;
        if s.first_tpc != 0 || workers > 24 {
            return Err("unexpected token worker set".into());
        }
        profile.extend_from_slice(&p.spec.text_sha384);
        profile.extend_from_slice(&workers.to_le_bytes());
        calls.push((p.file, workers));
    }
    let found = g2cf_proto::crypto::sha384(&profile);
    if found != VISITS {
        let hex: String = found.iter().map(|b| format!("{b:02x}")).collect();
        return Err(format!("unqualified Direct token kernel sequence {hex}").into());
    }
    Ok(calls)
}

pub(super) struct Placement {
    members: Vec<&'static str>,
    window: KernelWindow,
}

// TODO(rusty-bends-overhaul): every entry retains its original checked
// arguments and VLM mode. Only the SDK may elide a fetch within a list.
pub(super) fn pack(g: &Graph<'_>, kernels: &Kernels<'_>) -> Result<Vec<Placement>> {
    let names = kernels.keys().copied().collect::<Vec<_>>();
    let inputs = kernels.values().collect::<Vec<_>>();
    let calls = visits(g)?
        .into_iter()
        .map(|(name, width)| {
            let i = names
                .binary_search(&name)
                .map_err(|_| "unstaged token program")?;
            Ok((i, width))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut placements = Vec::new();
    for (indices, window) in KernelWindow::pack(&inputs, &[&calls], WindowPacking::Mixed32)? {
        let members = indices.into_iter().map(|i| names[i]).collect();
        placements.push(Placement { members, window });
    }
    Ok(placements)
}

type Entries<'a> = BTreeMap<&'static str, (StagedKernel, Authenticated<'a>)>;

pub(super) fn stage<'a>(
    session: &mut DagSession,
    kernels: &'a Kernels<'a>,
    pack: &'a [Placement],
) -> Result<Entries<'a>> {
    let mut shared = Entries::new();
    for p in pack {
        let mut slot = None;
        for &name in &p.members {
            let k = &kernels[name];
            let entry = p.window.entry(k)?;
            if entry.small_vlm() != k.small_vlm() || shared.contains_key(name) {
                return Err("invalid shared Direct token entry".into());
            }
            let staged = match slot {
                Some(handle) => handle,
                None => {
                    let handle = session.stage_kernel(&entry)?;
                    slot = Some(handle);
                    handle
                }
            };
            shared.insert(name, (staged, entry));
        }
    }
    Ok(shared)
}

fn overlap((base, len): (u64, u64), (other, size): (u64, u64)) -> bool {
    base < other.saturating_add(size) && other < base.saturating_add(len)
}

fn independent(g: &Gemm, p: &Program, tensors: &[Tensor]) -> bool {
    g.tile_count() == 1
        && p.spec.operands.len() == tensors.len()
        && g.matrix_spans().iter().enumerate().all(|(i, &span)| {
            tensors.iter().zip(p.spec.operands).all(|(t, role)| {
                (i != 2 && matches!(role, Operand::Input(_)))
                    || !overlap(span, (t.buffer.address(), t.buffer.bytes()))
            })
        })
}

fn can_cross(a: &Gemm, b: &Gemm) -> bool {
    apart(a.matrix_spans(), b.matrix_spans())
}

/// Whether neither of two products writes what the other reads or writes.
fn apart(left: [(u64, u64); 3], right: [(u64, u64); 3]) -> bool {
    !left.iter().any(|&s| overlap(s, right[2])) && !right.iter().any(|&s| overlap(s, left[2]))
}

fn packed(g: &Gemm) -> bool {
    let [_, k, n] = g.dimensions();
    g.tile_count() == 1
        && g.input() == Input::Bf16
        && g.b_layout() == BLayout::Kn
        && g.row_strides() == [k, n, n]
        && g.matrix_spans()
            .iter()
            .all(|(addr, _)| addr.is_multiple_of(super::CACHE_LINE))
}

// TODO(rusty-bends-overhaul): an injection may move to its
// sibling only across disjoint writes. Both products consume precisely
// the same A. The single resulting WD occupies one zero word before the
// layer's publisher. No operation can move across the publication.
pub(super) fn join(ops: &mut [Work], second: Gemm) -> Result<bool> {
    let (k, back) = match second.dimensions() {
        [1, 8192, 4] => (8192, 5),
        _ => return Ok(false),
    };
    let start = ops
        .len()
        .checked_sub(back)
        .ok_or("missing token projection")?;
    let [Work::Dense(first), rest @ ..] = &ops[start..] else {
        return Err("wrong token projection order".into());
    };
    if first.dimensions() != [1, k, 256]
        || first.matrix_spans()[0] != second.matrix_spans()[0]
        || !packed(first)
        || !packed(&second)
        || !can_cross(first, &second)
        || !rest.iter().all(|op| match op {
            Work::Dense(g) => can_cross(g, &second),
            Work::Tpc(p, args, _) if p.file != super::point::PLAN => independent(&second, p, args),
            _ => false,
        })
    {
        return Err("unqualified token projection pair".into());
    }
    ops[start] = Work::Parallel(*first, second);
    Ok(true)
}

pub(super) fn companions(ops: &[Work]) -> Vec<ParallelGemm> {
    ops.iter()
        .enumerate()
        .filter_map(|(node, op)| match op {
            Work::Parallel(_, second) => Some(ParallelGemm {
                node,
                second: *second,
            }),
            _ => None,
        })
        .collect()
}

// TODO(rusty-bends-overhaul): move only siblings between the same two
// TPC launches. Neither product of the router and the shared expert's gate
// touches the other projection's output, and that one can overlap the
// kernel that picks the experts.
pub(super) fn order(ops: &mut [Work]) -> Vec<usize> {
    for end in 4..ops.len() {
        if let [Work::Tpc(..), Work::Dense(g), Work::Fp32(router), Work::Dense(gate), Work::Tpc(p, args, _)] =
            &ops[end - 4..=end]
        {
            if gate.dimensions() == [1, 2048, 1]
                && independent(g, p, args)
                && apart(g.matrix_spans(), router.matrix_spans())
                && can_cross(g, gate)
            {
                ops[end - 3..end].rotate_left(1);
            }
        }
    }
    let mut pairs = Vec::new();
    for (i, two) in ops.windows(2).enumerate() {
        if pairs.last() == Some(&i) {
            continue;
        }
        match two {
            [Work::Dense(g), Work::Tpc(p, args, _)] | [Work::Tpc(p, args, _), Work::Dense(g)]
                if independent(g, p, args) =>
            {
                pairs.push(i + 1)
            }
            _ => (),
        }
    }
    pairs
}

// The SDK infers data dependencies again before accepting a hint. Only
// the optional boundary between the two neighbors may disappear. Every
// state, route, and explicit dependency outside that edge must survive.
pub(super) fn bind(
    ops: &[Work],
    binder: &DagBinder<'_>,
    ready: &Ready<'_>,
    pairs: &[usize],
) -> Result<Vec<Node>> {
    let mut nodes = ops
        .iter()
        .zip(super::dependencies(ops))
        .map(|(op, after)| {
            Ok(Node {
                op: op.bind(binder, ready)?,
                after,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if pairs.is_empty() {
        return Ok(nodes);
    }
    for &i in pairs {
        if nodes[i].after.pop() != Some(i - 1) {
            return Err("missing projection boundary".into());
        }
    }
    Ok(binder.with_adjacent_pairs(nodes, pairs)?)
}

#[cfg(test)]
mod tests {
    use super::super::{dependencies, observer_planes, DecodePlan, Objects, GROUPS, ROUTE_SPACE};
    use super::*;
    use crate::engine::qwen4::tests::spec_35b;
    use g2cf_exec::arena::Arena;

    #[test]
    fn changed_kernel_order_requires_a_new_profile() -> Result<()> {
        let (mut plan, gb) = DecodePlan::token(&spec_35b())?;
        let data = Arena::hbm(0x1001_6000_0000_0000, plan.storage.bytes())?.backing();
        let graph = Graph::new(&plan, &gb, data)?;
        let mut calls = plan.levels[0]
            .iter()
            .enumerate()
            .filter_map(|(i, name)| contract(graph.nodes[name.as_str()].guid).map(|p| (i, p.file)));
        let (first, file) = calls.next().unwrap();
        let (other, _) = calls.find(|&(_, f)| f != file).unwrap();
        plan.levels[0].swap(first, other);
        let changed = Graph::new(&plan, &gb, data)?;
        assert!(visits(&changed).is_err());
        Ok(())
    }

    #[test]
    fn both_token_parities_overlap_only_disjoint_siblings() -> Result<()> {
        let (plan, gb) = DecodePlan::token(&spec_35b())?;
        let data = Arena::hbm(0x1001_6000_0000_0000, plan.storage.bytes())?.backing();
        let graph = Graph::new(&plan, &gb, data)?;
        let route = Arena::hbm(0x1001_6018_0000_0000, 2 * ROUTE_SPACE)?.backing();
        let calls = visits(&graph)?;
        assert_eq!(calls.len(), 690);
        for odd in [false, true] {
            let mut full = graph.lower(0, GROUPS + 1, odd, route, true)?;
            let planes = observer_planes(route, &full)?;
            let original = dependencies(&full);
            let pairs = order(&mut full);
            assert_eq!(pairs.len(), 122);
            assert!(pairs.windows(2).all(|w| w[0] + 1 < w[1]));
            assert_eq!(dependencies(&full), original);
            assert_eq!(observer_planes(route, &full)?, planes);
            assert_eq!(
                full.iter()
                    .filter_map(|w| match w {
                        Work::Tpc(p, ..) => Some(p.file),
                        _ => None,
                    })
                    .collect::<Vec<_>>(),
                calls.iter().map(|&(f, _)| f).collect::<Vec<_>>()
            );
            let control = graph.lower(0, GROUPS + 1, odd, route, true)?;
            let (Work::Parallel(producer, _), Work::Tpc(consumer, args, _)) =
                (&control[2], &control[3])
            else {
                panic!("expected HC down followed by consumer");
            };
            assert!(!independent(producer, consumer, args));
            let mut changes = 0;
            for (i, (a, b)) in control.iter().zip(&full).enumerate() {
                // the shared expert's products move behind the router and the gate
                if let (Work::Dense(g), Work::Fp32(router)) = (a, b) {
                    assert_eq!(router.dimensions(), [1, 2048, 256]);
                    assert!(original[i] == original[i + 1] && original[i] == original[i + 2]);
                    assert!(matches!(control[i + 1], Work::Fp32(r) if &r == router));
                    let (Work::Dense(gate), Work::Dense(moved)) = (&control[i + 2], &full[i + 1]) else {
                        panic!("no gate behind the router");
                    };
                    assert_eq!((gate, gate.dimensions()), (moved, [1, 2048, 1]));
                    assert!(matches!(full[i + 2], Work::Dense(after) if &after == g));
                    assert!(apart(g.matrix_spans(), router.matrix_spans()) && can_cross(g, gate));
                    assert!(matches!(&full[i + 3], Work::Tpc(p, args, _) if independent(g, p, args) && !independent(gate, p, args)));
                    changes += 1;
                }
            }
            assert_eq!(changes, 40);
            for i in pairs {
                assert_eq!(original[i].last(), Some(&(i - 1)));
                let (g, p, v) = match (&full[i - 1], &full[i]) {
                    (Work::Tpc(p, v, _), Work::Dense(g)) | (Work::Dense(g), Work::Tpc(p, v, _)) => {
                        (g, p, v)
                    }
                    _ => panic!("incompatible pair"),
                };
                assert!(independent(g, p, v));
                assert!(!independent(g, p, &v[..v.len() - 1]));
            }
        }
        Ok(())
    }

    #[test]
    fn paired_projection_preserves_outputs_and_addresses_every_train() -> Result<()> {
        let (plan, gb) = DecodePlan::token(&spec_35b())?;
        let data = Arena::hbm(0x1001_6000_0000_0000, plan.storage.bytes())?.backing();
        let graph = Graph::new(&plan, &gb, data)?;
        let route = Arena::hbm(0x1001_6018_0000_0000, 2 * ROUTE_SPACE)?.backing();
        for odd in [false, true] {
            let original = graph.lower_span(0, GROUPS + 1, odd, route)?;
            let mut full = graph.lower(0, GROUPS + 1, odd, route, true)?;
            let pairs = order(&mut full);
            let joined = companions(&full);
            assert_eq!(full.len(), 1487);
            assert_eq!(joined.len(), 80);
            for (layer, (a, b)) in observer_planes(route, &original)?
                .iter()
                .zip(observer_planes(route, &full)?)
                .enumerate()
            {
                assert_eq!(a.address(), b.address() + 8 * (layer as u64 + 1));
            }
            let mut cursor = 0;
            let mut publications = 0;
            let mut products = Vec::new();
            for w in &full {
                match w {
                    Work::Parallel(a, b) => {
                        assert_eq!(a.matrix_spans()[0], b.matrix_spans()[0]);
                        products.extend([*a, *b]);
                        cursor += 1;
                    }
                    Work::Dense(g) => {
                        products.push(*g);
                        cursor += g.tile_count();
                    }
                    Work::Fp32(g) => cursor += g.tile_count(),
                    Work::Tpc(p, args, scalars) if p.file == super::super::point::PLAN => {
                        let address = route.address() + 4 * u64::from(cursor);
                        assert_eq!(scalars.len(), 1);
                        assert_eq!(
                            args[2].buffer.address() + 4 * u64::from(scalars[0]),
                            address
                        );
                        publications += 1;
                    }
                    Work::Compact { routes, .. } => {
                        assert_eq!(routes.address(), route.address() + 4 * u64::from(cursor));
                        cursor += 8;
                    }
                    _ => {}
                }
            }
            assert_eq!(publications, 40);
            assert_eq!(cursor, 757 + 640);
            let mut orig = original
                .iter()
                .filter_map(|w| match w {
                    Work::Dense(g) => Some(*g),
                    _ => None,
                })
                .collect::<Vec<_>>();
            orig.sort_by_key(|g| g.matrix_spans()[2]);
            products.sort_by_key(|g| g.matrix_spans()[2]);
            assert_eq!(orig, products);
            let mut body = graph.lower(0, GROUPS, odd, route, true)?;
            assert_eq!(pairs, order(&mut body));
            assert_eq!(joined, companions(&body));
            assert_eq!(pairs.len(), 122);
            // The gate stands alone: its neighbour has f32 results, which no pair takes.
            let gate = original.iter().find_map(|w| match w {
                Work::Dense(g) if g.dimensions() == [1, 2048, 1] => Some(*g),
                _ => None,
            });
            let gate = gate.ok_or("missing gate")?;
            let Work::Dense(projection) = original[2] else {
                panic!("missing projection")
            };
            assert!(!join(&mut [Work::Dense(projection)], gate)?);
            // Same shape, different input row. Do not pair across a layer.
            let Work::Dense(other) = original[18] else {
                panic!("missing second HC down")
            };
            let Work::Dense(narrow) = original[7] else {
                panic!("missing injection")
            };
            assert!(join(&mut [], narrow).is_err());
            let mut bad = graph.lower_span(0, GROUPS + 1, odd, route)?;
            bad[2] = Work::Dense(other);
            assert!(join(&mut bad[2..7], narrow).is_err());
            bad[2] = Work::Dense(projection);
            bad[4] = Work::Dense(narrow);
            assert!(join(&mut bad[2..7], narrow).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "host only, requires the 26 pinned Qwen4 objects in GAUDIUM_KERNELS"]
    fn shared_windows_keep_the_pinned_contracts() -> Result<()> {
        let (plan, gb) = DecodePlan::token(&spec_35b())?;
        let data = Arena::hbm(0x1001_6000_0000_0000, plan.storage.bytes())?.backing();
        let graph = Graph::new(&plan, &gb, data)?;
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        let objects = Objects::load(&plan, dir.as_ref())?;
        let kernels = objects.authenticate()?;
        let layout = pack(&graph, &kernels)?;
        assert!(!layout.is_empty());
        let mut checked = std::collections::BTreeSet::new();
        for group in layout {
            assert!(group.members.len() >= 2);
            for file in group.members {
                let k = &kernels[file];
                assert!(checked.insert(file));
                let entry = group.window.entry(k)?;
                assert_eq!(k.small_vlm(), entry.small_vlm());
            }
        }
        Ok(())
    }
}
