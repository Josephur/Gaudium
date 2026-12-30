//! Tests of the resident programs of a one-token step.

use super::*;
use crate::engine::qwen4::tests::spec_35b;
use g2cf_exec::arena::Arena;

#[test]
fn route_initialization_clears_reused_storage_and_checks_the_whole_span() -> Result<()> {
    let mut slab = vec![0xa5; ROUTE_SPACE as usize + 2];
    initialize_routes(ROUTE_SPACE, |empty| {
        let data = &mut slab[1..=ROUTE_SPACE as usize];
        data.copy_from_slice(empty);
        Ok(data.to_vec())
    })?;
    assert_eq!([slab[0], slab[slab.len() - 1]], [0xa5; 2]);
    assert!(slab[1..slab.len() - 1].iter().all(|&b| b == 0));

    for dirty in [0, ROUTE_SPACE as usize / 2, ROUTE_SPACE as usize - 1] {
        assert!(initialize_routes(ROUTE_SPACE, |empty| {
            let mut data = empty.to_vec();
            data[dirty] = 1;
            Ok(data)
        })
        .is_err());
    }
    assert!(initialize_routes(ROUTE_SPACE, |empty| Ok(empty[1..].to_vec())).is_err());
    assert!(initialize_routes(ROUTE_SPACE, |_| Err("failed transfer".into())).is_err());
    // A joined span is cleared in full.
    initialize_routes(2 * ROUTE_SPACE, |empty| {
        assert_eq!(empty.len() as u64, 2 * ROUTE_SPACE);
        Ok(empty.to_vec())
    })?;
    Ok(())
}

#[test]
fn complete_windows_reserve_one_credit() {
    assert!(valid_windows(&[1], 1));
    assert!(valid_windows(&[127, 127, 1], 255));
    assert!(!valid_windows(&[], 0));
    assert!(!valid_windows(&[127, 0, 1], 128));
    assert!(!valid_windows(&[128], 128));
    assert!(!valid_windows(&[127, 1], 129));
}

#[test]
fn both_parities_cover_every_decode_operation_and_route() -> Result<()> {
    let (plan, g) = DecodePlan::resident(&spec_35b())?;
    let data = Arena::hbm(0x1001_6000_0000_0000, plan.storage.bytes())?.backing();
    let graph = Graph::new(&plan, &g, data)?;
    let Work::Tpc(norm, tensors, scalars) = graph.resume_norm()? else {
        panic!("missing prefill normalization");
    };
    assert_eq!(scalars, [2048]);
    assert_eq!(norm.scalars, scalars);
    assert!((norm.spec.validate)(&tensors, &[], &norm.space).is_err());
    assert!(Work::tpc(norm, tensors, Some(0)).is_err());
    let storage = Arena::hbm(0x1001_6018_0000_0000, ROUTE_SPACE + 128)?.backing();
    assert!(graph
        .lower_span(0, 1, false, storage.subspan(4, ROUTE_SPACE)?)
        .is_err());
    let route = storage.subspan(0, ROUTE_SPACE)?;
    for odd in [false, true] {
        let mut ops = [0usize; 5];
        for group in 0..=GROUPS {
            let work = graph.lower_span(group, group + 1, odd, route)?;
            let after = dependencies(&work);
            assert_eq!(after.len(), work.len());
            if group == GROUPS {
                assert_eq!(work.len(), 67);
                assert!(work[5..66].iter().all(|w| matches!(w, Work::Dense(_))));
                assert!(after[5..66].iter().all(|deps| deps == &[4]));
                assert_eq!(after[66], (5..66).collect::<Vec<_>>());
                assert!(matches!(&work[66], Work::Tpc(p, ..) if p.file == "ga_argmax_gaudi2.o"));
            } else {
                for (i, op) in work.iter().enumerate() {
                    if matches!(op, Work::Compact { .. }) {
                        assert!(matches!(work[i - 1], Work::Tpc(..)));
                        assert_eq!(after[i], [i - 1]);
                        assert_eq!(after[i + 1], [i]);
                    }
                }
            }
            let mut wds = 0;
            let mut start = None;
            for w in work {
                match w {
                    Work::Parallel(..) => panic!("unexpected parallel projection in control"),
                    Work::Dense(g) => {
                        match dense(g)? {
                            Operation::Gemm(_) => ops[0] += 1,
                            Operation::Reduction(r) => {
                                assert_eq!(r.dimensions(), [1, 4096, 2048]);
                                assert_eq!(r.matrix_spans(), g.matrix_spans());
                                assert!(!r.stores_fp32());
                                ops[4] += 1;
                            }
                            _ => panic!("unexpected BF16 operation"),
                        }
                        wds += g.tile_count();
                    }
                    Work::Fp32(g) => {
                        ops[1] += 1;
                        wds += g.tile_count();
                    }
                    Work::Tpc(p, tensors, scalars) => {
                        if p.file == point::PLAN {
                            let dest = route.subspan(4 * u64::from(wds), 64)?;
                            let (writer, off) = point::SLICE.descriptor(route, dest)?;
                            assert_eq!(tensors[2], writer);
                            assert_eq!(scalars, [off]);
                        }
                        ops[2] += 1;
                    }
                    Work::Compact { routes, .. } => {
                        ops[3] += 1;
                        assert_eq!(routes.bytes(), 32);
                        let base = routes.address() - 4 * u64::from(wds);
                        assert_eq!(base, route.address());
                        assert_eq!(*start.get_or_insert(base), base);
                        wds += 8;
                    }
                }
            }
            assert_eq!(
                (after.len(), wds),
                [(710, 708), (700, 705), (67, 64)][group]
            );
            assert_eq!(start.is_some(), group != GROUPS);
            if let Some(start) = start {
                assert!(start + 4 * u64::from(wds) <= route.address() + ROUTE_SPACE);
            }
        }
        assert_eq!(ops, [667, 90, 600, 80, 40]);
    }
    Ok(())
}

#[test]
fn all_23_pinned_programs_are_present() -> Result<()> {
    let (plan, _) = DecodePlan::resident(&spec_35b())?;
    let mut names = std::collections::BTreeSet::new();
    for name in plan.other_ops.keys().filter(|n| n.as_str() != "concat") {
        let p = contract(name).ok_or_else(|| format!("missing {name}"))?;
        assert!(names.insert(p.file));
    }
    assert_eq!(names.len(), 23);
    Ok(())
}

#[test]
fn token_program_joins_both_bodies_and_the_head_in_order() -> Result<()> {
    let (plan, g) = DecodePlan::token(&spec_35b())?;
    let data = Arena::hbm(0x1001_6000_0000_0000, plan.storage.bytes())?.backing();
    let graph = Graph::new(&plan, &g, data)?;
    let route = Arena::hbm(0x1001_6018_0000_0000, 2 * ROUTE_SPACE)?.backing();
    let one = route.subspan(0, ROUTE_SPACE)?;
    assert_eq!(route_bytes(0, GROUPS), 2 * ROUTE_SPACE);
    assert_eq!(route_bytes(0, GROUPS + 1), 2 * ROUTE_SPACE);
    assert_eq!(route_bytes(GROUPS, GROUPS + 1), ROUTE_SPACE);
    for (group, end, storage) in [
        (0, 0, one),
        (1, 1, one),
        (1, GROUPS + 1, one),
        (0, GROUPS + 2, route),
        (0, GROUPS, one),
        (0, 1, route),
    ] {
        assert!(graph.lower_span(group, end, false, storage).is_err());
    }
    let kind = |w: &Work| match w {
        Work::Parallel(..) => panic!("unexpected parallel projection in control"),
        Work::Dense(_) => 0,
        Work::Fp32(_) => 1,
        Work::Tpc(..) => 2,
        Work::Compact { .. } => 3,
    };
    for odd in [false, true] {
        let mut parts = Vec::new();
        for group in 0..=GROUPS {
            parts.extend(graph.lower_span(group, group + 1, odd, one)?.iter().map(kind));
        }
        let whole = graph.lower_span(0, GROUPS + 1, odd, route)?;
        let planes = observer_planes(route, &whole)?;
        assert_eq!(planes.len(), 40);
        assert!(planes.iter().all(|p| p.bytes() == 64 && route.contains(*p)));
        assert!(planes.windows(2).all(|p| !p[0].overlaps(p[1])));
        assert!(observer_planes(route, &whole[..10]).is_err());
        assert_eq!(whole.len(), 1477);
        assert_eq!(whole.iter().map(kind).collect::<Vec<_>>(), parts);
        let body = graph.lower_span(0, GROUPS, odd, route)?;
        assert_eq!(body.len(), 1410);
        // The route cursor continues through the second body.
        let mut wds = 0;
        for w in &whole {
            match w {
                Work::Parallel(..) => panic!("unexpected parallel projection in control"),
                Work::Dense(g) => wds += g.tile_count(),
                Work::Fp32(g) => wds += g.tile_count(),
                Work::Tpc(..) => {}
                Work::Compact { routes, .. } => {
                    assert_eq!(routes.address(), route.address() + 4 * u64::from(wds));
                    wds += 8;
                }
            }
        }
        assert_eq!(wds, 708 + 705 + 64);
        assert!(4 * u64::from(wds) <= route.bytes());
        assert_eq!(dependencies(&whole).len(), whole.len());
    }
    Ok(())
}
