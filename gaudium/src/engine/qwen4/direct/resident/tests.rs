use super::*;
use crate::engine::qwen4::tests::spec_35b;
use g2cf_exec::arena::Arena;

#[test]
fn route_initialization_clears_reused_storage_and_checks_the_whole_span() -> Result<()> {
    let mut slab = vec![0xa5; ROUTE_SPACE as usize + 2];
    initialize_routes(|empty| {
        let data = &mut slab[1..=ROUTE_SPACE as usize];
        data.copy_from_slice(empty);
        Ok(data.to_vec())
    })?;
    assert_eq!([slab[0], slab[slab.len() - 1]], [0xa5; 2]);
    assert!(slab[1..slab.len() - 1].iter().all(|&b| b == 0));

    for dirty in [0, ROUTE_SPACE as usize / 2, ROUTE_SPACE as usize - 1] {
        assert!(initialize_routes(|empty| {
            let mut data = empty.to_vec();
            data[dirty] = 1;
            Ok(data)
        })
        .is_err());
    }
    assert!(initialize_routes(|empty| Ok(empty[1..].to_vec())).is_err());
    assert!(initialize_routes(|_| Err("failed transfer".into())).is_err());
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
        .lower(0, false, storage.subspan(4, ROUTE_SPACE)?)
        .is_err());
    let route = storage.subspan(0, ROUTE_SPACE)?;
    for odd in [false, true] {
        let mut ops = [0usize; 5];
        for group in 0..=GROUPS {
            let work = graph.lower(group, odd, route)?;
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
                    Work::Attention(g) => {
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
                [(755, 708), (745, 705), (67, 64)][group]
            );
            assert_eq!(start.is_some(), group != GROUPS);
            if let Some(start) = start {
                assert!(start + 4 * u64::from(wds) <= route.address() + ROUTE_SPACE);
            }
        }
        assert_eq!(ops, [707, 50, 690, 80, 40]);
    }
    Ok(())
}

#[test]
fn all_26_pinned_programs_are_present() -> Result<()> {
    let (plan, _) = DecodePlan::resident(&spec_35b())?;
    let mut names = std::collections::BTreeSet::new();
    for name in plan.other_ops.keys().filter(|n| n.as_str() != "concat") {
        let p = contract(name).ok_or_else(|| format!("missing {name}"))?;
        assert!(names.insert(p.file));
    }
    assert_eq!(names.len(), 26);
    Ok(())
}
