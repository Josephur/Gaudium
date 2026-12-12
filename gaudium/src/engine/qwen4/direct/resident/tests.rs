use super::*;
use crate::engine::qwen4::tests::spec_35b;
use g2cf_exec::arena::Arena;

#[test]
fn both_parities_cover_every_decode_operation_and_route() -> Result<()> {
    let (plan, g) = DecodePlan::resident(&spec_35b())?;
    let data = Arena::hbm(0x1001_6000_0000_0000, plan.storage.bytes())?.backing();
    let graph = Graph::new(&plan, &g, data)?;
    let storage = Arena::hbm(0x1001_6018_0000_0000, ROUTE_SPACE + 128)?.backing();
    assert!(graph
        .lower(0, false, storage.subspan(4, ROUTE_SPACE)?)
        .is_err());
    let route = storage.subspan(0, ROUTE_SPACE)?;
    for odd in [false, true] {
        let mut ops = [0usize; 5];
        for layer in 0..=LAYERS {
            let work = graph.lower(layer, odd, route)?;
            let after = dependencies(&work);
            assert_eq!(after.len(), work.len());
            if layer == LAYERS {
                assert_eq!(work.len(), 67);
                assert!(work[5..66].iter().all(|w| matches!(w, Work::Dense(_))));
                assert!(after[5..66].iter().all(|deps| deps == &[4]));
                assert_eq!(after[66], (5..66).collect::<Vec<_>>());
                assert!(matches!(&work[66], Work::Tpc(p, _) if p.file == "ga_argmax_gaudi2.o"));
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
                    Work::Tpc(_, _) => ops[2] += 1,
                    Work::Compact { routes, .. } => {
                        ops[3] += 1;
                        assert_eq!(routes.bytes(), 32);
                        let base = routes.address() - 4 * u64::from(wds);
                        assert!(base >= route.address());
                        assert_eq!(*start.get_or_insert(base), base);
                        wds += 8;
                    }
                }
            }
            assert_eq!(start.is_some(), layer != LAYERS);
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
