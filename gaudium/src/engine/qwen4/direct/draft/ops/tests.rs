use super::*;
use crate::engine::qwen4::direct::draft::{DraftPlan, Geometry, Layout};
use crate::engine::qwen4::tests::{drafter_cfg, spec_35b};
use g2cf_exec::arena::{Arena, CACHE_LINE};
use std::collections::BTreeMap;
fn inputs(rows: u64) -> DraftPlan {
    let mut dc = drafter_cfg();
    dc.nvd = 98304;
    dc.plan_context(4096, 8, true);
    DraftPlan::build(&spec_35b(), &dc, Geometry { rows, lmax: 4096 }).unwrap()
}

#[test]
fn all_supported_shapes_and_views_match_the_actual_program() {
    for rows in [2u64, 4, 8] {
        let p = inputs(rows);
        let bs = Arena::hbm(0x1001_6000_0000_0000, 90 << 30)
            .unwrap()
            .backing();
        let mut x = BTreeMap::new();
        let mut at = 80 << 30;
        for (name, &size) in p.inputs.iter().chain(&p.shared) {
            x.insert(name.clone(), bs.subspan(at, size).unwrap());
            at += size.next_multiple_of(CACHE_LINE);
        }
        let s = section(&p).unwrap();
        assert_eq!(s.iter().flatten().count(), 50);
        assert_eq!(
            s.iter().flatten().map(|l| l.dropped.len()).sum::<usize>(),
            12
        );
        for mode in [Layout::Whole, Layout::Reused] {
            let b = p
                .bind(
                    bs.subspan(0, p.storage.bytes()).unwrap(),
                    bs.subspan(70 << 30, p.scratch_bytes(mode)).unwrap(),
                    mode,
                    &x,
                )
                .unwrap();
            for (k, l) in p.kernels.iter().zip(&s) {
                let Some(l) = l else {
                    assert!(k.guid.starts_with("gaudium_"));
                    continue;
                };
                let t = l.tensors(&b).unwrap();
                assert!(contract(k, p.geometry).unwrap().is_some());
                let check = l.program.spec.validate;
                (check)(&t, l.program.scalars, &l.program.space).unwrap();
                assert!(check(&t[1..], l.program.scalars, &l.program.space).is_err());
                let mut params = l.program.scalars.to_vec();
                params.push(42);
                assert!(check(&t, &params, &l.program.space).is_err());
                let mut bad = k.clone();
                bad.inputs[0].dims[0] += 1;
                assert!(launch(&bad, p.geometry).is_err(), "{:?}", k.node);
            }
        }
    }
}
#[test]
fn nobody_reads_the_omitted_inverse_norms() {
    let mut p = inputs(4);
    let omit = section(&p)
        .unwrap()
        .into_iter()
        .flatten()
        .find_map(|l| l.dropped.first().cloned())
        .unwrap();
    p.products[0].a = omit;
    assert!(section(&p).is_err());
}

#[test]
fn b2_plain_kernels_bind_and_refuse_mismatched_shapes() {
    use crate::engine::qwen4::direct::draft::batch::{BatchGeometry, BatchedDraftPlan};
    for (nvd, ring, want_plain) in [(98_304, true, 56usize), (0, false, 55usize)] {
        let mut dc = drafter_cfg();
        dc.nvd = nvd;
        dc.plan_context(4096, 64, ring);
        let p = BatchedDraftPlan::build(&spec_35b(), &dc, BatchGeometry::b2_k3()).unwrap();
        let s = section_batched(&p).unwrap();
        assert_eq!(s.iter().flatten().count(), want_plain);
        assert_eq!(
            s.iter().flatten().map(|l| l.dropped.len()).sum::<usize>(),
            12
        );

        let bs = Arena::hbm(0x1001_6000_0000_0000, 90 << 30)
            .unwrap()
            .backing();
        let mut at = 80 << 30;
        let mut ext = BTreeMap::new();
        for (name, &size) in p.inputs.iter().chain(&p.shared) {
            ext.insert(name.clone(), bs.subspan(at, size).unwrap());
            at += size.next_multiple_of(CACHE_LINE);
        }
        let weights = bs.subspan(0, p.weights.bytes()).unwrap();
        let lane0 = bs.subspan(2 << 30, p.lane.bytes()).unwrap();
        let lane1 = bs.subspan(3 << 30, p.lane.bytes()).unwrap();
        for mode in [Layout::Whole, Layout::Reused] {
            let b = p
                .bind(
                    weights,
                    &[lane0, lane1],
                    bs.subspan(70 << 30, p.scratch_bytes(mode)).unwrap(),
                    mode,
                    &ext,
                )
                .unwrap();
            for (k, l) in p.kernels.iter().zip(&s) {
                let Some(l) = l else {
                    assert!(k.guid.starts_with("gaudium_"));
                    continue;
                };
                let t = l.tensors_batched(&b).unwrap();
                let check = l.program.spec.validate;
                (check)(&t, l.program.scalars, &l.program.space).unwrap();
                assert!(check(&t[1..], l.program.scalars, &l.program.space).is_err());
                let mut bad = k.clone();
                bad.inputs[0].dims[0] += 1;
                assert!(launch_batched(&bad, p.geometry).is_err(), "{}", k.node);
            }
        }
    }
    // Single-lane `launch` must continue refusing B=2 16-row block shapes.
    let mut dc = drafter_cfg();
    dc.nvd = 98_304;
    dc.plan_context(4096, 64, true);
    let p = BatchedDraftPlan::build(&spec_35b(), &dc, BatchGeometry::b2_k3()).unwrap();
    let norm16 = p
        .kernels
        .iter()
        .find(|k| k.guid == "rms_norm_fwd_bf16" && k.inputs[0].dims == [2048, 16])
        .unwrap();
    assert!(launch(norm16, Geometry { rows: 4, lmax: 4096 }).is_err());
    let mut bad_p = p;
    let omit = section_batched(&bad_p)
        .unwrap()
        .into_iter()
        .flatten()
        .find_map(|l| l.dropped.first().cloned())
        .unwrap();
    bad_p.products[0].a = omit;
    assert!(section_batched(&bad_p).is_err());
}
