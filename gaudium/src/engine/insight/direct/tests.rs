use super::*;
use crate::{
    core::kv_cache::KvDtype::{self, KvBf16, KvFp8, KvK8v4},
    engine::qwen3::tap_model,
    model_spec::ModelSpec,
    nic::probes::{HeldOut, Probe},
    vision::test_util::QWEN38_27B_CONFIG,
};
use g2cf_exec::arena::Arena;

fn example(dtype: KvDtype) -> TapModel {
    tap_model(
        &ModelSpec::from_config_json(QWEN38_27B_CONFIG).unwrap(),
        dtype,
    )
}

fn probes() -> ProbeSet {
    ProbeSet {
        model: String::new(),
        layer: 59,
        hidden: 5120,
        x_base: 128,
        probes: vec![Probe {
            name: "fixture".into(),
            title: String::new(),
            what: String::new(),
            applies_to: "token".into(),
            unit: 0.5,
            bias: -1.,
            weights: vec![1; 5120],
            held_out: HeldOut {
                rows: 0,
                accuracy: 0.,
                baseline: 0.,
                auc: 0.,
            },
        }],
    }
}

const HBM: u64 = 0x1001_6000_0000_0000;
fn span(addr: u64, bytes: u64) -> Span {
    Arena::hbm(addr, bytes).unwrap().backing()
}

#[test]
fn unrequested_and_unsupported_taps_consume_nothing() {
    let m = example(KvK8v4);
    assert!(DirectPlan::new(m.clone(), 4096, 1, None).unwrap().is_none());
    assert!(super::super::radar_shape(&m, 4096, 1, fw::CAPS).is_err());
    assert!(DirectPlan::from_selection(m.clone(), 4096, 1, None, None, None, false).is_err());
    let only = DirectPlan::from_selection(m.clone(), 4096, 1, None, None, None, true).unwrap();
    assert!(only.observe);
    assert_eq!(only.hbm_bytes(), 0);
    assert!(only.check_keys(&[]).is_ok());
    assert!(only.names().hidden.is_none() && only.names().query.is_none());
    let set = super::super::probes_shape(&m, Arc::new(probes())).unwrap();
    let plan = DirectPlan::from_selection(m, 4096, 1, None, Some(set), None, false).unwrap();
    assert_eq!(plan.names().hidden.as_deref(), Some("L59_out"));
    assert!(plan.names().query.is_none() && plan.names().kcache.is_none());
    assert!(plan.check_keys(&[]).is_ok());
    assert!(plan.check_keys(&[span(HBM, CACHE_LINE)]).is_err());
}

#[test]
fn both_qk_precisions_match_the_live_planes_and_own_separate_lane_caches() {
    for (dtype, elem) in [(KvBf16, 2), (KvFp8, 1)] {
        let m = example(dtype);
        let radar = super::super::radar_shape(&m, 131072, 2, 0).unwrap();
        assert_eq!(
            (radar.unit, radar.chunk_tokens, radar.per_lane),
            (51, 256, 512)
        );
        assert_eq!(super::super::core_shape(&m, 256).elem, elem as usize);
        let plan =
            DirectPlan::from_selection(m, 131072, 2, Some(radar), Some(Arc::new(probes())), None, false)
                .unwrap();
        assert_eq!(plan.names().query.as_deref(), Some("L51_qb"));
        assert_eq!(plan.names().kcache.as_deref(), Some("L51_kcache"));
        assert_eq!(plan.layout.query_row, 4 * 6 * 256 * elem);
        assert_eq!(plan.layout.hidden_row, 5120 * 2);
        let bytes = 131072 * 4 * 256 * elem;
        let (a, b) = (span(HBM, bytes), span(HBM + bytes, bytes));
        plan.check_keys(&[a, b]).unwrap();
        assert!(plan.check_keys(&[a, a]).is_err());
        assert!(plan.check_keys(&[a]).is_err());
        assert!(plan
            .check_keys(&[a, span(HBM + bytes, bytes - CACHE_LINE)])
            .is_err());
        assert!(plan
            .check_keys(&[a, span(HBM + bytes - CACHE_LINE, bytes)])
            .is_err());
        assert!(plan.layout.weights < plan.layout.staging);
        assert!(
            plan.layout.staging + fw::MAX_STEP_ROWS * plan.layout.query_row <= plan.layout.bytes
        );
        let start = HBM + fw::WIN_SPAN - CACHE_LINE;
        let interval = span(start, plan.hbm_bytes());
        let placed = plan.layout.window(interval).unwrap();
        assert!(interval.contains(placed));
        assert_eq!(placed.address(), start + plan.layout.bytes);
        assert!(plan
            .layout
            .window(span(start, plan.hbm_bytes() - CACHE_LINE))
            .is_err());
    }
}

#[test]
fn only_newly_committed_rows_of_the_current_plane_can_be_read() {
    validate_rows(8, &[0, 1, 3], 1024, 1027, 1027).unwrap();
    for (trows, rows, valid) in [
        (0, &[0][..], 1025),
        (fw::MAX_STEP_ROWS + 1, &[0], 1025),
        (8, &[], 1025),
        (8, &[1, 1], 1026),
        (8, &[2, 1], 1026),
        (8, &[0, 8], 1026),
        (8, &[0], 1023),
        (8, &[0], 1024),
        (8, &[0, 1], 1025),
        (8, &[0], 1028),
    ] {
        assert!(
            validate_rows(trows, rows, 1024, valid, 1027).is_err(),
            "{rows:?} {valid}"
        );
    }
    let rows: Vec<_> = (0..=fw::MAX_ROWS as u32).collect();
    assert!(validate_rows(fw::MAX_STEP_ROWS, &rows, 0, 64, 64).is_err());
}

#[test]
fn reject_missing_cycles_partial_results_and_nonfinite_products() {
    assert!(core_us(0).is_err());
    assert!(core_us(1).unwrap() > 0.);
    let mut set = probes();
    assert_eq!(
        products(&set, vec![vec![4], vec![-2]], 2).unwrap(),
        vec![vec![1.], vec![-2.]]
    );
    assert!(products(&set, vec![vec![4]], 2).is_err());
    assert!(products(&set, vec![vec![4, 5]], 1).is_err());
    set.probes[0].unit = f64::MAX;
    assert!(products(&set, vec![vec![4]], 1).is_err());
}

#[test]
fn only_acknowledged_whole_key_chunks_survive_resume() {
    for done in 0..=8 {
        for prefix in [0, 1, 63, 64, 65, 127, 128, 511, 512] {
            let keep = retained_chunks(done, prefix, 64, 8).unwrap();
            assert_eq!(keep, done.min(prefix / 64));
            assert_eq!(
                completed_range(keep, prefix, 64, 8).unwrap(),
                keep..prefix / 64
            );
        }
    }
    assert!(completed_range(1, 63, 64, 8).is_err());
    assert!(completed_range(0, 256, 0, 8).is_err());
    assert!(completed_range(0, 576, 64, 8).is_err());
    assert!(retained_chunks(9, 64, 64, 8).is_err());
}

#[test]
fn query_and_hidden_copies_fit_without_reusing_pending_bytes() {
    for dtype in [KvBf16, KvFp8] {
        let model = example(dtype);
        let query = model.nkv * model.gq * model.dh * kv_cache::elem_bytes(model.kv_dtype);
        let hidden = model.hidden_stride;
        let budget = query.max(hidden) * fw::MAX_STEP_ROWS;
        for n in 1..=fw::MAX_STEP_ROWS {
            let (q, h) = (n * query, n * hidden);
            let at = hidden_offset(budget, q, h);
            if n <= 16 {
                assert!(at.is_some());
            }
            if let Some(offset) = at {
                assert_eq!(offset % CACHE_LINE, 0);
                assert!(q <= offset && offset + h <= budget);
            } else {
                assert!(q.next_multiple_of(CACHE_LINE) + h > budget);
            }
        }
        assert_eq!(hidden_offset(budget, 0, budget), Some(0));
        assert_eq!(hidden_offset(budget, budget, 0), Some(budget));
        assert_eq!(hidden_offset(budget, budget, 1), None);
    }
    assert_eq!(
        hidden_offset(3 * CACHE_LINE, CACHE_LINE + 1, CACHE_LINE),
        Some(2 * CACHE_LINE)
    );
    assert_eq!(hidden_offset(u64::MAX, u64::MAX, 1), None);
    assert_eq!(hidden_offset(u64::MAX, CACHE_LINE, u64::MAX), None);
}
