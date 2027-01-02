//! Tests of the taps' owner: what it opens, and how it cleans up.

use super::*;
use crate::{
    core::kv_cache::KvDtype::{self, KvBf16, KvFp8, KvK8v4},
    engine::qwen3::tap_model,
    model_spec::ModelSpec,
    nic::probes::{HeldOut, Probe},
    vision::test_util::QWEN38_27B_CONFIG,
};
use g2cf_exec::arena::Arena;

#[test]
fn cleanup_errors_from_observer_radar_and_probe_mailboxes() {
    let names = ["observer close failed", "radar close failed", "probe close failed"];
    for failures in 0..1 << names.len() {
        let error = |i: usize| {
            if failures & (1 << i) == 0 { Ok(()) } else { Err(names[i].to_string()) }
        };
        let errors: Vec<_> = names.iter().enumerate().filter(|(i, _)| error(*i).is_err()).map(|(_, &name)| name).collect();
        assert_eq!(
            mailboxes_closed(error(0), error(1), error(2)),
            if errors.is_empty() { Ok(()) } else { Err(errors.join("; then ")) }
        );
    }
}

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
        fingerprint: None,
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
    assert!(DirectPlan::from_selection(m.clone(), 4096, Lanes::ONE, None, 0, None, None, false).is_err());
    let only = DirectPlan::from_selection(m.clone(), 4096, Lanes::ONE, None, 0, None, None, true).unwrap();
    assert!(only.observe);
    assert_eq!(only.workspace_hbm_bytes(), 0);
    assert_eq!(only.hbm_bytes(), only.cells_hbm_bytes());
    assert!(only.cells_hbm_bytes() > 0);
    assert!(only.check_keys(&[]).is_ok());
    assert!(only.names().hidden.is_none() && only.names().query.is_none());
    let set = super::super::probes_shape(&m, Arc::new(probes())).unwrap();
    let plan = DirectPlan::from_selection(m, 4096, Lanes::ONE, None, 0, Some(set), None, false).unwrap();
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
            DirectPlan::from_selection(m, 131072, Lanes { count: 2, ..Lanes::ONE }, Some(radar), 0, Some(Arc::new(probes())), None, false)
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
        // (the caches their prompts are read in)
        let staging = span(HBM + 2 * bytes, bytes);
        plan.check_keys(&[a, b, staging]).unwrap();
        assert!(plan.check_keys(&[a, b, b]).is_err() && plan.check_keys(&[a, b, staging, span(HBM + 3 * bytes, bytes)]).is_err());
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

/// A handle as the SDK's: the session it came from, and its bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Handle {
    owner: u64,
    whole: Span,
}

/// [`check_owner`] of key planes against session `live`, which takes its own handles alone, and the handles it was asked for.
fn asked_of(live: u64, planes: &[(Handle, Span)], segments: &[Span]) -> (Result<(), String>, Vec<(Handle, u64, u64)>) {
    let mut asked = Vec::new();
    let ours = |span| segments.iter().any(|s| s.contains(span));
    let checked = check_owner("key", planes.iter().copied(), |h| h.whole, ours, |h, offset, bytes| {
        asked.push((h, offset, bytes));
        if h.owner == live { Ok(()) } else { Err("foreign resident buffer handle".into()) }
    });
    (checked, asked)
}

/// A session that is gone leaves handles whose bytes a new session was given again. No address tells them
/// apart, so each lane's cache and the staging, and in each the rows and the scales, need an owner of their own.
#[test]
fn a_stale_handle_of_reused_bytes_is_refused_in_every_lane_and_plane() {
    let (stale, live) = (1, 2);
    let m = example(KvFp8);
    let rows = 8192 * m.nkv * m.dh;
    let scales = 8192 * m.nkv * 2;
    for lanes in [1u64, 2, 3, 16] {
        let caches = lanes + u64::from(lanes > 1);
        let plan = DirectPlan::planned_lanes(m.clone(), 8192, Lanes { count: lanes, ..Lanes::ONE }, true, false, false).unwrap();
        let segments = [span(HBM, caches * rows), span(HBM + (1 << 32), caches * scales)];
        // (the caches lie in one allocation, their scales in one of their own)
        let row = |i: u64, owner| (Handle { owner, whole: segments[0] }, segments[0].subspan(i * rows, rows).unwrap());
        let scale = |i: u64, owner| (Handle { owner, whole: segments[1] }, segments[1].subspan(i * scales, scales).unwrap());
        for packed in [false, true] {
            let planes: Vec<_> = (0..caches).flat_map(|i| [Some(row(i, live)), packed.then(|| scale(i, live))]).flatten().collect();
            let (checked, asked) = asked_of(live, &planes, &segments);
            checked.unwrap();
            // each plane is asked for by its own handle, at its own first word
            let own: Vec<_> = planes.iter().map(|&(h, s)| (h, s.address() - h.whole.address(), 4)).collect();
            assert_eq!(asked, own);
            for bad in 0..planes.len() {
                let mut planes = planes.clone();
                planes[bad].0.owner = stale;
                // what is compared by number finds nothing
                let keys: Vec<_> = planes.iter().filter(|p| p.0.whole == segments[0]).map(|p| p.1).collect();
                plan.check_keys(&keys).unwrap();
                assert!(planes.iter().all(|(h, s)| h.whole.contains(*s) && segments.iter().any(|g| g.contains(*s))));
                let (checked, asked) = asked_of(live, &planes, &segments);
                let why = checked.unwrap_err();
                assert!(why.contains(&format!("key plane {bad} is not memory of this session")), "{why}");
                assert_eq!((asked.len(), asked[bad].0), (bad + 1, planes[bad].0), "nothing is read behind it");
            }
        }
    }
}

/// A plane outside its handle, or outside the session's memory, is refused before anything of it is read.
#[test]
fn a_key_plane_outside_its_handle_or_the_segments_is_never_read() {
    let (a, b) = (span(HBM, 4096), span(HBM + 4096, 4096));
    let handle = |whole| Handle { owner: 1, whole };
    for (planes, segments) in [([(handle(a), a), (handle(a), b)], vec![a, b]), ([(handle(a), a), (handle(b), b)], vec![a])] {
        let (checked, asked) = asked_of(1, &planes, &segments);
        assert!(checked.unwrap_err().contains("key plane 1 is outside the owner"));
        assert_eq!(asked, [(handle(a), 0, 4)]);
    }
    assert_eq!(asked_of(1, &[], &[]), (Ok(()), vec![]));
    // the word that is read is the plane's own: a shorter one is refused, though its handle goes on behind it
    for bytes in 1..=8 {
        let (checked, asked) = asked_of(1, &[(handle(a), a.subspan(8, bytes).unwrap())], &[a]);
        assert_eq!((checked.is_ok(), asked.len()), (bytes >= 4, usize::from(bytes >= 4)), "{bytes}");
    }
}

/// The rows and the routes of a step: each handle is asked for once, and a stale one is refused in
/// every layer, also where the session took the live handle of the same bytes before it.
#[test]
fn a_stale_handle_among_the_rows_or_routes_of_a_step_is_refused_in_every_layer() {
    let (stale, live) = (1, 2);
    // most layers in one allocation, a steered one in its own, and one more elsewhere
    let wholes = [0, 1, 1 << 12].map(|mib| span(HBM + (mib << 20), 1 << 20));
    let plane = |layer: u64| (Handle { owner: live, whole: wholes[[0, 1, 0, 2, 0][layer as usize]] }, layer * 8192);
    let ask = |planes: &[(Handle, Span)]| {
        let mut asked = Vec::new();
        let read = |h: Handle, offset, bytes| {
            asked.push((h, offset, bytes));
            if h.owner == live { Ok(()) } else { Err("foreign resident buffer handle".to_string()) }
        };
        let checked = check_owner("tapped", planes.iter().copied(), |h| h.whole, |_| true, once(read));
        (checked, asked)
    };
    // (the rows of a step of 1 or of 4 lanes, the routes of 8 experts for them)
    for bytes in [4096, 4 * 2048, 32, 4 * 32] {
        let planes: Vec<_> = (0..5).map(plane).map(|(h, at)| (h, h.whole.subspan(at, bytes).unwrap())).collect();
        let (checked, asked) = ask(&planes);
        checked.unwrap();
        assert_eq!(asked, [0, 1, 3].map(|l| (planes[l].0, l as u64 * 8192, 4)));
        for bad in 0..planes.len() {
            let mut planes = planes.clone();
            planes[bad].0.owner = stale;
            let (checked, asked) = ask(&planes);
            let why = checked.unwrap_err();
            assert!(why.contains(&format!("tapped plane {bad} is not memory of this session")), "{why}");
            assert_eq!(asked.last().unwrap().0, planes[bad].0, "nothing is asked for behind it");
        }
        // a plane outside a handle that was taken already
        let mut planes = planes;
        planes[2].1 = wholes[1].subspan(0, bytes).unwrap();
        assert!(ask(&planes).0.unwrap_err().contains("tapped plane 2 is outside the owner"));
    }
}

/// The SDK's part, on the card: a session that is gone leaves handles with the bytes of the next one's, and that one
/// refuses them before it moves a byte, for each lane, the staging, rows and scales. Its own it takes, a word each.
#[test]
#[ignore = "needs the card"]
fn the_session_on_the_card_refuses_the_key_handles_of_the_one_before() {
    use crate::{engine::direct_owner, live_report::LiveReporter};
    const LANES: u64 = 4;
    const PLANE: u64 = 64 << 10;
    let _grant = direct_owner::acquire(None).unwrap();
    let live = LiveReporter::for_active_device(Path::new("radar-key-owner"));
    live.set_phase("loading", "radar key owner test");
    let open = || DagSession::open_stock_sram(direct_owner::stock_config(64 << 20).unwrap()).unwrap();
    // the rows of every lane and of the staging in one allocation, their scales in another
    let planes = |s: &mut DagSession| -> Vec<View> {
        let two = [(); 2].map(|()| s.alloc_hbm((LANES + 1) * PLANE).unwrap());
        (0..=LANES).flat_map(|i| two.map(|b| (b, b.subspan(i * PLANE, PLANE).unwrap()))).collect()
    };
    let mut first = open();
    let old = planes(&mut first);
    own_keys(&mut first, old.iter().copied()).unwrap();
    first.close().unwrap();

    let mut session = open();
    let new = planes(&mut session);
    let spans = |views: &[View]| views.iter().map(|(b, s)| (b.span(), *s)).collect::<Vec<_>>();
    assert_eq!(spans(&old), spans(&new), "the card gave the second session other bytes, so this shows nothing");
    let before = session.completions();
    own_keys(&mut session, new.iter().copied()).unwrap();
    let [compute, tx, rx] = before;
    assert_eq!(session.completions(), [compute, tx, rx + new.len() as u64]);
    for bad in 0..new.len() {
        let mut views = new.clone();
        views[bad] = old[bad];
        let before = session.completions();
        let why = own_keys(&mut session, views).unwrap_err();
        assert!(why.contains(&format!("key plane {bad} is not memory of this session")), "{why}");
        // (the planes before it were read, and neither it nor one behind it)
        assert_eq!(session.completions(), [before[0], before[1], before[2] + bad as u64]);
        assert!(!session.is_tainted());
    }
    own_keys(&mut session, new.iter().copied()).unwrap();
    session.close().unwrap();
    println!("{} stale handles refused before a transfer", new.len());
}

/// Keys and queries whose rows hold every head side by side have the bytes of those with a block for each
/// head, so only what the layout says of them tells the two apart.
#[test]
fn rows_of_another_order_are_refused_and_never_read_as_the_radars() {
    for (dtype, elem) in [(KvBf16, 2), (KvFp8, 1)] {
        let m = example(dtype);
        let apart = [Blocks { count: 4, row: 256 * elem }, Blocks { count: 24, row: 256 * elem }];
        let beside = [Blocks { count: 1, row: 4 * 256 * elem }; 2];
        let plan = |m: TapModel| DirectPlan::planned(m, 8192, true, true, false).unwrap();
        let (own, joint) = (plan(m.clone()), plan(TapModel { nkv: 1, gq: 1, dh: 4 * 256, ..m.clone() }));
        own.reads(apart).unwrap();
        joint.reads(beside).unwrap();
        for (plan, lie) in [
            (&own, beside),
            (&joint, apart),
            // the queries of the one beside the keys of the other
            (&own, [beside[0], apart[1]]),
            (&own, [apart[0], beside[1]]),
            (&joint, [beside[0], apart[1]]),
            (&joint, [apart[0], beside[1]]),
        ] {
            let e = plan.reads(lie).unwrap_err();
            assert!(e.contains("the context radar would read") && e.contains(m.family), "{e}");
        }
    }
}

#[test]
fn the_lines_of_a_watched_load_of_several_lanes_lie_behind_everything_else() {
    let m = example(KvBf16);
    let plan = |lanes, radar: bool, asks: bool, observe| {
        let radar = radar.then(|| super::super::radar_shape(&m, 32_768, lanes, 0).unwrap());
        let rows = Lanes { count: lanes, rows: lanes };
        DirectPlan::from_selection(m.clone(), 32_768, rows, radar, 0, asks.then(|| Arc::new(probes())), None, observe).unwrap()
    };
    for lanes in [2, 4, 16] {
        for (radar, asks) in [(false, false), (true, false), (false, true), (true, true)] {
            let watched = plan(lanes, radar, asks, true).layout;
            let [at, bytes] = watched.lines.unwrap();
            assert_eq!((bytes, at + bytes), (lanes * u64::from(fw::OBS_STRIDE), watched.bytes));
            if radar || asks {
                let bare = plan(lanes, radar, asks, false).layout;
                assert!(bare.lines.is_none());
                // (every other byte lies where it does without them)
                assert_eq!((bare.weights, bare.staging, bare.ring, bare.bytes), (watched.weights, watched.staging, watched.ring, at));
            } else {
                assert_eq!((at, watched.ring), (0, None), "it needs nothing else");
            }
        }
    }
    // the reader of one lane takes the rows where they are
    let one = DirectPlan::from_selection(m.clone(), 32_768, Lanes::ONE, None, 0, Some(Arc::new(probes())), None, true).unwrap();
    assert!(one.layout.lines.is_none());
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
            let keep = retained_chunks(done, InPlace::of(prefix, false).rows(), 64, 8).unwrap();
            assert_eq!(keep, done.min(prefix / 64));
            // (rows that came from elsewhere lie where another prompt's were summed up)
            assert_eq!(retained_chunks(done, InPlace::of(prefix, true).rows(), 64, 8).unwrap(), 0);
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

#[test]
fn wide_radar_chunks_work_across_direct_families_and_fail_closed_without_cap() {
    // Representative Direct TapModels whose KV chunk covers 4,096 positions:
    // Qwen3, Qwen4, Muse Glimmer, Gemma 4, Inkling 2.
    let q3 = TapModel { kv_chunk: 4096, ..example(KvBf16) };
    let q4 = TapModel { family: "Qwen4-MoE", kv_chunk: 4096, ..example(KvBf16) };
    let mg = TapModel { family: "Muse Glimmer", kv_chunk: 16384, nkv: 4, gq: 8, dh: 128, ..example(KvBf16) };
    let g4 = TapModel { family: "Gemma 4", kv_chunk: 4096, nkv: 4, gq: 4, dh: 256, ..example(KvBf16) };
    let ik2 = TapModel { family: "Inkling 2", kv_chunk: 4096, nkv: 4, gq: 4, dh: 128, ..example(KvBf16) };

    for m in [q3, q4, mg, g4, ik2] {
        for (lanes, ctx, want_chunk) in [
            (2u64, 1_048_576u64, 2048u64),
            (4u64, 1_048_576u64, 4096u64),
            (4u64, 524_288u64, 2048u64),
        ] {
            let step_lanes = Lanes { count: lanes, rows: lanes };
            // Older firmware (caps = 0) MUST refuse chunks > 1,024 with a clear diagnostic.
            let err = DirectPlan::planned_lanes_with_caps(
                m.clone(),
                ctx,
                step_lanes,
                true,
                0,
                false,
                false,
            )
            .unwrap_err();
            assert!(
                err.contains("1024") || err.contains("no chunk size"),
                "{} lanes={lanes} ctx={ctx}: {err}",
                m.family
            );

            // LongRadar firmware (CAP_RADAR_WIDE) accepts 2,048 / 4,096 chunks and carries
            // RC_CHUNK_POS in RadarSetup::config_words.
            let plan = DirectPlan::planned_lanes_with_caps(
                m.clone(),
                ctx,
                step_lanes,
                true,
                fw::CAP_RADAR_WIDE,
                false,
                false,
            )
            .unwrap();
            let pick = plan.radar.unwrap();
            assert_eq!(pick.chunk_tokens, want_chunk, "{} lanes={lanes} ctx={ctx}", m.family);
            assert_eq!(plan.required_radar_caps(), fw::CAP_RADAR_WIDE);
            let setup = RadarSetup {
                shape: super::super::core_shape(&m, pick.chunk_tokens),
                cap: pick.cap(),
                sum_addr: HBM,
            };
            let words = setup.config_words();
            assert_eq!(words[fw::RC_CHUNK_POS as usize], want_chunk as u32);
            assert_eq!(words[fw::RC_PACKED as usize], 0);
            assert!(check_live_radar_caps(&setup.shape, fw::CAP_RADAR_WIDE).is_ok());
            assert!(check_live_radar_caps(&setup.shape, 0).is_err());
            assert!(check_live_radar_caps(&setup.shape, fw::CAP_RADAR_PACKED).is_err());
        }
    }
}

#[test]
fn packed_8bit_keys_plan_validate_and_chunk_pieces_match_with_fail_closed_caps() {
    let mut m = example(KvBf16);
    m.kv_chunk = 4096;
    m.kstep_name = Some(|l| format!("L{l}_kstep"));

    // Must fail closed without CAP_RADAR_PACKED (including with CAP_RADAR_WIDE only).
    for caps in [0u32, fw::CAP_RADAR_WIDE] {
        let err = DirectPlan::planned_lanes_with_caps(
            m.clone(),
            4096,
            Lanes::ONE,
            true,
            caps,
            false,
            false,
        )
        .unwrap_err();
        assert!(err.contains("packed 8-bit keys"), "caps={caps:#x}: {err}");
    }

    // With CAP_RADAR_PACKED (and CAP_RADAR_WIDE for 2 lanes x 1M):
    let plan = DirectPlan::planned_lanes_with_caps(
        m.clone(),
        1_048_576,
        Lanes { count: 2, rows: 2 },
        true,
        fw::CAP_RADAR_WIDE | fw::CAP_RADAR_PACKED,
        false,
        false,
    )
    .unwrap();
    let pick = plan.radar.unwrap();
    assert_eq!(pick.chunk_tokens, 2048);
    assert_eq!(
        plan.required_radar_caps(),
        fw::CAP_RADAR_WIDE | fw::CAP_RADAR_PACKED
    );
    assert_eq!(plan.names().kstep.as_deref(), Some("L51_kstep"));
    // Queries remain BF16 (2 * dh), while packed keys are 1 byte/element (1 * dh).
    assert_eq!(plan.layout.query_row, m.nkv * m.gq * m.dh * 2);
    plan.reads([
        Blocks { count: m.nkv, row: m.dh },
        Blocks { count: m.nkv * m.gq, row: m.dh * 2 },
    ])
    .unwrap();
    assert!(plan
        .reads([
            Blocks { count: m.nkv, row: m.dh * 2 },
            Blocks { count: m.nkv * m.gq, row: m.dh * 2 },
        ])
        .is_err());

    // Packed key-span validation: rows (1 byte/elem) + steps (2 bytes/head/pos), pairwise disjoint.
    let positions = 1_048_576u64;
    let row_bytes = positions * m.nkv * m.dh;
    let step_bytes = positions * m.nkv * 2;
    let r0 = span(HBM, row_bytes);
    let s0 = span(HBM + row_bytes, step_bytes);
    let r1 = span(HBM + row_bytes + step_bytes, row_bytes);
    let s1 = span(HBM + 2 * row_bytes + step_bytes, step_bytes);
    let rs = span(HBM + 2 * (row_bytes + step_bytes), row_bytes);
    let ss = span(HBM + 3 * row_bytes + 2 * step_bytes, step_bytes);
    plan.check_key_spans(&[(r0, Some(s0)), (r1, Some(s1))]).unwrap();
    plan.check_key_spans(&[(r0, Some(s0)), (r1, Some(s1)), (rs, Some(ss))])
        .unwrap();
    // Missing steps, wrong step size, overlapping steps/rows, or unexpected steps on unpacked plan fail.
    assert!(plan.check_key_spans(&[(r0, None), (r1, Some(s1))]).is_err());
    assert!(plan
        .check_key_spans(&[(r0, Some(span(s0.address(), step_bytes - CACHE_LINE))), (r1, Some(s1))])
        .is_err());
    assert!(plan.check_key_spans(&[(r0, Some(s0)), (r1, Some(s0))]).is_err());
    assert!(plan.check_key_spans(&[(r0, Some(r0)), (r1, Some(s1))]).is_err());
    let unpacked = DirectPlan::planned_lanes_with_caps(
        example(KvBf16),
        4096,
        Lanes::ONE,
        true,
        0,
        false,
        false,
    )
    .unwrap();
    let u_rows = span(HBM, 4096 * m.nkv * m.dh * 2);
    let u_steps = span(HBM + u_rows.bytes(), 4096 * m.nkv * 2);
    assert!(unpacked.check_key_spans(&[(u_rows, Some(u_steps))]).is_err());

    // RadarGeometry builds packed 7-word pieces for 2,048-position chunks and fails closed on live caps.
    let setup = RadarSetup {
        shape: super::super::core_shape(&m, pick.chunk_tokens),
        cap: pick.cap(),
        sum_addr: HBM,
    };
    let words = setup.config_words();
    assert_eq!(words[fw::RC_CHUNK_POS as usize], 2048);
    assert_eq!(words[fw::RC_PACKED as usize], 1);
    assert!(check_live_radar_caps(&setup.shape, fw::CAP_RADAR_WIDE | fw::CAP_RADAR_PACKED).is_ok());
    assert!(check_live_radar_caps(&setup.shape, fw::CAP_RADAR_WIDE).is_err());
    assert!(check_live_radar_caps(&setup.shape, fw::CAP_RADAR_PACKED).is_err());
    let geo = RadarGeometry {
        layer: pick.unit,
        setup,
        chunk_tokens: pick.chunk_tokens,
        kv_chunk: m.kv_chunk,
        key_groups: m.nkv,
        kcaches: vec![
            KeyCache { rows: (r0.address(), r0.bytes()), steps: Some((s0.address(), s0.bytes())) },
            KeyCache { rows: (r1.address(), r1.bytes()), steps: Some((s1.address(), s1.bytes())) },
        ],
        staging: Some(KeyCache { rows: (rs.address(), rs.bytes()), steps: Some((ss.address(), ss.bytes())) }),
    };
    for lane in 0..2 {
        for chunk in [0u64, 1, pick.per_lane - 1] {
            let pieces = geo.chunk_pieces(lane, chunk).unwrap();
            assert!(!pieces.is_empty() && pieces.len() as u64 <= fw::MAX_PIECES);
            assert!(pieces.iter().all(|p| p.steps.is_some()));
        }
    }
}

#[test]
fn off_path_does_nothing_even_with_profile_override() {
    let m = example(KvBf16);
    assert!(profile::with_profile(Some(Path::new("/nonexistent/direct/nic/profile")), || {
        DirectPlan::select(m, 1_048_576, Lanes { count: 4, rows: 4 }, None, true)
    })
    .unwrap()
    .is_none());
}

#[test]
fn serve_route_open_and_worker_launch_preserve_scoped_radar_caps() {
    let m = TapModel { kv_chunk: 4096, ..example(KvBf16) };
    let lanes = Lanes { count: 2, rows: 2 };
    // Simulate parent `--serve` process without an active `with_profile` scope:
    // `current_radar_caps()` fails closed to 0 and refuses 2x1M wide chunks.
    assert_eq!(profile::current_radar_caps(), 0);
    assert!(DirectPlan::planned_lanes_with_caps(
        m.clone(),
        1_048_576,
        lanes,
        true,
        profile::current_radar_caps(),
        false,
        false,
    )
    .is_err());

    // Inside the scoped profile wrapper used by both startup `routes_of` and on-demand
    // `Route::open` / `start_with_grant` / `start_dspine` / `load_with_profile`, both phases
    // observe identical `CAP_RADAR_WIDE | CAP_RADAR_PACKED` capabilities and produce the exact
    // same `RadarPick` and HBM reservation.
    let plan_startup = profile::with_radar_caps(fw::CAP_RADAR_WIDE | fw::CAP_RADAR_PACKED, || {
        DirectPlan::planned_lanes_with_caps(
            m.clone(),
            1_048_576,
            lanes,
            true,
            profile::current_radar_caps(),
            false,
            false,
        )
        .unwrap()
    });
    let plan_open = profile::with_radar_caps(fw::CAP_RADAR_WIDE | fw::CAP_RADAR_PACKED, || {
        DirectPlan::planned_lanes_with_caps(
            m.clone(),
            1_048_576,
            lanes,
            true,
            profile::current_radar_caps(),
            false,
            false,
        )
        .unwrap()
    });
    assert_eq!(plan_startup.radar, plan_open.radar);
    assert_eq!(plan_startup.hbm_bytes(), plan_open.hbm_bytes());
    assert_eq!(plan_open.radar.unwrap().chunk_tokens, 2048);
    // And leaving the scope restores fail-closed 0.
    assert_eq!(profile::current_radar_caps(), 0);

    // Non-radar plans return Ok(()) from check_key_spans without evaluating key-span math.
    let obs_only = DirectPlan::from_selection(
        TapModel { kv_chunk: 4096, ..example(KvBf16) },
        u64::MAX - 4096,
        Lanes::ONE,
        None,
        0,
        None,
        None,
        true,
    )
    .unwrap();
    assert!(obs_only.check_key_spans(&[]).is_ok());
    assert!(obs_only.check_key_spans(&[(span(HBM, CACHE_LINE), None)]).is_err());
}

#[test]
fn serve_route_open_and_worker_launch_source_sites_wrap_with_profile() {
    // Contract guard: every parent-side `--serve` route-open and worker-launch entry point that
    // plans Direct taps must establish a `profile::with_profile*` scope so startup planning and
    // first-request worker open never diverge on `CAP_RADAR_WIDE` / `CAP_RADAR_PACKED`.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for (rel, anchor) in [
        ("server/direct/aliases.rs", "Self::Refused(why) => Err(why.clone()),"),
        ("server/direct.rs", "resident_bytes: crate::nic::options::with_configured_for"),
        ("engine/direct_worker/dspine.rs", "fn start_dspine"),
        ("engine/qwen3/direct/batch_worker.rs", "fn start_with_grant"),
        ("engine/qwen4/direct/batch_worker.rs", "fn start_with_grant"),
        ("engine/muse_glimmer/direct/worker.rs", "fn start_with_grant"),
        ("engine/gemma4/direct/worker.rs", "fn start_with_grant"),
        ("engine/inkling2/direct/worker.rs", "fn start_with_grant"),
        ("engine/qwen3/direct/engine.rs", "pub fn load("),
        ("engine/qwen4/direct/decode.rs", "pub fn load_with_profile("),
        ("engine/muse_glimmer/direct/engine.rs", "pub fn load("),
    ] {
        let src = std::fs::read_to_string(root.join(rel)).unwrap();
        let pos = src.find(anchor).unwrap_or_else(|| panic!("missing {anchor} in {rel}"));
        let tail = &src[pos..src.len().min(pos + 3200)];
        assert!(
            tail.contains("profile::with_profile") || tail.contains("profile::enter_profile"),
            "{rel} ({anchor}) must wrap parent-side tap planning in insight::direct::profile::{{with,enter}}_profile*"
        );
    }
}

/// Beside a step a key chunk is summed up where it ends before the step does, by what the last ones took. One
/// that never fits waits for a few steps at most, so the radar comes to see every row.
#[test]
fn a_waiting_key_chunk_fits_beside_a_step_or_waits_a_few() {
    let ms = Duration::from_millis;
    let b = Beside { rows: 0, chunk: ms(8), step: ms(10), waited: 0 };
    assert!(fits_beside(ms(0), &b) && fits_beside(ms(2), &b) && !fits_beside(ms(3), &b));
    // (nothing is known of the steps yet)
    assert!(!fits_beside(ms(0), &Beside::default()));
    assert!((0..PATIENCE).all(|waited| !fits_beside(ms(3), &Beside { waited, ..b })));
    assert!(fits_beside(ms(3), &Beside { waited: PATIENCE, ..b }));
}
