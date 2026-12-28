//! Host contracts for the exact stage worker, including the last lane of a shifted cut.
use super::*;
use crate::engine::{
    multi_card::transport::TransportConfig,
    nemochonk::{
        cards::{
            lossless::policy::index_empty_tiles,
            stage_loader::{FormatSettings, place_state},
            worker::{
                CACHE_FMT_BF16, CACHE_FMT_DEFAULT, CACHE_FMT_FP8, WorkerOpenSpec, read_open_spec,
                write_open_spec,
            },
        },
        runtime::scheduler::PrefixTracker,
        spec::{
            KvCacheFormat,
            tests::{flash_spec_for_tests, nano_spec_for_tests},
        },
    },
};

#[test]
fn lbf16_exact_workers_recut_and_bind_every_lane_within_budget() {
    for (spec, cards) in [(nano_spec_for_tests(), 1), (flash_spec_for_tests(), 4)] {
        index_empty_tiles(&spec);
        for mode in ["0", "speed", "1"] {
            let on = if mode == "0" { "0" } else { "1" };
            let opts = FormatSettings {
                fp8: Some("0".into()),
                moe_v2: Some("0".into()),
                stage_balance: (cards == 4).then(|| "reads".into()),
                lbf16_trunk: Some(mode.into()),
                lbf16_drafter: Some(on.into()),
                lbf16_head: Some(on.into()),
                ..Default::default()
            };
            let sent = StageFormats::resolve(&spec, opts.vars()).unwrap();
            let worker = FormatSettings::from_fields(opts.fields().map(str::to_owned));
            assert_eq!(worker, opts);
            let f = StageFormats::resolve(&spec, worker.vars()).unwrap();
            assert!(sent == f);
            let mut short = vec![];
            for (ctx, lanes, fp8) in [
                (8192, 1, false),
                (262144, 1, false),
                (524288, 2, false),
                (1048576, 4, true),
                (524288, 8, true),
                (1048576, 8, false),
                (1048576, 8, true),
            ] {
                let state = spec
                    .default_state_opts(ctx, lanes)
                    .with_cache_formats(fp8.then_some(KvCacheFormat::Fp8Group128F32Scale), None);
                let result = place_state(&spec, cards, state, &sent, 2048);
                if ctx == 1048576 && lanes == 8 && (cards == 1 || !fp8) {
                    assert!(result.err().unwrap().contains("does not fit"));
                    continue;
                }
                let (plan, _) = result.unwrap();
                let ends = plan.stages.iter().map(|s| s.block_end).collect::<Vec<_>>();
                if ctx == 8192 {
                    short = ends.clone();
                } else if lanes == 1 {
                    assert_eq!(ends, short);
                } else if cards == 4 && lanes == 8 && ctx == 1048576 {
                    assert_ne!(ends, short);
                }
                let transport = TransportConfig {
                    max_slot_bytes: plan.border_token_bytes as usize * plan.tile_rows as usize,
                    ..Default::default()
                };
                for s in &plan.stages {
                    assert!(s.fits());
                    let tag = if fp8 { CACHE_FMT_FP8 } else { CACHE_FMT_BF16 };
                    let open = WorkerOpenSpec::from_stage(
                        &plan,
                        s,
                        s.rank as u32,
                        None,
                        8,
                        &transport,
                        "weights".into(),
                        "kernels".into(),
                    )
                    .unwrap()
                    .with_cache_formats(tag, CACHE_FMT_DEFAULT);
                    let mut wire = vec![];
                    write_open_spec(&mut wire, &open).unwrap();
                    let got = read_open_spec(&mut &wire[..]).unwrap();
                    assert_eq!(got, open);
                    let arena = StageArenaPlan::plan_with_formats(
                        &spec,
                        &plan,
                        s,
                        state,
                        got.tile_rows,
                        2,
                        got.max_step_rows,
                        &f,
                    )
                    .unwrap();
                    assert!(arena.total_hbm_bytes + s.session_reserve_bytes <= s.usable_hbm_bytes);
                    assert_eq!(arena.step_mem.is_some(), lanes > 1);
                    let base = Arena::hbm(0x1001_6008_0000_0000, arena.total_hbm_bytes)
                        .unwrap()
                        .backing();
                    let space = arena.state_arena.bind(base).unwrap();
                    let layout = &arena.lane_state;
                    let mut end = space.address();
                    for i in 0..got.lanes as u32 {
                        let span = layout.lane_span(space, i).unwrap();
                        assert!(span.address() >= end);
                        end = span.address() + span.bytes();
                        layout.bind_lane(span).unwrap();
                    }
                    assert!(layout.lane_span(space, got.lanes as u32).is_err());
                }
            }
        }
    }
}

#[test]
fn lbf16_extended_read_checkpoints_keep_draft_slots_lane_local() {
    for tile in [2048, 4096] {
        for lanes in [2, 4, 8] {
            let mut held = PrefixTracker::new(lanes, tile);
            let rows = tile as usize;
            let mut busy = vec![false; lanes];
            for i in 0..lanes {
                let mut prompt = vec![i as i32; rows];
                held.save_lane(i, Some(prompt.clone()));
                prompt.push(23);
                held.note_mtp_slots(i, rows, &prompt);
            }
            for i in 0..lanes {
                let mut prompt = vec![i as i32; rows];
                assert_eq!(
                    held.pick_free_lane(&busy, &prompt, true)
                        .unwrap()
                        .1
                        .reused(),
                    0
                );
                prompt.push(23);
                let (lane, hit, _) = held.pick_free_lane(&busy, &prompt, true).unwrap();
                assert_eq!((lane, hit.reused()), (i, rows));
                assert_eq!(held.mtp_primed(lane, rows, &prompt), rows);
                prompt[rows] += 1;
                assert_eq!(held.mtp_primed(lane, rows, &prompt), rows - 1);
                busy[i] = true;
                assert_eq!(
                    held.pick_free_lane(&busy, &prompt, true)
                        .unwrap()
                        .1
                        .reused(),
                    0
                );
                busy[i] = false;
                held.clear_lane(i);
                assert_eq!(
                    held.pick_free_lane(&busy, &prompt, true)
                        .unwrap()
                        .1
                        .reused(),
                    0
                );
            }
        }
    }
}
