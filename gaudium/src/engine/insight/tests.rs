use super::*;

fn model() -> TapModel {
    TapModel {
        family: "test",
        unit: Unit::Layer,
        units: 64,
        hidden: 5120,
        hidden_stride: 10240,
        hidden_bf16: true,
        attention_units: (0..64).filter(|l| l % 4 == 3).collect(),
        nkv: 4,
        gq: 6,
        dh: 256,
        query_order: QueryOrder::HeadGroupRows,
        kv_dtype: KvDtype::KvBf16,
        kv_chunk: 4096,
        default_radar_unit: default_radar_unit(64, &(0..64).filter(|l| l % 4 == 3).collect::<Vec<_>>()),
        watchdog_unit: 63,
        hidden_name: |l| format!("L{l}_out"),
        query_name: |l| format!("L{l}_qb"),
        kcache_name: |l| format!("L{l}_kcache"),
        kstep_name: None,
    }
}

#[test]
fn batched_launches_take_turns_over_the_buffers() {
    // today's turn order (the laws bound it; this pins it)
    let mut t = v::NcTurn::NcTurn0;
    let (mut ahead, mut after) = (Vec::new(), Vec::new());
    for _ in 0..8 {
        ahead.push(v::it_turn_slot(true, t));
        after.push(v::it_turn_slot(false, t));
        t = v::nc_turn_next(t);
    }
    assert_eq!(ahead, vec![0, 1, 2, 3, 0, 1, 2, 3]);
    assert_eq!(after, vec![0, 1, 0, 1, 0, 1, 0, 1]);
}

#[test]
fn the_radar_reads_bf16_and_fp8_keys_and_not_yet_k8v4() {
    // today's firmware decodes BF16 and FP8 E4M3 key elements; the packed K8V4 cache is refused
    // (a later firmware may read its FP8 key rows: this pins today's answer, not a bound)
    assert!(v::rd_kv_known(KvDtype::KvBf16));
    assert!(v::rd_kv_known(KvDtype::KvFp8));
    assert!(!v::rd_kv_known(KvDtype::KvK8v4));
}

#[test]
fn a_launch_of_another_kind_moves_the_clock_past_every_ring() {
    // (picked by turn, launched ahead) of the launch before and of this one; today's gaps
    let kinds = [(false, false), (false, true), (true, false), (true, true)];
    for &(wt, wa) in &kinds {
        for &(t, a) in &kinds {
            let gap = v::it_kind_gap(wt, wa, t, a);
            if (wt, wa) == (t, a) {
                assert_eq!(gap, 0, "{wt} {wa}");
            } else {
                // a reader of the earlier launch finds it stale once this launch is counted
                assert_eq!(gap, tap_slots(), "{wt} {wa} -> {t} {a}");
                assert!(!v::nc_fresh(10, 10 + 1 + gap, v::nc_tap_ring(wa)));
            }
        }
    }
}

#[test]
fn the_plan_gives_every_core_read_buffer_the_room_for_one_window() {
    let m = model();
    let pick = RadarPick { unit: 35, chunk_tokens: 256, per_lane: 1024, lanes: 1 };
    let w = Want { tensors: vec!["L47_out".into(), "L35_qb".into()], radar: Some(pick), probes: None, calibrate: None, steer: None, watchdog: None, capture: None, lanes: 1 };
    let (out, qb, sum) = (5120 * 16 * 2, 256 * 96 * 256 * 2, 1024 * (4 * 256 + fw::EXP_PAD));
    let mut acts = BTreeMap::new();
    acts.insert("L47_out".to_string(), out);
    acts.insert("L35_qb".to_string(), qb);
    acts.insert("ids".to_string(), 64);
    let lens = plan(&w, &m, &mut acts, true).unwrap();
    // four buffers per tapped tensor (its own and three more) and the summaries: each is planned
    // with twice its bytes, and remembered with the bytes it holds
    assert_eq!(tap_slots(), 4);
    for (name, len) in [("L47_out", out), ("L35_qb", qb)] {
        assert_eq!((acts[name], lens[name]), (2 * len, len));
        for slot in 1..tap_slots() {
            assert_eq!((acts[&alt_name(name, slot)], lens[&alt_name(name, slot)]), (2 * len, len));
        }
    }
    assert_eq!((acts[RADAR_SUM], lens[RADAR_SUM]), (2 * sum, sum));
    assert_eq!((acts["ids"], lens.contains_key("ids")), (64, false));
    // a tensor the step does not have is refused
    assert!(plan_alternates(&["L46_qb".to_string()], &mut acts).is_err());
    // two lanes: the table holds both lanes' ranges
    let w2 = Want { radar: Some(RadarPick { lanes: 2, per_lane: 512, ..pick }), ..w };
    let mut acts2 = BTreeMap::new();
    acts2.insert("L47_out".to_string(), out);
    acts2.insert("L35_qb".to_string(), qb);
    let lens2 = plan(&w2, &m, &mut acts2, true).unwrap();
    assert_eq!(lens2[RADAR_SUM], sum);
}

#[test]
fn a_placed_buffer_is_in_its_room_and_in_one_window() {
    // every start and length on a small scale: a window of 16, buffers up to half a window
    let span = 16u64;
    for addr in 0..4 * span {
        for len in 0..=span / 2 {
            let at = v::nc_window_place(addr, len, span);
            assert!(at >= addr && at + len <= addr + v::nc_window_room(len), "addr {addr} len {len}: {at}");
            assert!(v::nc_in_window(at, len, span), "addr {addr} len {len}: {at}");
            assert!(at % span + len <= span);
        }
    }
}

#[test]
fn the_default_radar_unit_is_an_attention_unit_near_four_fifths() {
    let m = model();
    assert_eq!(m.default_radar_unit, Some(51));
    assert!(m.check().is_ok());
    assert_eq!(default_radar_unit(10, &[]), None);
}

#[test]
fn a_description_outside_its_trunk_is_refused() {
    let mut m = model();
    m.attention_units.push(64);
    assert!(m.check().is_err());
    // a stride too short for the hidden rows is the features' decision, not the description's
    let mut m = model();
    m.hidden_stride = 100;
    assert!(m.check().is_ok());
    assert!(!v::it_wd_ok(m.hidden_bf16, m.hidden, m.units, m.hidden_stride, fw::MAX_WD_ELEMS));
    let mut m = model();
    m.watchdog_unit = 64;
    assert!(m.check().is_err());
}

#[test]
fn every_lane_gets_a_range_of_the_table_for_its_context() {
    let m = model();
    // one lane: the finest chunk size whose summaries of 262,144 positions fit 1024
    let one = radar_shape(&m, 262_144, 1, 0).unwrap();
    assert_eq!((one.unit, one.chunk_tokens, one.per_lane, one.cap()), (51, 256, 1024, 1024));
    // two lanes at 253,952 positions each: 512 summaries per lane
    let two = radar_shape(&m, 253_952, 2, 0).unwrap();
    assert_eq!((two.chunk_tokens, two.per_lane, two.cap()), (512, 496, 992));
    assert!(two.cap() <= fw::MAX_CHUNKS);
    // a context no chunk size covers with the lanes' share of the table is refused, with the reason
    let e = radar_shape(&m, 262_144, 16, 0).unwrap_err();
    assert!(e.contains("summaries per lane"), "{e}");
}

#[test]
fn longer_summaries_cover_a_million_positions_for_several_lanes() {
    let (m, ctx) = (model(), 1 << 20);
    for (lanes, tokens) in [(1, 1024), (2, 2048), (3, 4096), (4, 4096)] {
        let pick = radar_shape(&m, ctx, lanes, fw::CAPS).unwrap();
        assert_eq!((pick.chunk_tokens, pick.per_lane), (tokens, ctx / tokens), "{lanes} lanes");
        assert!(pick.cap() <= fw::MAX_CHUNKS);
        // what the core is told: no more positions than it takes in one summary
        assert_eq!(core_shape(&m, pick.chunk_tokens).pos, tokens);
    }
    // an older image sums 1,024 positions: one lane still fits, two are refused with the way out
    assert_eq!(radar_shape(&m, ctx, 1, 0).unwrap(), radar_shape(&m, ctx, 1, fw::CAPS).unwrap());
    let e = radar_shape(&m, ctx, 2, 0).unwrap_err();
    assert!(e.contains("512 summaries per lane") && e.contains("at most 1024 positions") && e.contains("firmware/nic-core"), "{e}");
    // past what the current image covers, a newer image is no way out
    let e = radar_shape(&m, ctx, 5, 0).unwrap_err();
    assert!(!e.contains("firmware/nic-core"), "{e}");
    assert!(radar_shape(&m, ctx, 5, fw::CAPS).is_err());
}

#[test]
fn packed_keys_need_the_image_that_reads_them() {
    let mut m = model();
    m.kstep_name = Some(|l| format!("L{l}_kstep"));
    let e = radar_shape(&m, 4096, 1, fw::CAP_RADAR_WIDE).unwrap_err();
    assert!(e.contains("--kv-cache int8") && e.contains("firmware/nic-core"), "{e}");
    assert_eq!(radar_shape(&m, 4096, 1, fw::CAPS).unwrap().chunk_tokens, 32);
    // the core is told where each channel's code stands; the queries stay BF16
    let s = core_shape(&m, 32);
    assert!(s.packed && s.elem == 2);
    assert_eq!((s.lut[0], s.lut[1], s.lut[128], s.lut[255]), (0, 2, 1, 255));
    let mut places = s.lut.clone();
    places.sort_unstable();
    assert_eq!(places, (0..256).collect::<Vec<i32>>());
    // another row length has no table of places
    m.kstep_name = Some(|l| format!("L{l}_kstep"));
    m.dh = 128;
    assert!(radar_shape(&m, 4096, 1, fw::CAPS).unwrap_err().contains("128 channels"));
}

#[test]
fn a_shape_the_firmware_does_not_take_is_refused() {
    let mut m = model();
    m.nkv = 16;
    assert!(radar_shape(&m, 4096, 1, 0).unwrap_err().contains("kv heads"));
    let mut m = model();
    m.dh = 254;
    assert!(radar_shape(&m, 4096, 1, 0).is_err());
    let mut m = model();
    m.query_order = QueryOrder::Other;
    assert!(radar_shape(&m, 4096, 1, 0).unwrap_err().contains("order"));
    let mut m = model();
    m.attention_units.clear();
    m.default_radar_unit = None;
    assert!(radar_shape(&m, 4096, 1, 0).is_err());
}

#[test]
fn a_batched_steps_tapped_tensors_are_its_shared_rows_and_each_slots_block() {
    let mut acts = BTreeMap::new();
    for n in ["L47_out", "s0_L35_qb", "s1_L35_qb", "s0_L47_out", "x0"] {
        acts.insert(n.to_string(), 64u64);
    }
    let prefixes: Vec<String> = ["", "s0_", "s1_"].iter().map(|s| s.to_string()).collect();
    let t = path_tensors(&["L47_out".to_string(), "L35_qb".to_string()], &prefixes, &acts);
    // (a name the step has under a slot prefix is that slot's own; one it lacks is left out)
    assert_eq!(t, vec!["L47_out", "s0_L47_out", "s0_L35_qb", "s1_L35_qb"]);
}

fn steering(hidden: usize, layers: &[u64]) -> Arc<Steering> {
    let file = crate::steer::tests::file(hidden, layers, "");
    Arc::new(Steering::new(crate::steer::SteerPatch::parse(&file).unwrap()))
}

#[test]
fn a_patch_is_taken_only_by_a_model_with_its_hidden_size_its_layers_and_few_enough_lanes() {
    let m = model();
    assert!(steer_shape(&m, 1, steering(5120, &[14, 30, 63])).is_ok());
    assert!(steer_shape(&m, fw::MAX_STEER_LANES, steering(5120, &[30])).is_ok());
    // another hidden size, a layer the trunk does not have, more lanes than the table holds
    let e = steer_shape(&m, 1, steering(3840, &[30])).unwrap_err();
    assert!(e.contains(options::STEER_FLAG) && e.contains("3840") && e.contains("5120"), "{e}");
    assert!(steer_shape(&m, 1, steering(5120, &[30, 64])).unwrap_err().contains("layer 64"));
    assert!(steer_shape(&m, fw::MAX_STEER_LANES + 1, steering(5120, &[30])).unwrap_err().contains("lanes"));
    // hidden rows that are not BF16, or closer together than a row is long
    let mut other = model();
    other.hidden_bf16 = false;
    assert!(steer_shape(&other, 1, steering(5120, &[30])).is_err());
    let mut tight = model();
    tight.hidden_stride = 5120;
    assert!(steer_shape(&tight, 1, steering(5120, &[30])).is_err());
}

// `--context-radar` beside `--steer`: a load whose own kernel steers has the radar and asks no core for the
// patch. One that steers with the patcher core needs the patch file of its model.
#[test]
fn a_load_that_steers_in_a_kernel_keeps_its_readouts() {
    let o = options::Options { radar: true, steer_file: Some("/m/patch.json".into()), ..Default::default() };
    let of = |o: &options::Options, lanes, steering| want_with(o, &model(), 32_768, lanes, Cores::all(), ProbeAsk::File(None), steering);
    for lanes in [1, 4] {
        let w = of(&o, lanes, SteerAsk::Kernel).unwrap().unwrap();
        let plain = of(&options::Options { steer_file: None, ..o.clone() }, lanes, SteerAsk::Kernel).unwrap().unwrap();
        assert!(w.radar.is_some() && w.steer.is_none());
        assert_eq!((w.tensors, w.lanes), (plain.tensors, plain.lanes));
        assert!(of(&o, lanes, SteerAsk::Core(None)).err().unwrap().contains(options::STEER_FLAG));
    }
    // steering alone taps nothing
    assert!(of(&options::Options { radar: false, ..o }, 4, SteerAsk::Kernel).unwrap().is_none());
}

#[test]
fn the_plan_holds_the_patchers_buffer_and_every_layers_rows_in_turn() {
    let m = model();
    let st = steering(5120, &[14, 30]);
    let tensors: Vec<String> = st.patch.layers.iter().map(|l| (m.hidden_name)(l.layer)).collect();
    assert_eq!(tensors, vec!["L14_out".to_string(), "L30_out".to_string()]);
    let w = Want { tensors, radar: None, probes: None, calibrate: None, steer: Some(st), watchdog: None, capture: None, lanes: 2 };
    let out = 5120 * 16 * 2;
    let mut acts = BTreeMap::new();
    acts.insert("L14_out".to_string(), out);
    acts.insert("L30_out".to_string(), out);
    let lens = plan(&w, &m, &mut acts, true).unwrap();
    // the control table and one direction row per layer, with the room to lie in one window
    let buf = fw::CT_BYTES + 2 * 5120;
    assert_eq!((acts[STEER_BUF], lens[STEER_BUF]), (2 * buf, buf));
    for name in ["L14_out", "L30_out"] {
        for slot in 1..tap_slots() {
            assert_eq!(lens[&alt_name(name, slot)], out);
        }
    }
    // a path without the load's own buffers (a verify step's) plans no second patcher buffer
    let mut acts = BTreeMap::new();
    acts.insert("L14_out".to_string(), out);
    acts.insert("L30_out".to_string(), out);
    assert!(!plan(&w, &m, &mut acts, false).unwrap().contains_key(STEER_BUF));
    // a layer the step graphs do not hold is refused, not skipped
    let mut acts = BTreeMap::new();
    acts.insert("L14_out".to_string(), out);
    assert!(plan(&w, &m, &mut acts, true).unwrap_err().contains("L30_out"));
}
