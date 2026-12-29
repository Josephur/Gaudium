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
fn the_radar_reads_bf16_and_fp8_keys_and_not_yet_k8v4() {
    // today's firmware decodes BF16 and FP8 E4M3 key elements; the packed K8V4 cache is refused
    // (a later firmware may read its FP8 key rows: this pins today's answer, not a bound)
    assert!(v::rd_kv_known(KvDtype::KvBf16));
    assert!(v::rd_kv_known(KvDtype::KvFp8));
    assert!(!v::rd_kv_known(KvDtype::KvK8v4));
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
    // a reader without long summaries sums 1,024 positions: one lane still fits, two are refused
    assert_eq!(radar_shape(&m, ctx, 1, 0).unwrap(), radar_shape(&m, ctx, 1, fw::CAPS).unwrap());
    let e = radar_shape(&m, ctx, 2, 0).unwrap_err();
    assert!(e.contains("512 summaries per lane") && e.contains("at most 1024 positions") && e.contains("of this backend"), "{e}");
    // past what any reader covers, the backend is not the reason
    let e = radar_shape(&m, ctx, 5, 0).unwrap_err();
    assert!(!e.contains("of this backend"), "{e}");
    assert!(radar_shape(&m, ctx, 5, fw::CAPS).is_err());
}

#[test]
fn packed_keys_need_the_reader_that_takes_them() {
    let mut m = model();
    m.kstep_name = Some(|l| format!("L{l}_kstep"));
    let e = radar_shape(&m, 4096, 1, fw::CAP_RADAR_WIDE).unwrap_err();
    assert!(e.contains("--kv-cache int8"), "{e}");
    assert_eq!(radar_shape(&m, 4096, 1, fw::CAPS).unwrap().chunk_tokens, 32);
    // the core is told where each channel's code stands; the queries stay BF16
    let s = core_shape(&m, 32);
    assert!(s.packed && s.elem == 2);
    assert_eq!((s.lut[0], s.lut[1], s.lut[128], s.lut[255]), (0, 2, 1, 255));
    let mut places = s.lut.clone();
    places.sort_unstable();
    assert_eq!(places, (0..256).collect::<Vec<i32>>());
    // another row length has no table of places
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

/// Every start and length on a small scale: a window of 16, buffers up to half a window.
#[test]
fn a_placed_buffer_is_in_its_room_and_in_one_window() {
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

/// `--context-radar` beside `--steer`: a load that steers has the radar of one that does not.
#[test]
fn a_load_that_steers_keeps_its_readouts() {
    let o = options::Options { radar: true, steer_file: Some("/m/patch.json".into()), ..Default::default() };
    let of = |o: &options::Options, lanes| want(o, &model(), 32_768, lanes, 0, ProbeAsk::File(None)).unwrap();
    for lanes in [1, 4] {
        let w = of(&o, lanes).unwrap();
        let plain = of(&options::Options { steer_file: None, ..o.clone() }, lanes).unwrap();
        assert!(w.radar.is_some() && w.probes.is_none() && w.calibrate.is_none());
        assert_eq!(w.radar, plain.radar);
    }
    // steering alone reads nothing
    assert!(of(&options::Options { radar: false, ..o }, 4).is_none());
}
