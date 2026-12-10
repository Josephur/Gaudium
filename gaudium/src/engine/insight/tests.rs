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
    }
}

#[test]
fn a_launch_is_bound_to_the_buffer_of_its_parity_and_pair() {
    let names = vec!["L47_out".to_string(), "L35_qb".to_string()];
    let mut addr = BTreeMap::new();
    addr.insert("L47_out".to_string(), 100u64);
    for slot in 1..tap_slots() {
        addr.insert(alt_name("L47_out", slot), 100 + 100 * slot);
    }
    addr.insert("L35_qb".to_string(), 900);
    // (no further buffers for L35_qb on this path: it keeps its own)
    let bound = |parity: usize, second: bool| {
        let mut p = addr.clone();
        bind(&names, &addr, parity, second, &mut p);
        (p["L47_out"], p["L35_qb"])
    };
    assert_eq!(bound(0, false), (100, 900));
    assert_eq!(bound(1, false), (200, 900));
    assert_eq!(bound(0, true), (300, 900));
    assert_eq!(bound(1, true), (400, 900));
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
fn the_plan_gives_every_core_read_buffer_the_room_for_one_window() {
    let m = model();
    let pick = RadarPick { unit: 35, chunk_tokens: 256, per_lane: 1024, lanes: 1 };
    let w = Want { tensors: vec!["L47_out".into(), "L35_qb".into()], radar: Some(pick), probes: None, watchdog: None, capture: None, lanes: 1 };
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
    // on the card's scale: a 12.6 MiB query block whose room starts 1 MiB before a window's end
    let (len, start) = (256 * 96 * 256 * 2u64, 3 * fw::WIN_SPAN - (1 << 20));
    let mut addr = BTreeMap::new();
    addr.insert("L51_qb".to_string(), start);
    addr.insert("other".to_string(), 7);
    let mut lens = CoreRead::new();
    lens.insert("L51_qb".to_string(), len);
    place(&lens, &mut addr).unwrap();
    assert_eq!((addr["L51_qb"], addr["other"]), (start + len, 7));
    assert!(addr["L51_qb"] >= 3 * fw::WIN_SPAN && addr["L51_qb"] + len <= start + 2 * len);
    // a buffer longer than half a window can have no place in its room: the load fails
    let mut big = CoreRead::new();
    big.insert("L51_qb".to_string(), fw::WIN_SPAN - 4096);
    let mut addr = BTreeMap::new();
    addr.insert("L51_qb".to_string(), 3 * fw::WIN_SPAN - (1 << 20));
    assert!(place(&big, &mut addr).unwrap_err().contains("one address window"));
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
    let one = radar_shape(&m, 262_144, 1).unwrap();
    assert_eq!((one.unit, one.chunk_tokens, one.per_lane, one.cap()), (51, 256, 1024, 1024));
    // two lanes at 253,952 positions each: 512 summaries per lane
    let two = radar_shape(&m, 253_952, 2).unwrap();
    assert_eq!((two.chunk_tokens, two.per_lane, two.cap()), (512, 496, 992));
    assert!(two.cap() <= fw::MAX_CHUNKS);
    // a context no chunk size covers with the lanes' share of the table is refused, with the reason
    let e = radar_shape(&m, 262_144, 8).unwrap_err();
    assert!(e.contains("summaries per lane"), "{e}");
}

#[test]
fn a_shape_the_firmware_does_not_take_is_refused() {
    let mut m = model();
    m.nkv = 16;
    assert!(radar_shape(&m, 4096, 1).unwrap_err().contains("kv heads"));
    let mut m = model();
    m.dh = 254;
    assert!(radar_shape(&m, 4096, 1).is_err());
    let mut m = model();
    m.query_order = QueryOrder::Other;
    assert!(radar_shape(&m, 4096, 1).unwrap_err().contains("order"));
    let mut m = model();
    m.attention_units.clear();
    m.default_radar_unit = None;
    assert!(radar_shape(&m, 4096, 1).is_err());
}

#[test]
fn a_core_is_given_only_the_rows_of_its_lane_under_the_limit() {
    // a lane of 8 rows at row 16 of a batched step: rows 0, 2 and 5 accepted
    assert_eq!(core_rows(16, 8, &[0, 2, 5]), vec![16, 18, 21]);
    // a row past the lane's width is never given (nor any after it: the rows are the reply's
    // tokens in order)
    assert_eq!(core_rows(16, 8, &[0, 8, 1]), vec![16]);
    // rows at or past the firmware's index limit are not given
    assert_eq!(core_rows(60, 8, &[0, 3, 4]), vec![60, 63]);
    // at most MAX_ROWS rows
    let many: Vec<u32> = (0..48).collect();
    assert_eq!(core_rows(0, 64, &many).len(), fw::MAX_ROWS as usize);
    assert!(core_rows(0, 4, &[]).is_empty());
}
