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
    // both buffers are named, and a missing one is an error
    let bufs = BTreeMap::from([("L3_kcache", (100, 10)), ("L3_kstep", (200, 2)), ("L7_kcache", (300, 10))]);
    let at = |n: &str| bufs.get(n).copied();
    assert_eq!(m.key_cache(3, at), Ok(KeyCache { rows: (100, 10), steps: Some((200, 2)) }));
    assert!(m.key_cache(7, at).unwrap_err().contains("L7_kstep"));
    m.kstep_name = None;
    assert_eq!(m.key_cache(7, at), Ok((300, 10).into()));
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

/// The NaN watchdog is given every accepted row of a lane, also past row 64 of a batched step and
/// past the core's 32 rows per request; the requests are split for the core (#362).
#[test]
fn the_watchdog_is_given_every_row_of_its_lane() {
    // the fifth lane of 16 rows of a batched step (row 64 on): the core list skipped it
    let rows: Vec<u32> = (0..16).collect();
    assert!(core_rows(64, 16, &rows).is_empty());
    assert_eq!(watchdog_rows(64, 16, &rows), (64..80).collect::<Vec<u64>>());
    // a lane of 48 accepted rows: more than one request holds
    let many: Vec<u32> = (0..48).collect();
    assert_eq!(watchdog_rows(100, 48, &many).len(), 48);
    // a row past the width ends the list, as for the other cores
    assert_eq!(watchdog_rows(16, 8, &[0, 8, 1]), vec![16]);
    // eight lanes of draft-k + 1 = 16 rows: 128 rows, all scanned
    let stride = 4096;
    let addr = 0x1001_6000_0040_0000u64;
    let mut all = Vec::new();
    for lane in 0..8 {
        let r = watchdog_rows(lane * 16, 16, &rows);
        let (parts, unscanned) = crate::nic::watchdog::scan_parts(addr, stride, stride, &r);
        assert_eq!(unscanned, 0);
        all.extend(parts.iter().flat_map(|p| p.rows.iter().map(move |&x| (p.addr - addr) / stride + u64::from(x))));
    }
    assert_eq!(all, (0..128).collect::<Vec<u64>>());
}

#[test]
fn a_batched_launch_binds_one_buffer_of_every_slots_tensor() {
    let names = vec!["L47_out".to_string(), "s0_L35_qb".to_string(), "s1_L35_qb".to_string()];
    let mut addr = BTreeMap::new();
    for (i, n) in names.iter().enumerate() {
        let base = 1000 * (i as u64 + 1);
        addr.insert(n.clone(), base);
        for slot in 1..tap_slots() {
            addr.insert(alt_name(n, slot), base + slot);
        }
    }
    for slot in 0..tap_slots() {
        // a pool that holds another launch's buffers is bound to this launch's, slot 0 included
        let mut pool = addr.clone();
        bind_slot(&names, &addr, (slot + 1) % tap_slots(), &mut pool);
        bind_slot(&names, &addr, slot, &mut pool);
        assert_eq!(pool["L47_out"], 1000 + slot);
        assert_eq!(pool["s0_L35_qb"], 2000 + slot);
        assert_eq!(pool["s1_L35_qb"], 3000 + slot);
    }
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

#[test]
fn slots_lie_one_after_the_other_where_the_step_packs_them() {
    assert_eq!(slot_row0s([16, 16, 8, 1]), vec![0, 16, 32, 40]);
    assert_eq!(slot_row0s([1, 1, 1]), vec![0, 1, 2]);
    assert!(slot_row0s([]).is_empty());
    // the packing of the batched steps ends where the last slot's rows end
    let ts = [9u64, 9, 5];
    let end = ts.iter().fold(0, |e, &t| v::ln_pack_end(e, t));
    let r0 = slot_row0s(ts);
    assert_eq!(r0[2] + ts[2], end);
}

#[test]
fn a_batched_step_reports_each_lane_its_own_rows() {
    // the rows a core is given for slot 1 of a step of slots of 8 and 4 rows
    let r0 = slot_row0s([8, 4]);
    assert_eq!(core_rows(r0[1], 4, &[0, 1, 2]), vec![8, 9, 10]);
    // a row past the slot's own is never given
    assert_eq!(core_rows(r0[1], 4, &[0, 4]), vec![8]);
}

#[test]
fn the_radar_context_keeps_every_token_at_its_own_position() {
    // a prompt of three tokens, then a step at its end: the token is appended
    let mut ctx = vec![10, 11, 12];
    ctx_step(&mut ctx, 3, &[13]);
    assert_eq!(ctx, [10, 11, 12, 13]);
    // the step at position 4 gave no readout; the one at 5 does not continue the tokens, which
    // stay as they were (before the fix its token went to position 4)
    ctx_step(&mut ctx, 5, &[15]);
    assert_eq!(ctx, [10, 11, 12, 13]);
    // a step right behind them continues them, its accepted rows in order
    ctx_step(&mut ctx, 4, &[14, 15, 16]);
    assert_eq!(ctx, [10, 11, 12, 13, 14, 15, 16]);
    // a step inside them (a final token read again) replaces them from its first row on
    ctx_step(&mut ctx, 6, &[26, 27]);
    assert_eq!(ctx, [10, 11, 12, 13, 14, 15, 26, 27]);
}

#[test]
fn a_chain_step_gives_a_readout_only_for_the_tokens_handed_over() {
    // a verify at position 10 read token 7 and emitted two drafts and the bonus (-1 ends them)
    let em = [21, 22, 23, -1];
    let all = chain_out(10, 7, &em, 4);
    assert_eq!(all.rows, [0, 1, 2]);
    assert_eq!(all.toks_in, [7, 21, 22]);
    assert_eq!(all.toks_out, [21, 22, 23]);
    assert_eq!((all.cursor, all.valid), (10, 13));
    // the budget (or an end-of-text token at 22) ended the reply after two tokens: the third
    // row gives no readout, and its keys are not counted
    let cut = chain_out(10, 7, &em, 2);
    assert_eq!(cut.rows, [0, 1]);
    assert_eq!(cut.toks_in, [7, 21]);
    assert_eq!(cut.toks_out, [21, 22]);
    assert_eq!(cut.valid, 12);
    // nothing handed over: no row
    assert!(chain_out(10, 7, &em, 0).rows.is_empty());
}

#[test]
fn a_lane_reports_what_it_handed_over_since_the_step() {
    let h = Handing { cursor: 40, tok: 5, had: 12 };
    // the lane took two of the step's three tokens (then its request ended)
    let out = h.out(14, &[8, 9, 10]).expect("two tokens handed over");
    assert_eq!(out.rows, [0, 1]);
    assert_eq!(out.toks_in, [5, 8]);
    assert_eq!(out.toks_out, [8, 9]);
    // a lane that handed nothing over (its breaker stopped it, or it had ended) gives no report
    assert_eq!(h.out(12, &[8, 9, 10]).map(|o| o.rows), None);
}

#[test]
fn rebind_moves_only_the_recipes_own_tensors() {
    let names = vec!["L31_qb".to_string(), "L39_R_out".to_string()];
    let mut addr = BTreeMap::new();
    for (n, a) in [("L31_qb", 10u64), ("L39_R_out", 20)] {
        addr.insert(n.to_string(), a);
        for s in 1..tap_slots() {
            addr.insert(alt_name(n, s), a + s);
        }
    }
    let mut map: BTreeMap<String, u64> = [("L31_qb".to_string(), 10u64), ("x".to_string(), 1)].into();
    rebind(&mut map, &names, &addr, 2);
    assert_eq!(map.get("L31_qb"), Some(&12));
    assert_eq!(map.get("x"), Some(&1));
    assert!(!map.contains_key("L39_R_out"));
    rebind(&mut map, &names, &addr, 0);
    assert_eq!(map.get("L31_qb"), Some(&10));
}

#[test]
fn first_media_is_the_first_image_or_video_token() {
    assert_eq!(first_media(&[1, 2, 9, 7, 9], 9, 7), 2);
    assert_eq!(first_media(&[1, 7, 9], 9, 7), 1);
    assert_eq!(first_media(&[1, 2], 9, 7), u64::MAX);
    assert_eq!(first_image(None, &[9]), u64::MAX);
}

// without taps a launch writes the tensors' own buffers, whatever its parity, in the first pair:
// nothing indexes a tap launch that was never prepared
#[test]
fn an_untapped_launch_is_slot_zero() {
    for parity in [0usize, 1] {
        for ahead in [false, true] {
            let l = launch_of(None, ahead, parity);
            assert_eq!((l.n, l.slot, l.second, l.ahead), (0, 0, false, ahead));
        }
    }
    let l = launch_turn_of(None, true);
    assert_eq!((l.n, l.slot, l.second), (0, 0, false));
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
