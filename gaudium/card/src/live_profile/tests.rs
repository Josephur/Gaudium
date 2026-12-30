//! Tests of the launch timeline and of the byte model of a launch.

use super::*;
use crate::json;
use crate::graph::DataType as SynDataType;

fn tiny_graph(t: u64, positions: u64) -> GraphBuilder {
    let mut gb = GraphBuilder::new("g_test");
    let table = gb.add_persistent_tensor("embed_table", SynDataType::Bf16, &[8, 100]);
    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[t]);
    let x0 = gb.add_persistent_tensor("x0", SynDataType::Bf16, &[8, t]);
    gb.op_gather_bf16("embed", table, ids, x0, 1);
    let w = gb.add_persistent_tensor("L0_W_k", SynDataType::Bf16, &[8, 16]);
    let k = gb.add_persistent_tensor("L0_k", SynDataType::Bf16, &[16, t]);
    gb.op_gemm("L0_k_gemm", x0, w, k, false, true);
    let cache = gb.add_persistent_tensor("L0_kcache", SynDataType::Bf16, &[16, positions, 1]);
    gb.add_node("gaudium_attn_prep", "L0_attn_prep", &[k], &[cache], &[]);
    let scratch = gb.add_intermediate("L0_tmp", SynDataType::Bf16, &[16, t]);
    gb.op_reshape("L0_rs", k, scratch);
    let lm = gb.add_persistent_tensor("W_lm", SynDataType::Bf16, &[16, 100]);
    let logits = gb.add_persistent_tensor("logits", SynDataType::Bf16, &[100, t]);
    gb.op_gemm("logits_gemm", k, lm, logits, false, true);
    gb
}

fn is_w(n: &str) -> bool {
    matches!(n, "embed_table" | "L0_W_k" | "W_lm")
}

#[test]
fn traffic_charges_nodes_by_kind_and_phase() {
    let t = 2u64;
    let gb = tiny_graph(t, 64);
    let tr = Traffic::from_graph(
        &gb,
        TrafficRules {
            rows: t,
            kv_positions: 64,
            experts_per_row: 0,
        },
        &is_w,
    );
    // reshape is not a node of the model
    assert_eq!(tr.nodes, 4);
    // gather reads only the rows it outputs (8 x T x 2 B), not the 1.6 kB table
    let gather_rd = (8 * t * 2) as f64;
    // weights: gathered rows + W_k (8 x 16 x 2) in verify, W_lm (16 x 100 x 2) in readout
    assert_eq!(
        tr.bytes[Phase::Verify as usize][Kind::Weight as usize],
        gather_rd + 256.0
    );
    assert_eq!(
        tr.bytes[Phase::Readout as usize][Kind::Weight as usize],
        3200.0
    );
    // a cache update writes the pass's rows: 16 x 64 x 2 B x T / 64
    assert_eq!(tr.by_kind(Kind::Kv as usize), (16 * 2 * t) as f64);
    assert_eq!(tr.by_kind(Kind::State as usize), 0.0);
    assert!((tr.total() - (tr.read + tr.written)).abs() < 1e-9);
    let sum: f64 = (0..4).map(|k| tr.by_kind(k)).sum();
    assert!((sum - tr.total()).abs() < 1e-9);
    // GEMM FLOPs = 2 x output elements x shared dimension
    assert_eq!(
        tr.flops[Phase::Verify as usize],
        2.0 * (16 * t) as f64 * 8.0
    );
    assert_eq!(
        tr.flops[Phase::Readout as usize],
        2.0 * (100 * t) as f64 * 16.0
    );
}

#[test]
fn name_rules_classify_phases_and_kinds() {
    assert_eq!(phase_of("L12_qk", "batch_gemm"), Phase::Verify);
    assert_eq!(phase_of("L_attn_prep", "gaudium_attn_prep"), Phase::Verify);
    assert_eq!(phase_of("logits_gemm", "gemm"), Phase::Readout);
    assert_eq!(phase_of("argmax", "argmax_fwd_bf16"), Phase::Readout);
    assert_eq!(phase_of("mtp_L0_gate_gemm", "gemm"), Phase::Draft);
    assert_eq!(phase_of("d3_qk", "batch_gemm"), Phase::Draft);
    assert_eq!(phase_of("copy_ids", "memcpy"), Phase::Other);
    // a batched lane step's slot nodes take the phase of their single-stream name
    assert_eq!(phase_of("s1_L12_qk", "batch_gemm"), Phase::Verify);
    assert_eq!(phase_of("s0_df_attn", "gemm"), Phase::Draft);
    assert_eq!(slot_local("s12_L0_kcache"), Some("L0_kcache"));
    assert_eq!(slot_local("samp_f"), None);
    assert_eq!(slot_local("s_x"), None);
    assert_eq!(slot_local("sa1_x"), None);
    assert_eq!(kind_of("L3_vcache", false), Kind::Kv);
    assert_eq!(kind_of("L3_kring", false), Kind::Kv);
    assert_eq!(kind_of("L3_S_out", false), Kind::State);
    assert_eq!(kind_of("L3_cs_ckpt", false), Kind::State);
    assert_eq!(kind_of("L3_W_up", true), Kind::Weight);
    assert_eq!(kind_of("L3_act", false), Kind::Act);
}

#[test]
fn timeline_block_reports_window_rates_and_prefill() {
    let gb = tiny_graph(1, 64);
    let tr = Arc::new(Traffic::from_graph(
        &gb,
        TrafficRules {
            rows: 1,
            kv_positions: 64,
            experts_per_row: 0,
        },
        &is_w,
    ));
    let mut tl = StepTimeline::default();
    let mut pf = Traffic::default();
    pf.add(&tr, 10.0);
    tl.prefill_launches(&pf, 10, 9.8, 9.6);
    tl.prefill_done(200.0);
    for i in 0..20u32 {
        tl.add(StepSample {
            t_s: 10.0 + f64::from(i) * 0.010,
            wall_ms: 10.0,
            dev_ms: 9.0,
            gap_ms: if i == 0 { None } else { Some(1.0) },
            enqueue_us: 50.0,
            launch_us: 40.0,
            wait_ms: 8.9,
            marked: true,
            parts: None,
            traffic: Some(Arc::clone(&tr)),
        });
    }
    let v = json::parse_json(tl.block(10.2, "decode")).expect("valid profile JSON");
    let f = |k: &str| v.get(k).and_then(|x| x.as_f64()).unwrap();
    assert_eq!(v.get("window_steps").and_then(|x| x.as_u64()), Some(20));
    assert!((f("step_ms") - 10.0).abs() < 1e-6);
    assert!((f("dev_ms") - 9.0).abs() < 1e-6);
    assert!((f("busy_pct") - 90.0).abs() < 1e-6);
    assert!((f("idle_pct") - 10.0).abs() < 1e-6);
    assert!((f("gap_ms_mean") - 1.0).abs() < 1e-6);
    let hbm = v.get("hbm").unwrap();
    let gbps = hbm.get("gbps").and_then(|x| x.as_f64()).unwrap();
    // bytes per step / 10 ms wall, in GB/s (1 decimal in the record)
    assert!((gbps - tr.total() / 0.010 / 1e9).abs() < 0.06);
    let split = v.get("split_ms").unwrap();
    let s: f64 = PHASE_NAMES
        .iter()
        .map(|p| split.get(p).and_then(|x| x.as_f64()).unwrap())
        .sum();
    assert!((s - 9.0).abs() < 0.01, "split sums to dev_ms, got {s}");
    let p = v.get("prefill").unwrap();
    assert_eq!(p.get("launches").and_then(|x| x.as_u64()), Some(10));
    assert!((p.get("ms").and_then(|x| x.as_f64()).unwrap() - 200.0).abs() < 1e-6);
    assert!(v.get("timing_basis").and_then(|x| x.as_str()).is_some());
}

#[test]
fn unmarked_launches_report_step_time_and_flow_but_no_device_timing() {
    let gb = tiny_graph(1, 64);
    let tr = Arc::new(Traffic::from_graph(
        &gb,
        TrafficRules {
            rows: 1,
            kv_positions: 64,
            experts_per_row: 0,
        },
        &is_w,
    ));
    let mut tl = StepTimeline::default();
    for i in 0..10u32 {
        tl.add(StepSample {
            t_s: 5.0 + f64::from(i) * 0.030,
            wall_ms: 30.0,
            dev_ms: 0.0,
            gap_ms: None,
            enqueue_us: 0.0,
            launch_us: 0.0,
            wait_ms: 0.0,
            marked: false,
            parts: None,
            traffic: Some(Arc::clone(&tr)),
        });
    }
    let v = json::parse_json(tl.block(5.3, "decode")).expect("valid profile JSON");
    assert!((v.get("step_ms").and_then(|x| x.as_f64()).unwrap() - 30.0).abs() < 1e-6);
    for absent in [
        "dev_ms",
        "busy_pct",
        "idle_pct",
        "gap_ms_mean",
        "gap_hist",
        "host",
    ] {
        assert!(v.get(absent).is_none(), "{absent} was not measured");
    }
    let hbm = v.get("hbm").unwrap();
    assert!(hbm.get("gbps_busy").is_none());
    let gbps = hbm.get("gbps").and_then(|x| x.as_f64()).unwrap();
    assert!((gbps - tr.total() / 0.030 / 1e9).abs() < 0.06);
    let split = v.get("split_ms").unwrap();
    let s: f64 = PHASE_NAMES
        .iter()
        .map(|p| split.get(p).and_then(|x| x.as_f64()).unwrap())
        .sum();
    assert!((s - 30.0).abs() < 0.01, "split sums to step_ms, got {s}");
    assert!(v
        .get("split_basis")
        .and_then(|x| x.as_str())
        .unwrap()
        .starts_with("step_ms"));
}

#[test]
fn checkpoint_rings_are_charged_one_slot_per_row() {
    let mut gb = GraphBuilder::new("g_ckpt");
    let x = gb.add_persistent_tensor("L0_x", SynDataType::Bf16, &[8, 4]);
    let s_in = gb.add_persistent_tensor("L0_S_in", SynDataType::Float, &[8, 8, 16]);
    let ck = gb.add_persistent_tensor("L0_S_ckpt", SynDataType::Float, &[8, 8, 16]);
    gb.add_node("gaudium_gdn_f32", "L0_gdn", &[x, s_in], &[ck], &[]);
    let tr = Traffic::from_graph(
        &gb,
        TrafficRules {
            rows: 4,
            kv_positions: 64,
            experts_per_row: 0,
        },
        &|_| false,
    );
    let slot = (8 * 8 * 4) as f64;
    // one slot read, four of sixteen slots written
    assert_eq!(tr.by_kind(Kind::State as usize), slot + 4.0 * slot);
}

#[test]
fn routed_expert_stacks_are_charged_for_the_selected_experts() {
    let mut gb = GraphBuilder::new("g_moe");
    let st = gb.add_persistent_tensor("L0_EW3", SynDataType::Bf16, &[4, 8, 16]);
    let part = gb.add_intermediate("L0_EW3_p0", SynDataType::Bf16, &[4, 8, 16]);
    gb.add_node("split", "L0_EW3_split", &[st], &[part], &[]);
    let rules = |rows, experts_per_row| TrafficRules {
        rows,
        kv_positions: 64,
        experts_per_row,
    };
    let full = (4 * 8 * 16 * 2) as f64;
    let w =
        |r: TrafficRules| Traffic::from_graph(&gb, r, &|_| true).by_kind(Kind::Weight as usize);
    assert_eq!(w(rules(1, 0)), full);
    assert_eq!(w(rules(1, 4)), full / 4.0, "4 of 16 experts for one row");
    // 8 rows x 4 of 16: 1 - (3/4)^8 of the stack expected, never more than the stack
    let eight = w(rules(8, 4));
    assert!((eight / full - (1.0 - 0.75f64.powi(8))).abs() < 1e-9, "{eight}");
    assert!(w(rules(64, 4)) <= full);
    // the expected share grows with the rows, stays within rows x per-row, and reaches 1
    // only when a row selects them all
    let mut prev = 0.0;
    for rows in [1.0, 2.0, 7.0, 64.0, 2048.0] {
        let s = expected_expert_share(rows, 8.0, 256.0);
        assert!(s > prev && s <= (rows * 8.0 / 256.0).min(1.0) + 1e-12, "{rows}: {s}");
        prev = s;
    }
    assert_eq!(expected_expert_share(3.0, 16.0, 16.0), 1.0);
}

#[test]
fn a_custom_gather_reads_only_the_cache_rows_it_copies() {
    let mut gb = GraphBuilder::new("g_gather");
    // a 64-chunk cache, of which the kernel gathers 2 x 128 positions per row for 4 rows
    let k = gb.add_persistent_tensor("L_kcache", SynDataType::Bf16, &[256, 4096, 64]);
    let v = gb.add_persistent_tensor("L_vcache", SynDataType::Bf16, &[256, 4096, 64]);
    let sel = gb.add_persistent_tensor("L_qbm", SynDataType::Int32, &[64, 4]);
    let kg = gb.add_intermediate("L_kg", SynDataType::Bf16, &[256, 256, 4]);
    let vg = gb.add_intermediate("L_vg", SynDataType::Bf16, &[256, 256, 4]);
    gb.add_node("gaudium_qsa_gather", "L_qsa_gather", &[k, v, sel], &[kg, vg], &[]);
    let r = TrafficRules {
        rows: 4,
        kv_positions: 4096 * 64,
        experts_per_row: 0,
    };
    let tr = Traffic::from_graph(&gb, r, &|_| false);
    assert_eq!(tr.by_kind(Kind::Kv as usize), 2.0 * (256 * 256 * 4 * 2) as f64);
    // a cache smaller than the gather's output is charged at its own size
    let mut small = GraphBuilder::new("g_gather_small");
    let k = small.add_persistent_tensor("L_kcache", SynDataType::Bf16, &[256, 64, 1]);
    let kg = small.add_intermediate("L_kg", SynDataType::Bf16, &[256, 256, 4]);
    small.add_node("gaudium_qsa_gather", "L_qsa_gather", &[k], &[kg], &[]);
    let tr = Traffic::from_graph(&small, r, &|_| false);
    assert_eq!(tr.by_kind(Kind::Kv as usize), (256 * 64 * 2) as f64);
}

fn kind_traffic(w: f64, kv: f64) -> Traffic {
    let mut tr = Traffic::default();
    tr.bytes[Phase::Verify as usize][Kind::Weight as usize] = w;
    tr.bytes[Phase::Verify as usize][Kind::Kv as usize] = kv;
    tr.read = w + kv;
    tr
}

#[test]
fn prefill_entry_reports_a_one_second_window_and_the_running_average_by_kind() {
    let mut tl = StepTimeline::default();
    // request at t = 10 s; tiles of 60 GB weights + 2 GB KV every 50 ms from 10.1 s
    let tile = kind_traffic(60e9, 2e9);
    let mut t = 10.1;
    for _ in 0..40 {
        tl.prefill_launches(&tile, 43, t, 10.0);
        t += 0.05;
    }
    let now = t - 0.05;
    tl.prefill_running((now - 10.0) * 1e3);
    let v = json::parse_json(tl.block(now, "prefill")).unwrap();
    let p = v.get("prefill").unwrap();
    let f = |o: &json::JsonValue, k: &str| o.get(k).and_then(|x| x.as_f64()).unwrap();
    // the running average includes the first 100 ms before the first tile
    let avg = 40.0 * 62.0 / (now - 10.0);
    assert!((f(p, "gbps") - avg).abs() < 0.1, "{} vs {avg}", f(p, "gbps"));
    let kinds: f64 = KIND_NAMES.iter().map(|k| f(p, &format!("{k}_gbps"))).sum();
    assert!((kinds - f(p, "gbps")).abs() < 0.3);
    // the window: the tiles of about the last second, at 62 GB / 50 ms
    let h = p.get("hbm").unwrap();
    assert!((f(h, "gbps") - 1240.0).abs() < 0.1, "{}", f(h, "gbps"));
    assert!((f(h, "weights_gbps") - 1200.0).abs() < 0.1);
    assert!((f(h, "kv_gbps") - 40.0).abs() < 0.1);
    assert_eq!(f(h, "state_gbps"), 0.0);
    let w = f(h, "window_ms");
    assert!((1000.0..1100.0).contains(&w), "window {w} ms");
    assert_eq!(f(h, "peak_gbps"), HBM_PEAK_GBPS);
    // a tile longer than the window: the rate is that tile's alone
    let mut slow = StepTimeline::default();
    slow.prefill_launches(&tile, 43, 3.0, 0.0);
    slow.prefill_launches(&kind_traffic(30e9, 0.0), 43, 13.0, 0.0);
    slow.prefill_running(13e3);
    let v = json::parse_json(slow.block(13.0, "prefill")).unwrap();
    let h = v.get("prefill").unwrap().get("hbm").unwrap();
    assert!((f(h, "gbps") - 3.0).abs() < 1e-9);
    assert!((f(h, "window_ms") - 10_000.0).abs() < 1e-6);
    assert_eq!(f(h, "tiles"), 1.0);
}

#[test]
fn a_table_indexed_by_a_custom_kernel_is_capped_and_a_gemm_streams_it() {
    let mut gb = GraphBuilder::new("g_tab");
    // 5120 x 16384 BF16 = 160 MiB
    let w = gb.add_persistent_tensor("W_lm", SynDataType::Bf16, &[5120, 16384]);
    let x = gb.add_persistent_tensor("blk_x", SynDataType::Bf16, &[5120, 1]);
    let cand = gb.add_persistent_tensor("blk_cand", SynDataType::Int32, &[16, 1]);
    gb.add_node("gaudium_ds_base", "blk_base_k", &[x, w], &[cand], &[]);
    let r = TrafficRules {
        rows: 1,
        kv_positions: 64,
        experts_per_row: 0,
    };
    let tr = Traffic::from_graph(&gb, r, &|n| n == "W_lm");
    assert_eq!(tr.by_kind(Kind::Weight as usize), 16.0 * 1024.0 * 1024.0);
    let y = gb.add_persistent_tensor("blk_logits", SynDataType::Bf16, &[16384, 1]);
    gb.op_gemm("blk_logits_gemm", x, w, y, false, true);
    let tr2 = Traffic::from_graph(&gb, r, &|n| n == "W_lm");
    let full = (5120u64 * 16384 * 2) as f64;
    assert_eq!(
        tr2.by_kind(Kind::Weight as usize),
        16.0 * 1024.0 * 1024.0 + full
    );
}

#[test]
fn drafter_nodes_count_as_drafts() {
    for n in [
        "ctx_f_gemm",
        "blk_walk",
        "D3_qk",
        "df_ids",
        "next_ids",
        "ds_cb",
        "M_qg_gemm",
    ] {
        assert_eq!(phase_of(n, "gemm"), Phase::Draft, "{n}");
    }
    assert_eq!(phase_of("blk_logits_gemm", "gemm"), Phase::Readout);
    assert_eq!(phase_of("accept", "gaudium_accept_t"), Phase::Other);
}

#[test]
fn timeline_without_traffic_keeps_timing_and_omits_the_byte_model() {
    let mut tl = StepTimeline::default();
    for i in 0..3u32 {
        tl.add(StepSample {
            t_s: f64::from(i) * 0.02,
            wall_ms: 20.0,
            dev_ms: 19.0,
            gap_ms: Some(0.5),
            enqueue_us: 30.0,
            launch_us: 30.0,
            wait_ms: 18.9,
            marked: true,
            parts: None,
            traffic: None,
        });
    }
    let v = json::parse_json(tl.block(1.0, "decode")).unwrap();
    assert!(v.get("busy_pct").is_some());
    assert!(v.get("hbm").is_none());
    assert!(v.get("split_ms").is_none());
    assert!(v.get("prefill").is_none());
}

fn at(t_s: f64, wall_ms: f64, parts: Option<[f64; 4]>) -> StepSample {
    StepSample { t_s, wall_ms, dev_ms: 0.0, gap_ms: None, enqueue_us: 0.0, launch_us: 0.0, wait_ms: 0.0, marked: false, parts, traffic: None }
}

#[test]
fn a_step_is_split_by_what_its_thread_marked() {
    let ms = Duration::from_millis;
    let nap = std::thread::sleep;
    part(Phase::Verify);
    assert_eq!(end_step(), None, "marks before the first token are no step's");
    begin_steps();
    assert_eq!(end_step(), None, "nothing was marked");
    part(Phase::Verify);
    nap(ms(4));
    // a millisecond of that submission was the drafter's
    split(Phase::Verify, Phase::Draft, ms(1));
    assert_eq!(during(Phase::Readout, || { nap(ms(2)); 7 }), 7);
    part(Phase::Other);
    let [verify, drafts, readout, other] = end_step().unwrap();
    assert!(verify >= 3.0 && drafts == 1.0 && readout >= 2.0 && other >= 0.0, "{verify} {drafts} {readout} {other}");
    assert_eq!(end_step(), None, "the next step begins with nothing");
    // never more than there was
    part(Phase::Draft);
    part(Phase::Other);
    split(Phase::Draft, Phase::Other, ms(60_000));
    assert_eq!(end_step().unwrap()[Phase::Draft as usize], 0.0);
}

#[test]
fn a_card_that_counts_replaces_the_model_and_its_split() {
    let mut tl = StepTimeline::default();
    tl.counting(None);
    let f = |v: &json::JsonValue, k: &str| v.get(k).and_then(|x| x.as_f64());
    let count = |secs, read, written, steps, tiles| Counted { secs, read, written, steps, tiles };
    // the prompt: two windows, of which the entry shows the newest beside all of them
    tl.counted(false, count(1.0, 90e9, 10e9, 0, 8));
    tl.counted(false, count(0.5, 40e9, 10e9, 0, 4));
    tl.prefill_done(1500.0);
    let v = json::parse_json(tl.block(1.5, "decode")).unwrap();
    let p = v.get("prefill").unwrap();
    assert_eq!((f(p, "gb"), f(p, "gbps"), f(p, "launches")), (Some(150.0), Some(100.0), Some(12.0)));
    assert_eq!(f(p.get("hbm").unwrap(), "gbps"), Some(100.0));
    assert!(["hbm", "step_ms", "hbm_why"].iter().all(|k| v.get(k).is_none()), "no step ended yet");
    // the reply: steps of 10 ms, half of them the model's
    for i in 1..=100u32 {
        tl.add(at(1.5 + f64::from(i) * 0.01, 10.0, Some([5.0, 2.0, 1.0, 2.0])));
    }
    let v = json::parse_json(tl.block(2.5, "decode")).unwrap();
    assert_eq!((f(&v, "step_ms"), v.get("hbm_why").and_then(|x| x.as_str())), (Some(10.0), Some(NOT_YET)));
    tl.counted(true, count(0.1, 9e9, 1e9, 10, 0));
    tl.counted(true, count(0.9, 162e9, 18e9, 90, 0));
    let v = json::parse_json(tl.block(2.5, "decode")).unwrap();
    let hbm = v.get("hbm").unwrap();
    assert_eq!((f(hbm, "gbps"), f(hbm, "read_gbps"), f(hbm, "gb_per_step")), (Some(200.0), Some(180.0), Some(2.0)));
    assert_eq!(v.get("hbm_basis").and_then(|x| x.as_str()), Some(COUNTED));
    assert!(v.get("hbm_why").is_none());
    assert_eq!((f(&v, "dev_ms"), f(&v, "busy_pct")), (Some(7.0), Some(70.0)));
    let split = v.get("split_ms").unwrap();
    assert_eq!(PHASE_NAMES.map(|p| f(split, p).unwrap()), [5.0, 2.0, 1.0, 2.0]);
    assert!(v.get("split_basis").and_then(|x| x.as_str()).unwrap().starts_with("host clock"));
    // an ended request shows all of its reply
    tl.add(at(2.52, 20.0, Some([15.0, 2.0, 1.0, 2.0])));
    tl.finish();
    let v = json::parse_json(tl.block(2.52, "decode")).unwrap();
    assert_eq!(f(v.get("hbm").unwrap(), "gbps"), Some(190.0));
    assert_eq!(v.get("window_steps").and_then(|x| x.as_u64()), Some(101));
    // a lane read prompt rows meanwhile: the window does not say what a step moves
    tl.reset();
    assert!(tl.counts());
    tl.add(at(1.0, 10.0, None));
    tl.counted(true, count(1.0, 1e9, 1e9, 50, 1));
    let v = json::parse_json(tl.block(1.0, "decode")).unwrap();
    assert_eq!(v.get("hbm").unwrap().get("gb_per_step"), Some(&json::JsonValue::Null));
    assert!(v.get("split_ms").is_none() && v.get("busy_pct").is_none(), "that engine marks nothing");
}

#[test]
fn the_cards_of_one_model_are_added() {
    let f = |v: &json::JsonValue, k: &str| v.get(k).and_then(|x| x.as_f64());
    let count = |secs, read, steps, tiles| Counted { secs, read, written: 0.0, steps, tiles };
    let mut tl = StepTimeline::default();
    (0..2).for_each(|c| tl.counting_on(c, None));
    tl.reset();
    tl.counted_on(0, false, count(1.0, 10e9, 0, 4));
    tl.counted_on(1, false, count(2.0, 40e9, 0, 4));
    tl.prefill_done(2000.0);
    let v = json::parse_json(tl.block(1.0, "decode")).unwrap();
    let p = v.get("prefill").unwrap();
    assert_eq!((f(p, "gb"), f(p, "gbps"), f(p, "launches")), (Some(50.0), Some(30.0), Some(4.0)));
    tl.add(at(1.0, 10.0, None));
    // one card alone is not the model's traffic
    tl.counted_on(1, true, count(1.0, 300e9, 100, 0));
    let v = json::parse_json(tl.block(1.0, "decode")).unwrap();
    assert!(v.get("hbm").is_none());
    assert_eq!(v.get("hbm_why").and_then(|x| x.as_str()), Some(NOT_YET));
    // windows of different length: rates and bytes per step are added
    tl.counted_on(0, true, count(0.5, 50e9, 50, 0));
    let v = json::parse_json(tl.block(1.0, "decode")).unwrap();
    let hbm = v.get("hbm").unwrap();
    assert_eq!((f(hbm, "gbps"), f(hbm, "gb_per_step"), f(hbm, "cards")), (Some(400.0), Some(4.0), Some(2.0)));
    assert_eq!((f(hbm, "peak_gbps"), hbm.get("card_gbps").and_then(|x| x.as_array()).map(|a| a.len())), (Some(4900.0), Some(2)));
    // a card that stops counting is named, and stays named for the next request
    tl.counting_on(1, Some("no"));
    tl.reset();
    tl.add(at(1.0, 10.0, None));
    tl.counted_on(0, true, count(0.5, 50e9, 50, 0));
    let v = json::parse_json(tl.block(1.0, "decode")).unwrap();
    assert_eq!((v.get("hbm").is_none(), v.get("hbm_why").and_then(|x| x.as_str())), (true, Some("card 1: no")));
}

#[test]
fn a_card_that_does_not_count_says_why() {
    let mut tl = StepTimeline::default();
    tl.counting(Some("the \"driver\" does not"));
    tl.reset();
    tl.add(at(1.0, 10.0, None));
    tl.prefill_done(5.0);
    let v = json::parse_json(tl.block(1.0, "decode")).unwrap();
    assert_eq!(v.get("hbm_why").and_then(|x| x.as_str()), Some("the \"driver\" does not"));
    assert!(v.get("hbm").is_none() && v.get("prefill").is_none());
    assert_eq!(v.get("step_ms").and_then(|x| x.as_f64()), Some(10.0));
}
