//! Tests of the verify steps' graphs.

use super::*;

fn qwen38_27b_spec() -> ModelSpec {
    let cfg = r#"{
          "architectures": ["Qwen3_5ForConditionalGeneration"],
          "model_type": "qwen3_5",
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
          }
        }"#;
    ModelSpec::from_config_json(cfg).unwrap()
}

fn qwen3_8b_spec() -> ModelSpec {
    let cfg = r#"{
          "model_type": "qwen3",
          "hidden_size": 4096,
          "intermediate_size": 12288,
          "num_hidden_layers": 36,
          "num_attention_heads": 32,
          "num_key_value_heads": 8,
          "head_dim": 128,
          "vocab_size": 151936,
          "rms_norm_eps": 1e-6,
          "rope_theta": 1000000.0,
          "tie_word_embeddings": false
        }"#;
    ModelSpec::from_config_json(cfg).unwrap()
}

/// [host picks] A toy vocabulary for the host-pick tests: the 128 single bytes, then an end
/// token (`HP_END`).
const HP_END: i32 = 128;

fn hp_params(schema: &str, temperature: f32) -> Qwen3GenParams {
    use crate::grammar::vocab::{Kind, TokenTable};
    let mut bytes: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
    let mut kinds = vec![Kind::Text; bytes.len()];
    bytes.push(Vec::new());
    kinds.push(Kind::End);
    let table = std::sync::Arc::new(TokenTable::new(bytes, kinds));
    let g = crate::grammar::build::schema_doc(&crate::json::parse_json(schema).unwrap()).unwrap();
    let start = g.start().unwrap();
    let plan = crate::grammar::constraint::Plan::new(g, table, None, start, "test".into());
    let mut p = Qwen3GenParams {
        grammar: Some(std::sync::Arc::new(plan)),
        temperature,
        seed: 5,
        ..Default::default()
    };
    p.penalties.vocab = (HP_END + 1) as u64;
    p
}

/// The scripted target: the logits row at sequence index `pos` (it depends on the index
/// only, as the target's would on an agreed prefix). Its argmax is `want[pos]` (a byte the
/// grammar may refuse); every byte has a distinct lower score, so a mask leaves one best.
fn hp_row(want: &[i32], pos: u64) -> Vec<u16> {
    let top = want.get(pos as usize).copied().unwrap_or(HP_END);
    (0..=HP_END)
        .map(|t| {
            // (the end token is every row's second choice: a refused top ends the reply
            // where the grammar lets it end)
            let v = if t == top {
                12.0
            } else if t == HP_END {
                11.0
            } else {
                (t % 37) as f32 * 0.25 - (t / 37) as f32
            };
            crate::fp8::f32_to_bf16_rne(v)
        })
        .collect()
}

/// The `K = 0` stream of a host-picked request: one row at a time, each picked by the shared
/// per-position pick, until the end token or `n` tokens.
fn hp_k0(params: &Qwen3GenParams, want: &[i32], start: u64, n: usize) -> Vec<i32> {
    let mut r = super::super::direct::Readout::new(params, start as usize, (HP_END + 1) as u64);
    let mut rep = crate::engine::GenReport::default();
    let mut out = Vec::new();
    for i in 0..n as u64 {
        let mut row = hp_row(want, start + i);
        let tok = r.pick(&mut rep, i as usize, (start + i) as u32, 0, &mut row).unwrap().token;
        out.push(tok);
        if tok == HP_END {
            break;
        }
    }
    out
}

/// [host picks] A grammar that refuses the token the target wants: the host picks the best one it
/// admits, and the request ends with the document, greedy and sampled.
#[test]
fn host_picks_take_the_best_token_the_grammar_admits() {
    // the target wants `"abXd"` then text; the grammar admits only `"ab` + c or d + `"`
    let mut want = vec![b' ' as i32; 10];
    for (i, b) in b"\"abXd\"zz".iter().enumerate() {
        want[i] = *b as i32;
    }
    for temperature in [0.0, 0.7] {
        let params = hp_params(r#"{"enum":["abc","abd"]}"#, temperature);
        let k0 = hp_k0(&params, &want, 0, 16);
        assert_eq!(*k0.last().unwrap(), HP_END, "{k0:?}");
    }
    // greedy: `X` is refused, its best admitted byte is the grammar's `c` or `d`
    let k0 = hp_k0(&hp_params(r#"{"enum":["abc","abd"]}"#, 0.0), &want, 0, 16);
    assert_eq!(&k0[..3], &[b'"' as i32, b'a' as i32, b'b' as i32]);
    assert!([b'c' as i32, b'd' as i32].contains(&k0[3]));
}

/// [host picks] A target that pads its JSON with whitespace: the host's picks hold it to the
/// grammar's whitespace bound, and the request ends with the document.
#[test]
fn host_picks_hold_whitespace_padding_to_the_grammars_bound() {
    let mut want = vec![b' ' as i32; 48];
    want[0] = b'{' as i32;
    want[1] = b'\n' as i32;
    let schema = r#"{"type":"object","properties":{"a":{"type":"integer","maximum":9}},"required":["a"]}"#;
    let params = hp_params(schema, 0.0);
    let k0 = hp_k0(&params, &want, 0, 48);
    assert_eq!(*k0.last().unwrap(), HP_END, "{k0:?}");
    // one container open: a newline and 2 * WS_INDENT bytes of indentation, no more
    let pad = 2 * crate::grammar::WS_INDENT as usize;
    assert!(k0[2..2 + pad].iter().all(|&t| t == b' ' as i32), "{k0:?}");
    assert_ne!(k0[2 + pad], b' ' as i32, "{k0:?}");
    // and every later run is one space at most
    assert!(!k0[2 + pad..].windows(2).any(|w| w == [b' ' as i32; 2]), "{k0:?}");
}

#[test]
fn hybrid_step_graph_has_rings_checkpoints_and_accept() {
    let spec = qwen38_27b_spec();
    let elfs = vec![("GAUDIUM_ACCEPTT_ELF".to_string(), "00".to_string())];
    let gb = build_spec_step_graph(&spec, 4096, 1, 16, 16, None, &elfs);
    let specs = gb.persistent_tensor_specs();
    let dims = |n: &str| specs.iter().find(|t| t.0 == n).map(|t| t.2.clone());
    assert_eq!(dims("L0_S_in"), Some(vec![64, 256, 48, 16]));
    assert_eq!(dims("L0_S_ckpt"), Some(vec![64, 256, 48, 16]));
    assert_eq!(dims("L0_cs_in"), Some(vec![10240, 3, 16]));
    assert_eq!(dims("L0_cs_ckpt"), Some(vec![10240, 3, 16]));
    assert_eq!(dims("tokens"), Some(vec![1, 16]));
    assert_eq!(dims("emitted"), Some(vec![16]));
    assert_eq!(dims("a_in"), Some(vec![1]));
    assert_eq!(
        specs.iter().filter(|t| t.0.ends_with("_S_ckpt")).count(),
        48
    );
    // a narrower step of the same family reads the same rings (same slot count)
    let gb8 = build_spec_step_graph(&spec, 4096, 1, 8, 16, None, &elfs);
    let specs8 = gb8.persistent_tensor_specs();
    let d8 = |n: &str| specs8.iter().find(|t| t.0 == n).map(|t| t.2.clone());
    assert_eq!(d8("L0_S_in"), Some(vec![64, 256, 48, 16]));
    assert_eq!(d8("L0_S_ckpt"), Some(vec![64, 256, 48, 8]));
    assert_ne!(gb.fingerprint("x"), gb8.fingerprint("x"));
    assert_eq!(
        gb.fingerprint("x"),
        build_spec_step_graph(&spec, 4096, 1, 16, 16, None, &elfs).fingerprint("x")
    );
}

#[test]
fn attention_only_step_graph_has_no_state_slot() {
    let spec = qwen3_8b_spec();
    let gb = build_spec_step_graph(&spec, 8192, 2, 8, 8, None, &[]);
    let specs = gb.persistent_tensor_specs();
    assert!(!specs.iter().any(|t| t.0 == "a_in"));
    assert!(specs.iter().any(|t| t.0 == "a_out"));
    let kc = specs.iter().find(|t| t.0 == "L0_kcache").unwrap();
    assert_eq!(kc.2, vec![128, 4096, 16]);
}

#[test]
fn width_policy_prefers_wide_when_drafts_hold_and_narrow_when_they_miss() {
    let mut p = WidthPolicy::new(&[7, 15]);
    // every width is timed on the card before the policy compares them, widest first
    for _ in 0..WidthPolicy::MIN_TIMED {
        assert_eq!(p.choose(4096), 15);
        p.observe(15, 15, 32.2);
    }
    for _ in 0..WidthPolicy::MIN_TIMED {
        assert_eq!(p.choose(4096), 7);
        p.observe(7, 7, 30.2);
    }
    // drafts that hold deep: the wide step wins
    for _ in 0..40 {
        p.observe(15, 15, 32.2);
    }
    assert_eq!(p.choose(4096), 15);
    // drafts that break after one token: the narrow step wins, and keeps winning while the
    // narrow steps confirm it (untested depths fall back to the pooled rate, not to a prior)
    for _ in 0..80 {
        p.observe(15, 1, 32.2);
    }
    assert_eq!(p.choose(4096), 7);
    for _ in 0..80 {
        p.observe(7, 1, 30.2);
    }
    assert_eq!(p.choose(4096), 7);
    // fully accepted narrow steps make the wide one worth it again
    for _ in 0..80 {
        p.observe(7, 7, 30.2);
    }
    assert_eq!(p.choose(4096), 15);
    // near the end of the context only widths that fit are offered
    assert_eq!(p.choose(8), 7);
    assert_eq!(p.choose(3), 0);
}

#[test]
fn a_width_whose_first_launch_loads_its_recipe_is_not_priced_out() {
    // every width's first launch loads its recipe (60 ms); the wide step is the best one
    let ms = |k: u64| 10.0 + 0.5 * k as f64;
    let mut p = WidthPolicy::new(&[3, 5, 7]);
    let mut cold = std::collections::BTreeSet::new();
    let mut last = 0;
    for _ in 0..12 {
        last = p.choose(64);
        p.observe(last, last as usize, if cold.insert(last) { 60.0 } else { ms(last) });
    }
    assert_eq!(last, 7);
}

#[test]
fn a_width_timed_at_another_context_is_timed_again() {
    // timed at a long context, where a row is dear
    let mut p = WidthPolicy::new(&[3, 7]);
    for _ in 0..40 {
        let k = p.choose(64);
        p.observe(k, 2, if k == 7 { 80.0 } else { 30.0 });
    }
    // the next request runs at a short one, and its drafts hold
    let mut p = WidthPolicy::with_cost(&[3, 7], p.into_cost());
    let mut ks = Vec::new();
    for _ in 0..600 {
        let k = p.choose(64);
        p.observe(k, k as usize, if k == 7 { 14.0 } else { 12.0 });
        ks.push(k);
    }
    // and the best width is left only to time the other one
    let probes = ks[300..].iter().filter(|&&k| k != 7).count();
    assert!(probes <= 3, "{probes}");
}

#[test]
fn the_padded_rows_of_a_tap_buffer() {
    use crate::decisions::{dt_pad_bytes, dt_pad_from};
    // 46 rows that the routed-experts recipe ran as 64, 2048 features of two bytes
    assert_eq!(dt_pad_from(46, 64, 4096), 46 * 4096);
    assert_eq!(dt_pad_bytes(46, 64, 4096), 18 * 4096);
    // nothing past the tile's own rows: nothing to zero
    assert_eq!(dt_pad_bytes(256, 256, 4096), 0);
}

#[test]
fn wide_steps_run_while_their_rows_times_chunks_stay_in_the_area() {
    use crate::decisions::{ds_area_chunks, ds_step_in_area, ds_verify_area};
    // 12 rows at the full context of 64 chunks (262144 tokens)
    let area = ds_verify_area(12, 64);
    assert_eq!(ds_area_chunks(32, area, 64), 24);
    assert_eq!(ds_area_chunks(16, area, 64), 48);
    assert_eq!(ds_area_chunks(12, area, 64), 64);
    assert_eq!(ds_area_chunks(8, area, 64), 64);
    assert_eq!(ds_area_chunks(1, area, 64), 64);
    assert!(ds_step_in_area(32, 24, area) && !ds_step_in_area(32, 25, area));
    assert!(ds_step_in_area(16, 48, area) && !ds_step_in_area(16, 49, area));
    // without a limit (the widest step's own area) every width runs everywhere
    let full = ds_verify_area(32, 64);
    for t in [1, 8, 16, 32] {
        assert_eq!(ds_area_chunks(t, full, 64), 64);
    }
    // a context too short for a width at all
    assert_eq!(ds_area_chunks(32, ds_verify_area(12, 2), 2), 0);
}

#[test]
fn a_step_with_a_history_leaves_one_position_of_the_context_free() {
    use crate::decisions::ds_step_room;
    // without lookup rows a step may end at the context's last position
    assert_eq!((ds_step_room(32, false), ds_step_room(1, false), ds_step_room(0, false)), (32, 1, 0));
    // with them the history takes one more element than the step has rows
    assert_eq!((ds_step_room(32, true), ds_step_room(1, true), ds_step_room(0, true)), (31, 0, 0));
}

#[test]
fn a_listed_step_has_an_id_for_every_row() {
    use crate::decisions::ds_width_in_step;
    // a block of 16 rows alone, and with 16 lookup rows after it
    assert!(ds_width_in_step(16, 16, 0) && !ds_width_in_step(17, 16, 0));
    assert!(ds_width_in_step(32, 16, 16) && !ds_width_in_step(33, 16, 16));
    assert!(ds_width_in_step(8, 16, 0));
}

#[test]
fn width_policy_times_each_width_once_per_engine_and_counts_launches_in_flight() {
    // launches still in flight count towards a width's timing
    let mut p = WidthPolicy::new(&[7, 15]);
    assert_eq!(p.choose_with_pending(4096, &[]), 15);
    assert_eq!(p.choose_with_pending(4096, &[15, 15]), 15);
    assert_eq!(p.choose_with_pending(4096, &[15, 15, 15]), 7);
    p.observe(15, 15, 20.9);
    assert_eq!(p.choose_with_pending(4096, &[15, 15]), 7);
    for _ in 0..2 {
        p.observe(15, 15, 20.9);
    }
    for _ in 0..WidthPolicy::MIN_TIMED {
        p.observe(7, 7, 18.8);
    }
    // the next request starts from the measured times: no width is launched just to be timed,
    // and with no acceptance seen yet the narrow step is the better bet at these costs
    let mut q = WidthPolicy::with_cost(&[7, 15], p.into_cost());
    assert_eq!(q.choose(4096), 7);
    // drafts that hold through the narrow block make the wide step worth its rows at once
    q.observe(7, 7, 18.8);
    q.observe(7, 7, 18.8);
    assert_eq!(q.choose(4096), 15);
    // drafts that break early keep it narrow
    let mut r = WidthPolicy::with_cost(&[7, 15], q.into_cost());
    for _ in 0..4 {
        r.observe(7, 1, 18.8);
    }
    assert_eq!(r.choose(4096), 7);
}

#[test]
fn width_policy_forgets_old_estimates_of_positions_it_no_longer_tests() {
    let mut p = WidthPolicy::new(&[7, 15]);
    for _ in 0..WidthPolicy::MIN_TIMED {
        p.observe(15, 15, 20.9);
        p.observe(7, 7, 18.8);
    }
    // the drafts break right after the narrow block for a while: position 8's own estimate
    // sinks and the wide step is not worth its rows
    for _ in 0..30 {
        p.observe(15, 7, 20.9);
    }
    assert_eq!(p.choose(4096), 7);
    // narrow steps that are fully accepted never test positions 8..15 again; while the old
    // estimates are fresh they keep the policy narrow ...
    for _ in 0..10 {
        p.observe(7, 7, 18.8);
    }
    assert_eq!(p.choose(4096), 7);
    // ... and once they have expired the pooled rate of the positions still tested stands in
    for _ in 0..WidthPolicy::MAX_AGE {
        p.observe(7, 7, 18.8);
    }
    assert_eq!(p.choose(4096), 15);
}

#[test]
fn stats_report_conditional_acceptance_per_position() {
    let s = SpecStats {
        launches: 4,
        accept_hist: vec![1, 1, 2],
        verified: vec![4, 4],
        widths: BTreeMap::new(),
    };
    assert_eq!(s.accept_per_pos(), vec![0.75, 0.5]);
}

#[test]
fn step_chunk_eager_defers_intermediate_chunks_on_large_contexts() {
    use crate::decisions::step_chunk_eager;
    // Large context (64 chunks): only endpoints 1 and 64 are eager unless compile_all is set.
    let large: Vec<u64> = (1..=64)
        .filter(|&n| step_chunk_eager(n, 64, false, true))
        .collect();
    assert_eq!(large, vec![1, 64]);
    // Small context (<= 8 chunks) with small_all=true: every chunk is eager.
    let small: Vec<u64> = (1..=8)
        .filter(|&n| step_chunk_eager(n, 8, false, true))
        .collect();
    assert_eq!(small, (1..=8).collect::<Vec<_>>());
    // Small context with small_all=false (e.g. plain step recipes when spec is on): endpoints only.
    let small_spec: Vec<u64> = (1..=8)
        .filter(|&n| step_chunk_eager(n, 8, false, false))
        .collect();
    assert_eq!(small_spec, vec![1, 8]);
    // compile_all covers the full range regardless of context size.
    let all: Vec<u64> = (1..=64)
        .filter(|&n| step_chunk_eager(n, 64, true, false))
        .collect();
    assert_eq!(all, (1..=64).collect::<Vec<_>>());
    // Out-of-range chunks are always refused.
    assert!(!step_chunk_eager(0, 64, true, true));
    assert!(!step_chunk_eager(65, 64, true, true));
}

#[test]
fn width_policy_k137_selects_middle_width_and_observe_acceptance_preserves_cost() {
    let mut p = WidthPolicy::new(&[1, 3, 7]);
    // Time each width with realistic Qwen4-35B-A3B-FP8 Wave MME latencies:
    // K=1 (~11.3 ms), K=3 (~12.6 ms), K=7 (~17.0 ms), ~55% per-position acceptance.
    for _ in 0..WidthPolicy::MIN_TIMED {
        p.observe(7, 1, 17.0);
        p.observe(3, 1, 12.6);
        p.observe(1, 1, 11.3);
    }
    // Multi-lane acceptance observations must never corrupt measured solo step costs.
    for step in 0..20 {
        let acc = if step % 2 == 0 { 2 } else { 1 };
        p.observe_acceptance(3, acc);
    }
    // At ~55% acceptance, K=3 (~1.95 tok / 12.6 ms = 0.155 tok/ms) beats both
    // K=1 (~1.55 / 11.3 = 0.137) and K=7 (~2.15 / 17.0 = 0.126).
    assert_eq!(p.choose(8), 3, "mid-acceptance should pick K=3 instead of clamping to K=1");
    // If observe_acceptance had written 0.0 ms into cost, K=3's timed cost would have dropped.
    let cost = p.into_cost();
    assert!(
        cost.measured["chain3"].0 >= 12.0,
        "observe_acceptance must not overwrite solo latency with 0.0: {:?}",
        cost.measured
    );
}
