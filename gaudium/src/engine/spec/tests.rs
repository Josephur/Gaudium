use super::*;

#[test]
fn the_output_norm_calls_take_whole_slots_within_the_limit() {
    // today's 8 narrow lanes (8 rows each) give two calls of 32 rows
    assert_eq!(post_call_groups(&[8; 8], GDN_POST_ROWS), vec![0..4, 4..8]);
    // a wide slot first (16 rows), then narrow ones
    assert_eq!(post_call_groups(&[16, 8, 8, 8, 8], GDN_POST_ROWS), vec![0..3, 3..5]);
    assert_eq!(post_call_groups(&[32, 32], GDN_POST_ROWS), vec![0..1, 1..2]);
    assert_eq!(post_call_groups(&[8], GDN_POST_ROWS), vec![0..1]);
    // every slot of every list of 1 to 5 slots of 1 to SPEC_MAX_ROWS rows lands in exactly one
    // call, in order, and no call passes the limit
    let ws = [1u64, 7, 8, 16, 17, 31, SPEC_MAX_ROWS];
    let mut lists: Vec<Vec<u64>> = Vec::new();
    let mut level: Vec<Vec<u64>> = vec![Vec::new()];
    for _ in 0..5 {
        level = level
            .iter()
            .flat_map(|l| ws.iter().map(move |&w| [l.as_slice(), &[w]].concat()))
            .collect();
        lists.extend(level.iter().cloned());
    }
    for widths in &lists {
        let groups = post_call_groups(widths, GDN_POST_ROWS);
        assert_eq!(groups.first().map(|g| g.start), Some(0), "{widths:?}");
        assert_eq!(groups.last().map(|g| g.end), Some(widths.len()), "{widths:?}");
        for pair in groups.windows(2) {
            assert_eq!(pair[0].end, pair[1].start, "{widths:?}");
        }
        for g in &groups {
            assert!(!g.is_empty(), "{widths:?}");
            assert!(widths[g.clone()].iter().sum::<u64>() <= GDN_POST_ROWS, "{widths:?}");
        }
    }
}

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

#[test]
fn chain_accept_is_the_longest_matching_prefix() {
    // ids[0] = last token, ids[1..] = drafts; tokens[i] = argmax after row i
    assert_eq!(chain_accept(&[5, 6, 7, 8], &[6, 7, 8, 9]), 3);
    assert_eq!(chain_accept(&[5, 6, 7, 8], &[6, 9, 8, 9]), 1);
    assert_eq!(chain_accept(&[5, 6, 7, 8], &[0, 7, 8, 9]), 0);
    assert_eq!(chain_accept(&[5], &[6]), 0);
    // a later match after a miss must not extend the prefix
    assert_eq!(chain_accept(&[5, 1, 7, 8], &[6, 7, 8, 9]), 0);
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
    let mut rep = Qwen3GenReport::default();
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

/// The speculative stream of the same request: chain steps whose drafts are the target's
/// unmasked argmax continuation (what a drafter that never sees the mask proposes), the
/// card's accept on the unmasked argmax, and the host's picks and fix on top. Returns the
/// tokens, the rows picked, and the steps the host corrected.
fn hp_spec(params: &Qwen3GenParams, want: &[i32], start: u64, n: usize, k: usize) -> (Vec<i32>, usize, usize) {
    let mut r = super::super::direct::Readout::new(params, start as usize, (HP_END + 1) as u64);
    let mut rep = Qwen3GenReport::default();
    // the first token: the prefill's row, picked by the K = 0 rule
    let mut row = hp_row(want, start);
    let first = r.pick(&mut rep, 0, start as u32, 0, &mut row).unwrap().token;
    let mut out = vec![first];
    let (mut picked, mut fixed) = (1, 0);
    // `cursor`: sequence index of the step's row 0 (the last token emitted)
    let mut cursor = start;
    while out.len() < n && *out.last().unwrap() != HP_END {
        let mut ids = vec![*out.last().unwrap()];
        for j in 1..=k as u64 {
            ids.push(want.get((cursor + j) as usize).copied().unwrap_or(HP_END));
        }
        let card = chain_emit::<()>(&ids, |i| {
            Ok(want.get((cursor + i as u64 + 1) as usize).copied().unwrap_or(HP_END))
        })
        .unwrap();
        let room = (n - out.len()).min(ids.len());
        let index0 = out.len();
        let host = host_chain_emit(&ids[..room], |t| t == HP_END, |i| {
            picked += 1;
            let pos = cursor + i as u64 + 1;
            let mut row = hp_row(want, pos);
            Ok(r.pick(&mut rep, index0 + i, pos as u32, 0, &mut row)?.token)
        })
        .unwrap();
        if let Some((a, next, anchor)) = host_fix(&card, &host, cursor, ids.len() as u64).unwrap() {
            fixed += 1;
            assert_eq!((a, next, anchor), (host.len() as u64 - 1, cursor + host.len() as u64, *host.last().unwrap()));
        }
        cursor += host.len() as u64;
        out.extend_from_slice(&host);
    }
    (out, picked, fixed)
}

/// [host picks] A grammar that refuses the drafts in the middle of a step: the host's picks
/// stop the step at the first refused draft, the next step resumes from the host's token,
/// and the stream equals the `K = 0` stream of the same request, greedy and sampled.
#[test]
fn host_picks_keep_the_k0_stream_when_the_grammar_refuses_a_draft() {
    // the target wants `"abXd"` then text; the grammar admits only `"ab` + c or d + `"`
    let mut want = vec![b' ' as i32; 10];
    for (i, b) in b"\"abXd\"zz".iter().enumerate() {
        want[i] = *b as i32;
    }
    for temperature in [0.0, 0.7] {
        let params = hp_params(r#"{"enum":["abc","abd"]}"#, temperature);
        let k0 = hp_k0(&params, &want, 0, 16);
        assert_eq!(*k0.last().unwrap(), HP_END, "{k0:?}");
        for k in [1, 3, 7] {
            let (spec, picked, fixed) = hp_spec(&params, &want, 0, 16, k);
            assert_eq!(spec, k0, "T={temperature} k={k}");
            // a row is picked once per emitted token: never one past a miss
            assert_eq!(picked, spec.len(), "T={temperature} k={k}");
            assert!(fixed > 0, "the card's unmasked accept differs somewhere");
        }
    }
    // greedy: `X` is refused, its best admitted byte is the grammar's `c` or `d`
    let k0 = hp_k0(&hp_params(r#"{"enum":["abc","abd"]}"#, 0.0), &want, 0, 16);
    assert_eq!(&k0[..3], &[b'"' as i32, b'a' as i32, b'b' as i32]);
    assert!([b'c' as i32, b'd' as i32].contains(&k0[3]));
}

/// [host picks] A target that pads its JSON with whitespace: the drafts propose the padding,
/// the host's picks hold it to the grammar's whitespace bound as the `K = 0` loop does, and
/// both streams end the document.
#[test]
fn host_picks_hold_whitespace_padding_to_the_k0_bound() {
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
    for k in [1, 3, 7] {
        let (spec, _, fixed) = hp_spec(&params, &want, 0, 48, k);
        assert_eq!(spec, k0, "k={k}");
        assert!(fixed > 0, "k={k}");
    }
}

/// [host picks] A grammar that ends inside a step: the end token is the step's last token,
/// no row after it is read even when the drafts go on (or are end tokens too), and the
/// budget limits the rows read as the `K = 0` loop's would.
#[test]
fn host_picks_end_inside_a_step_and_read_no_row_past_it() {
    let mut want = vec![b'7' as i32; 12];
    want[0] = b'4' as i32;
    let params = hp_params(r#"{"type":"integer","maximum":99,"minimum":10}"#, 0.0);
    let k0 = hp_k0(&params, &want, 0, 16);
    let (spec, picked, _) = hp_spec(&params, &want, 0, 16, 7);
    assert_eq!(spec, k0);
    assert_eq!(*spec.last().unwrap(), HP_END, "{spec:?}");
    assert_eq!(picked, spec.len());
    // drafts that are end tokens after the end: the pick stops at the first
    let mut calls = 0;
    let toks = host_chain_emit(&[5, HP_END, HP_END, HP_END], |t| t == HP_END, |i| {
        calls += 1;
        Ok([HP_END, HP_END, HP_END, HP_END][i])
    })
    .unwrap();
    assert_eq!((toks, calls), (vec![HP_END], 1));
    // a budget of 2 tokens: two rows read, whatever the drafts
    let (spec2, picked2, _) = hp_spec(&params, &want, 0, 2, 7);
    assert_eq!(spec2, k0[..2].to_vec());
    assert_eq!(picked2, 2);
}

/// [host picks] The fix of the next step's inputs: none when the card's accept agrees, a
/// resume row inside the step otherwise, and the history span the host's tokens take.
#[test]
fn a_host_fix_resumes_inside_the_step() {
    assert_eq!(host_fix(&[4, 5, 6], &[4, 5, 6], 10, 4).unwrap(), None);
    assert_eq!(host_fix(&[4, 5, 6], &[4, 9], 10, 4).unwrap(), Some((1, 12, 9)));
    // the host may keep more rows than the card's argmax did
    assert_eq!(host_fix(&[4], &[3, 5, 6], 10, 4).unwrap(), Some((2, 13, 6)));
    assert!(host_fix(&[4], &[1, 2, 3, 4, 5], 10, 4).is_err());
    assert!(host_fix(&[4], &[], 10, 4).is_err());
    assert_eq!(host_hist_span(10, 3).unwrap(), (44, 56));
    assert!(host_hist_span(u64::MAX, 1).is_err());
}

#[test]
fn chain_emit_reads_rows_only_up_to_the_first_miss() {
    let rows = [6, 9, 8, 9];
    let mut read = Vec::new();
    let toks = chain_emit::<()>(&[5, 6, 7, 8], |i| {
        read.push(i);
        Ok(rows[i])
    })
    .unwrap();
    assert_eq!(toks, vec![6, 9]);
    assert_eq!(read, vec![0, 1]);
    // every draft accepted: the last row's token is the bonus
    assert_eq!(chain_emit::<()>(&[5, 6, 7], |i| Ok([6, 7, 1][i])).unwrap(), vec![6, 7, 1]);
    assert!(chain_emit::<()>(&[], |_| Ok(0)).unwrap().is_empty());
    assert_eq!(chain_accept(&[], &[1]), 0);
    assert_eq!(chain_accept(&[5, 6, 7], &[6]), 1);
    assert_eq!(chain_emit(&[5], |_| Err::<i32, _>("bad")).unwrap_err(), "bad");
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
fn a_report_is_classed_by_the_walks_trust_and_the_lookup_rows() {
    let r = |trusted, lookup| GateReport {
        valid: 16,
        trusted,
        lookup,
    };
    // a block of 15 drafts: the root alone .. the whole block
    assert_eq!(signal_class(&r(1, 0), 15), 0);
    assert_eq!(signal_class(&r(2, 0), 15), 0);
    assert_eq!(signal_class(&r(3, 0), 15), 1);
    assert_eq!(signal_class(&r(4, 0), 15), 1);
    assert_eq!(signal_class(&r(5, 0), 15), 2);
    assert_eq!(signal_class(&r(8, 0), 15), 2);
    assert_eq!(signal_class(&r(9, 0), 15), 3);
    assert_eq!(signal_class(&r(15, 0), 15), 3);
    assert_eq!(signal_class(&r(16, 0), 15), 4);
    // lookup rows: at a cut chain, or after the whole block
    assert_eq!(signal_class(&r(1, 15), 15), 5);
    assert_eq!(signal_class(&r(9, 3), 15), 5);
    assert_eq!(signal_class(&r(16, 16), 15), 6);
    // the first step's "every row" report
    assert_eq!(signal_class(&r(64, 0), 15), 4);
    for t in 0..40 {
        for l in 0..3 {
            assert!(signal_class(&r(t, l), 15) < SIGNAL_CLASSES);
        }
    }
}

#[test]
fn the_signal_policy_learns_each_kind_of_report_on_its_own() {
    let all = |_: u64| true;
    let mut base = WidthPolicy::new(&[7, 15, 31]);
    for &(k, ms) in &[(31u64, 25.0), (15, 20.6), (7, 18.9)] {
        for _ in 0..WidthPolicy::MIN_TIMED {
            base.observe(k, 2, ms);
        }
    }
    let mut p = SignalPolicy::new(base);
    // prose: the walk trusts little and two drafts hold; copied text: lookup rows hold
    for _ in 0..60 {
        let k = p.choose(Some(0), 4096, &[], &all);
        p.observe(Some(0), k, 2.min(k as usize), [18.9, 20.6, 25.0][(k as usize) / 15]);
        let k = p.choose(Some(5), 4096, &[], &all);
        p.observe(Some(5), k, k as usize, [18.9, 20.6, 25.0][(k as usize) / 15]);
    }
    assert_eq!(p.choose(Some(0), 4096, &[], &all), 7);
    assert_eq!(p.choose(Some(5), 4096, &[], &all), 31);
    // a kind not seen yet: the lookup kinds start from their prior (wide), the walk's kinds
    // from what the request has shown
    assert_eq!(p.choose(Some(6), 4096, &[], &all), 31);
    let seen = p.choose(None, 4096, &[], &all);
    assert_eq!(p.choose(Some(2), 4096, &[], &all), seen);
    // room and the verify area still bound the choice
    assert_eq!(p.choose(Some(5), 20, &[], &all), 15);
    assert_eq!(p.choose(Some(5), 4096, &[], &|k| k < 31), 15);
    assert_eq!(p.choose(Some(5), 4096, &[], &|_| false), 0);
    // the counts the report line prints
    assert_eq!(p.seen[0].0, 60);
    assert_eq!(p.seen[5].2, p.seen[5].1);
}

#[test]
fn the_branch_threshold_follows_how_the_branchs_rows_fare() {
    let rows = |trusted, lookup| GateReport {
        valid: 16,
        trusted,
        lookup,
    };
    use crate::verified::LookupMode::{LookCut, LookRoot};
    let mut b = BranchThreshold::new(16, 8, LookRoot);
    assert_eq!(b.now, 16);
    // steps without lookup rows, or with lookup rows after a whole block, say nothing
    assert_eq!(b.observe(&rows(3, 0), 15, 31, 15), None);
    assert_eq!(b.observe(&rows(16, 16), 15, 31, 31), None);
    assert_eq!(b.now, 16);
    // a copy: the branch's rows are accepted, the low threshold is taken at once
    assert_eq!(b.observe(&rows(2, 15), 15, 31, 12), Some(8));
    assert_eq!(b.observe(&rows(2, 15), 15, 31, 15), None);
    // one miss among hits changes nothing; a run of misses returns to the strict one
    assert_eq!(b.observe(&rows(2, 15), 15, 31, 0), None);
    assert_eq!(b.now, 8);
    let mut back = None;
    for _ in 0..6 {
        back = back.or(b.observe(&rows(1, 15), 15, 31, 1));
    }
    assert_eq!((back, b.now, b.changes), (Some(16), 16, 2));
    // prose: a branch whose rows miss from the start never leaves the strict threshold
    let mut p = BranchThreshold::new(16, 8, LookRoot);
    for _ in 0..10 {
        assert_eq!(p.observe(&rows(2, 15), 15, 31, 2), None);
    }
    assert_eq!((p.now, p.changes), (16, 0));
    // a low threshold at or above the strict one is one fixed threshold
    let mut f = BranchThreshold::new(8, 16, LookRoot);
    assert_eq!(f.observe(&rows(2, 15), 15, 31, 15), None);
    assert_eq!(f.now, 8);
    // the cut mode keeps the drafts the walk trusts in front of the lookup rows: a step that
    // accepts those seven and no lookup row says the match failed, however many it accepted
    let mut c = BranchThreshold::new(16, 8, LookCut);
    for _ in 0..10 {
        assert_eq!(c.observe(&rows(8, 8), 15, 31, 7), None);
    }
    assert_eq!((c.now, c.changes), (16, 0));
    // and lookup rows accepted behind them count as in the root mode
    let mut c = BranchThreshold::new(16, 8, LookCut);
    assert_eq!(c.observe(&rows(8, 8), 15, 31, 15), Some(8));
    // a step that tested no lookup row says nothing: a 7-draft step ends where the lookup
    // rows begin, and a chain that broke at the third kept draft never reached them
    for _ in 0..10 {
        assert_eq!(c.observe(&rows(8, 8), 15, 7, 7), None);
        assert_eq!(c.observe(&rows(8, 8), 15, 31, 2), None);
    }
    assert_eq!((c.now, c.changes), (8, 1));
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
fn a_lazy_policy_times_the_two_narrowest_widths_and_draws_a_line_for_the_wider() {
    let all = |_: u64| true;
    let mut p = SignalPolicy::new(WidthPolicy::new(&[7, 15, 31]));
    p.lazy_wide = true;
    // a long context: 27 ms and 1.6 ms per row; two drafts hold
    let ms = |k: u64| 27.0 + 1.6 * (k + 1) as f64;
    let mut launched = Vec::new();
    for _ in 0..12 {
        let k = p.choose(None, 4096, &[], &all);
        launched.push(k);
        p.observe(None, k, 2.min(k as usize), ms(k));
    }
    // the 15-wide and the 7-wide step are timed three times each; the 31-wide never runs
    assert_eq!(launched[..6], [15, 15, 15, 7, 7, 7]);
    assert!(!launched.contains(&31), "{launched:?}");
    let line = p.base.cost_extrapolated();
    let t31 = line.measured["chain31"].0;
    assert!((t31 - ms(31)).abs() < 0.01, "{t31}");
    // a report under which the drafts hold still reaches the wide step (at this row cost
    // by way of the 15-wide one), and its own time then replaces the line's
    let mut ks = Vec::new();
    for _ in 0..12 {
        let k = p.choose(Some(6), 4096, &[], &all);
        ks.push(k);
        p.observe(Some(6), k, k as usize, if k == 31 { 70.0 } else { ms(k) });
    }
    assert_eq!(ks[0], 15, "{ks:?}");
    assert!(ks[6..].iter().all(|&k| k == 31), "{ks:?}");
    assert!((p.base.cost_extrapolated().measured["chain31"].0 - 70.0).abs() < 0.01);
    // the plain policy still times every width, widest first
    let q = SignalPolicy::new(WidthPolicy::new(&[7, 15, 31]));
    assert_eq!(q.choose(None, 4096, &[], &all), 31);
}

#[test]
fn where_lookup_rows_miss_the_signal_policy_stops_launching_wide() {
    let all = |_: u64| true;
    let mut base = WidthPolicy::new(&[7, 15, 31]);
    // a long context: a row costs 1.6 ms
    let ms = |k: u64| 27.0 + 1.6 * (k + 1) as f64;
    for &k in &[31u64, 15, 7] {
        for _ in 0..WidthPolicy::MIN_TIMED {
            base.observe(k, 3, ms(k));
        }
    }
    let mut p = SignalPolicy::new(base);
    let mut wide = 0;
    for i in 0..40 {
        let k = p.choose(Some(5), 4096, &[], &all);
        if i >= 20 && k == 31 {
            wide += 1;
        }
        p.observe(Some(5), k, 1, ms(k));
    }
    assert_eq!(wide, 0, "the prior is unlearned within twenty steps");
}

#[test]
fn the_padded_rows_of_a_tap_buffer() {
    use crate::verified::{dt_pad_bytes, dt_pad_from};
    // 46 rows that the routed-experts recipe ran as 64, 2048 features of two bytes
    assert_eq!(dt_pad_from(46, 64, 4096), 46 * 4096);
    assert_eq!(dt_pad_bytes(46, 64, 4096), 18 * 4096);
    // nothing past the tile's own rows: nothing to zero
    assert_eq!(dt_pad_bytes(256, 256, 4096), 0);
}

#[test]
fn wide_steps_run_while_their_rows_times_chunks_stay_in_the_area() {
    use crate::verified::{ds_area_chunks, ds_step_in_area, ds_verify_area};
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
fn only_the_verify_scores_and_probabilities_share_the_prefill_scratch() {
    for n in ["L3_scores", "L11_P", "L63_scores"] {
        assert!(is_step_transient(n), "{n}");
    }
    // what a later launch or the host reads stays in the step arena, and so do the lanes'
    // and the drafter's buffers
    for n in [
        "L3_kcache", "L3_stats", "L3_qb", "L3_ao_part", "L_scores", "Lx_P", "logits", "tokens",
        "blk_scores", "D0_scores", "s1_L3_scores", "sp_ids0", "L3_Px", "scores",
    ] {
        assert!(!is_step_transient(n), "{n}");
    }
    // the step graph's own names: scores and P are now graph intermediates in workspace
    // rather than persistent tensors, so none need the prefill scratch region.
    let spec = qwen38_27b_spec();
    let gb = build_spec_step_graph(&spec, 8192, 2, 16, 16, None, &[]);
    let shared: Vec<String> = gb
        .persistent_tensor_specs()
        .into_iter()
        .map(|t| t.0)
        .filter(|n| is_step_transient(n))
        .collect();
    assert_eq!(shared.len(), 0, "{shared:?}");
    assert_eq!(crate::verified::ds_shared_scratch(5, 9), 9);
    assert_eq!(crate::verified::ds_shared_scratch(9, 5), 9);
    // the layout inside the region: unit-aligned starts, at least one unit each
    use crate::verified::{ds_shared_at, ds_shared_end, ds_shared_fits};
    let (a0, e0) = (ds_shared_at(0), ds_shared_end(ds_shared_at(0), 100));
    let a1 = ds_shared_at(e0);
    let e1 = ds_shared_end(a1, 300);
    assert_eq!((a0, e0, a1, e1, ds_shared_at(e1)), (0, 256, 256, 556, 768));
    assert!(ds_shared_fits(768, 768) && !ds_shared_fits(769, 768));
    // a buffer of no bytes still takes a unit (no two buffers at one address)
    assert_eq!(ds_shared_end(256, 0), 512);
    // who may share: one stream, steps whose shared buffers hold nothing between launches
    use crate::verified::ds_share_allowed;
    assert!(ds_share_allowed(1, true));
    assert!(!ds_share_allowed(2, true) && !ds_share_allowed(1, false));
}

#[test]
fn a_step_with_a_history_leaves_one_position_of_the_context_free() {
    use crate::verified::ds_step_room;
    // without lookup rows a step may end at the context's last position
    assert_eq!((ds_step_room(32, false), ds_step_room(1, false), ds_step_room(0, false)), (32, 1, 0));
    // with them the history takes one more element than the step has rows
    assert_eq!((ds_step_room(32, true), ds_step_room(1, true), ds_step_room(0, true)), (31, 0, 0));
}

#[test]
fn a_listed_step_has_an_id_for_every_row() {
    use crate::verified::ds_width_in_step;
    // a block of 16 rows alone, and with 16 lookup rows after it
    assert!(ds_width_in_step(16, 16, 0) && !ds_width_in_step(17, 16, 0));
    assert!(ds_width_in_step(32, 16, 16) && !ds_width_in_step(33, 16, 16));
    assert!(ds_width_in_step(8, 16, 0));
}

#[test]
fn mtp_widening_goes_one_listed_width_per_step() {
    let ks = [6u64, 4, 3, 2, 1];
    // narrower or equal: at once
    assert_eq!(mtp_next_drafts(&ks, 4, 2), 2);
    assert_eq!(mtp_next_drafts(&ks, 4, 4), 4);
    // wider: the next listed width above the verified one, never past the wanted one
    assert_eq!(mtp_next_drafts(&ks, 1, 6), 2);
    assert_eq!(mtp_next_drafts(&ks, 4, 6), 6);
    assert_eq!(mtp_next_drafts(&ks, 2, 3), 3);
    // the 1-row fallback drafts nothing
    assert_eq!(mtp_next_drafts(&ks, 0, 6), 0);
    // a single width never widens
    assert_eq!(mtp_next_drafts(&[4], 4, 4), 4);
    // a step verifies `min(drafted, wanted)`, so `wanted >= verified`: every reachable pair
    // is a fixed-width step or the one widen step of its width
    let mut keys = std::collections::BTreeSet::new();
    for &k in &ks {
        for &w in ks.iter().filter(|&&w| w >= k) {
            keys.insert(mtp_step_key(k + 1, mtp_next_drafts(&ks, k, w)));
        }
    }
    assert_eq!(keys.len(), ks.len() + (ks.len() - 1));
}

#[test]
fn mtp_step_keys_carry_rows_and_drafts() {
    // the fixed-width step keeps the plain row count every other method uses
    for t in 1..=SPEC_MAX_ROWS {
        assert_eq!(mtp_step_key(t, t - 1), t);
        assert_eq!(mtp_key_parts(t), (t, t - 1));
    }
    for t in 2..=SPEC_MAX_ROWS {
        for kd in 1..=mtp::MTP_MAX_DRAFTS {
            let key = mtp_step_key(t, kd);
            assert_eq!(mtp_key_parts(key), (t, kd));
            assert_eq!(key == t, kd + 1 == t);
        }
    }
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
        emitted: 0,
        accept_hist: vec![1, 1, 2],
        verified: vec![4, 4],
        widths: BTreeMap::new(),
        host_ms: [0.0; 3],
        drain_ms: 0.0,
    };
    assert_eq!(s.accept_per_pos(), vec![0.75, 0.5]);
}

#[test]
fn step_chunk_eager_defers_intermediate_chunks_on_large_contexts() {
    use crate::verified::step_chunk_eager;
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
