//! Tests of the admission of paired JSONL requests.

use super::*;
use crate::engine::direct_owner::command::write_jsonl_result;

#[test]
fn refusal_fails_closed_on_sampled_non_b2_non4096_odd_lone_padded_and_draft_options() {
    let base = || {
        let mut batch = Batch::new("q4", 2, 64);
        batch.model = Some("/model".into());
        batch.kernels = Some("/kernels".into());
        batch.h6 = Some("/h6.bin".into());
        SpecCliArgs { batch, draft_model: Some("/draft".into()), draft_k: Some("3".into()) }
    };
    assert_eq!(validate_cli(&base()).unwrap().draft_k, [3]);

    for seed in [0, 42, u64::MAX] {
        let mut cfg = base();
        cfg.batch.seed_set = true;
        cfg.batch.params.seed = seed;
        assert!(validate_cli(&cfg).err().is_some_and(|msg| msg.contains("--seed")));
    }

    // Non-B2 lanes (including default 8 and 1, 3, 4).
    for bad_lanes in [0, 1, 3, 4, 8, 64] {
        let mut a = base();
        a.batch.lanes = bad_lanes;
        assert!(validate_cli(&a).is_err(), "accepted lanes={bad_lanes}");
    }

    // Non-4096 context.
    for bad_ctx in [0, 2048, 4095, 8192, 16384] {
        let mut a = base();
        a.batch.max_ctx = bad_ctx;
        assert!(validate_cli(&a).is_err(), "accepted max_ctx={bad_ctx}");
    }

    // Sampled options (temperature, top_k, top_p, NaN/Inf).
    for bad_temp in [0.1, 0.7, -0.1, f32::NAN, f32::INFINITY] {
        let mut a = base();
        a.batch.params.temperature = bad_temp;
        assert!(validate_cli(&a).is_err(), "accepted temp={bad_temp}");
    }
    {
        let mut a = base();
        a.batch.params.top_k = 40;
        assert!(validate_cli(&a).is_err());
    }
    for bad_top_p in [0.9, 0.0, 1.1, f32::NAN] {
        let mut a = base();
        a.batch.params.top_p = bad_top_p;
        assert!(validate_cli(&a).is_err(), "accepted top_p={bad_top_p}");
    }

    // Draft options (missing model, empty model, missing K, wrong K, comma list).
    {
        let mut a = base();
        a.draft_model = None;
        assert!(validate_cli(&a).is_err());
    }
    {
        let mut a = base();
        a.draft_model = Some(PathBuf::new());
        assert!(validate_cli(&a).is_err());
    }
    {
        let mut a = base();
        a.draft_k = None;
        assert!(validate_cli(&a).is_err());
    }
    for bad_k in ["", "0", "1", "2", "4", "7", "1,3", "1,3,7", "abc"] {
        let mut a = base();
        a.draft_k = Some(bad_k.into());
        assert!(validate_cli(&a).is_err(), "accepted draft_k={bad_k}");
    }

    // max_new == 0 and missing required paths.
    {
        let mut a = base();
        a.batch.params.max_new = 0;
        assert!(validate_cli(&a).is_err());
    }
    {
        let mut a = base();
        a.batch.model = None;
        assert!(validate_cli(&a).is_err());
    }
    {
        let mut a = base();
        a.batch.kernels = None;
        assert!(validate_cli(&a).is_err());
    }
    {
        let mut a = base();
        a.batch.h6 = None;
        assert!(validate_cli(&a).is_err());
    }

    // Odd / lone / empty / short-remainder request lists & bad prompts.
    let ok_req = |id: &str| SpecRequest {
        id: id.into(),
        prompt: vec![1, 2, 3],
        max_new: 8,
    };
    assert!(validate_requests(&[]).is_err());
    assert!(validate_requests(&[ok_req("lone")]).is_err());
    assert!(validate_requests(&[ok_req("a"), ok_req("b"), ok_req("rem")]).is_err());
    assert!(validate_requests(&[ok_req("a"), ok_req("b")]).is_ok());

    // Empty prompt, >4096 prompt, OOV token, max_new == 0.
    assert!(validate_requests(&[
        SpecRequest {
            id: "e".into(),
            prompt: vec![],
            max_new: 4
        },
        ok_req("b"),
    ])
    .is_err());
    assert!(validate_requests(&[
        SpecRequest {
            id: "big".into(),
            prompt: vec![1; 4097],
            max_new: 4
        },
        ok_req("b"),
    ])
    .is_err());
    assert!(validate_requests(&[
        SpecRequest {
            id: "oov".into(),
            prompt: vec![VOCAB as i32],
            max_new: 4
        },
        ok_req("b"),
    ])
    .is_err());
    assert!(validate_requests(&[
        SpecRequest {
            id: "z".into(),
            prompt: vec![1],
            max_new: 0
        },
        ok_req("b"),
    ])
    .is_err());

    // Strict JSONL refusals (sampled fields, max_new=0, bad draft_k, force_tokens, OOV).
    for bad_json in [
        r#"{"prompt_ids":[1,2],"max_new":0}"#,
        r#"{"prompt_ids":[1,2],"max_new":-3}"#,
        r#"{"prompt_ids":[1,2],"temperature":0.7}"#,
        r#"{"prompt_ids":[1,2],"top_k":10}"#,
        r#"{"prompt_ids":[1,2],"top_p":0.9}"#,
        r#"{"prompt_ids":[1,2],"force_tokens":[5]}"#,
        r#"{"prompt_ids":[1,2],"draft_k":7}"#,
        r#"{"prompt_ids":[1,2],"draft_k":3,"spec_k":7}"#,
        r#"{"prompt_ids":[1,2],"temperature":0,"temperature":1}"#,
        r#"{"prompt_ids":[1,2],"min_p":0.2}"#,
        r#"{"prompt_ids":[1,2],"id":1}"#,
        r#"{"prompt_ids":[1,2],"presence_penalty":1}"#,
        r#"{"prompt_ids":[248320]}"#,
        r#"{"prompt_ids":[-1]}"#,
    ] {
        assert!(
            parse_spec_jsonl_line(bad_json, 0, 16).is_err(),
            "accepted bad JSONL: {bad_json}"
        );
    }
    let good =
        parse_spec_jsonl_line(r#"{"id":"x","prompt_ids":[1,2,3],"max_new":12}"#, 0, 16).unwrap();
    assert_eq!(
        good,
        SpecRequest {
            id: "x".into(),
            prompt: vec![1, 2, 3],
            max_new: 12
        }
    );

}

#[test]
fn paired_batch_ids_round_trip_in_one_json_line_per_completion() {
    use std::io::{Read, Seek};
    let dest = std::env::temp_dir().join(format!("gaudium-paired-id-{}", std::process::id()));
    let mut log = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&dest)
        .unwrap();
    std::fs::remove_file(dest).unwrap();
    let id = "λ\\pair\"a\t\n\r\u{0001}😀";
    let row = format!(r#"{{"id":{},"prompt_ids":[42]}}"#, crate::json::quote_json(id));
    let req = parse_spec_jsonl_line(&row, 1, 4).unwrap();
    assert_eq!(req.id, id);
    for (key, stop) in [(id, false), ("second", true)] {
        write_jsonl_result(&mut log, key, req.prompt.len(), &[7, 8], stop).unwrap();
    }
    log.rewind().unwrap();
    let mut raw = String::new();
    log.read_to_string(&mut raw).unwrap();
    assert_eq!(raw.lines().count(), 2);
    for (line, (key, stop)) in raw.lines().zip([(id, false), ("second", true)]) {
        let v = crate::json::parse_json(line).unwrap();
        assert_eq!(v.get("id").unwrap().as_str(), Some(key));
        assert_eq!(v.get("stopped_by_eos").unwrap().as_bool(), Some(stop));
        assert_eq!(v.get("prompt_tokens").unwrap().as_i64(), Some(1));
        let tokens = v.get("generated_ids").unwrap().as_array().unwrap();
        assert_eq!(tokens.iter().map(|x| x.as_i64().unwrap()).collect::<Vec<_>>(), [7, 8]);
    }
}
