//! The number of draft tokens from the request to the engine, and what the server says about it.

use super::*;
use crate::engine::shared::spec::DraftTokens;
use crate::server::draft_tokens::check_start;

fn drafting(widths: &'static [u64], samples: bool, default: Option<DraftTokens>) -> Harness {
    let h = model_harness_with("tags", chat::TEST_TEMPLATE, None, None, |c| {
        c.draft_tokens = default;
        let mut o = ModelRunOptions::default();
        o.draft_model = Some(PathBuf::from("/models/Target-DSpine-b16"));
        c.per_model = vec![("tags".into(), o)];
    });
    let mut facts = h.state.run_facts(0);
    facts.from_engine = true;
    facts.drafter = Some(crate::server::readout::DrafterFacts {
        kind: "dspine".into(), draft_k: widths.to_vec(), samples, tree: None, matrix: None, checkpoint: None,
    });
    h.state.slot.lock().unwrap().facts = Some(facts);
    h
}

/// What the engine is told for a chat request with `extra` fields.
fn told(h: &Harness, extra: &str) -> String {
    h.script("t\n</think>\n\n{draft_tokens} plain={plain}");
    let (status, v) = h.chat(extra);
    assert_eq!(status, 200, "{extra}: {}", v.dump());
    let text = s(&v, &["choices", "0", "message", "content"]).to_string();
    let said = s(&v, &["gaudium", "draft_tokens"]);
    assert!(text.starts_with(&format!("{said} ")), "{extra}: the reply says {said}, the engine got {text}");
    text
}

#[test]
fn a_request_names_its_number_of_draft_tokens() {
    let h = drafting(&[15, 7], true, None);
    for (field, want) in [
        ("", "auto plain=false"),
        (r#","gaudium_draft_tokens":null"#, "auto plain=false"),
        (r#","gaudium_draft_tokens":"auto""#, "auto plain=false"),
        (r#","gaudium_draft_tokens":3"#, "3 plain=false"),
        (r#","gaudium_draft_tokens":"15""#, "15 plain=false"),
        (r#","gaudium_draft_tokens":"max:4""#, "max:4 plain=false"),
        (r#","gaudium_draft_tokens":"off""#, "off plain=true"),
        (r#","gaudium_draft_tokens":0"#, "off plain=true"),
        (r#","gaudium_method":"0""#, "off plain=true"),
        (r#","gaudium_method":"ds-ap","gaudium_draft_tokens":3"#, "3 plain=false"),
    ] {
        for t in ["0", "0.7"] {
            assert_eq!(told(&h, &format!(r#","temperature":{t}{field}"#)), want, "{field} T={t}");
        }
    }
    for (field, needle) in [
        (r#","gaudium_draft_tokens":16"#, "1 to 15"),
        (r#","gaudium_draft_tokens":"max:16""#, "1 to 15"),
        (r#","gaudium_draft_tokens":-1"#, "gaudium_draft_tokens"),
        (r#","gaudium_draft_tokens":"many""#, "gaudium_draft_tokens"),
        (r#","gaudium_draft_tokens":3,"gaudium_method":"0""#, "one of the two"),
        (r#","gaudium_draft_tokens":"off","gaudium_method":"ds-ap""#, "one of the two"),
    ] {
        let (status, v) = h.chat(field);
        assert_eq!(status, 400, "{field}: {}", v.dump());
        assert!(v.dump().contains(needle), "{field}: {}", v.dump());
    }
}

#[test]
fn a_number_that_a_request_cannot_have_is_refused_and_a_maximum_is_not() {
    let h = drafting(&[7], false, None);
    let (status, v) = h.chat(r#","temperature":0.7,"gaudium_draft_tokens":3"#);
    assert_eq!(status, 400, "{}", v.dump());
    assert!(v.dump().contains("cannot use 3 draft tokens"), "{}", v.dump());
    assert_eq!(told(&h, r#","temperature":0,"gaudium_draft_tokens":3"#), "3 plain=false");
    h.script("t\n</think>\n\nx");
    let (status, v) = h.chat(r#","temperature":0.7,"gaudium_draft_tokens":"max:3""#);
    assert_eq!((status, s(&v, &["gaudium", "draft_tokens"])), (200, "off"), "{}", v.dump());
    let plain = harness();
    let (status, v) = plain.chat(r#","gaudium_draft_tokens":1"#);
    assert_eq!(status, 400, "{}", v.dump());
    assert!(v.dump().contains("without a drafter"), "{}", v.dump());
}

#[test]
fn the_start_names_the_default_and_the_server_reports_the_range() {
    let h = drafting(&[15, 7], true, Some(DraftTokens::Fixed(3)));
    assert_eq!(told(&h, ""), "3 plain=false");
    assert_eq!(told(&h, r#","gaudium_draft_tokens":"auto""#), "auto plain=false");
    let want = r#"{"min":1,"max":15,"default":"3","drafter":"dspine","widths":[7,15],"sampled":true}"#;
    let want = json::parse_json(want).unwrap();
    let hello = json::parse_json(&h.state.hello_json()).unwrap();
    assert_eq!(*at(&hello, &["draft_tokens"]), want);
    assert_eq!(*at(&hello, &["engine_info", "draft_tokens"]), want);
    let engine = json::parse_json(&h.state.engine_status_json(false)).unwrap();
    assert_eq!(*at(&engine, &["models", "0", "draft_tokens"]), want);
    let entry = json::parse_json(&h.state.model_entry_json(0)).unwrap();
    assert_eq!(*at(&entry, &["meta", "draft_tokens"]), want);
    let none = json::parse_json(&harness().state.hello_json()).unwrap();
    assert_eq!(at(&none, &["draft_tokens", "max"]).as_u64(), Some(0));
    assert!(s(&none, &["draft_tokens", "reason"]).contains("without a drafter"));
}

#[test]
fn a_default_that_a_served_model_cannot_do_ends_the_start() {
    let mut cfg = harness().state.cfg.clone();
    let entry = |id: &str| ModelSpecEntry { id: id.into(), dir: PathBuf::from(format!("/models/{id}")) };
    let with = |drafter: &str| ModelRunOptions { draft_model: Some(PathBuf::from(drafter)), ..Default::default() };
    cfg.models = vec![entry("a"), entry("b"), entry("c")];
    cfg.per_model = vec![("a".into(), with("/models/a-DSpine")), ("b".into(), with("/models/b-DFlash2"))];
    assert_eq!(check_start(&cfg), Ok(()));
    for (n, ok) in [(DraftTokens::Auto, true), (DraftTokens::Off, true), (DraftTokens::Fixed(7), true), (DraftTokens::UpTo(7), true), (DraftTokens::Fixed(8), false)] {
        cfg.draft_tokens = Some(n);
        assert_eq!(check_start(&cfg).is_ok(), ok, "{n}");
    }
    assert!(check_start(&cfg).unwrap_err().contains("for b") && check_start(&cfg).unwrap_err().contains("1 to 7"));
    // each model its own
    cfg.per_model[1].1.draft_tokens = Some(DraftTokens::Fixed(2));
    assert_eq!(check_start(&cfg), Ok(()));
    cfg.per_model.push(("c".into(), ModelRunOptions { draft_tokens: Some(DraftTokens::Fixed(1)), ..Default::default() }));
    assert!(check_start(&cfg).unwrap_err().contains("for c"));
    // one for all needs a drafter somewhere
    cfg.models = vec![entry("d")];
    assert!(check_start(&cfg).unwrap_err().contains("no served model has a drafter"));
    cfg.draft_tokens = Some(DraftTokens::Off);
    assert_eq!(check_start(&cfg), Ok(()));

    // Direct Qwen3 DSpine narrows from [7, 15] on 1 slot to [7] on 2 slots, and a DFusion seed drops to 0 on 2 slots.
    cfg.draft_tokens = None;
    cfg.models = vec![entry("q3"), entry("glim")];
    let mut df_args = crate::dfusion::Arguments::default();
    df_args.set("--dfusion-file", "/tmp/glim.dfusion".into()).unwrap();
    df_args.set("--dfusion-model", "glim".into()).unwrap();
    cfg.dfusion = Some(df_args.finish().unwrap().unwrap());
    cfg.per_model = vec![
        (
            "q3".into(),
            ModelRunOptions {
                direct_family: Some(ModelFamily::Qwen35Dense),
                parallel: Some(1),
                draft_model: Some(PathBuf::from("/models/q3-dspine")),
                draft_tokens: Some(DraftTokens::Fixed(12)),
                ..Default::default()
            },
        ),
        (
            "glim".into(),
            ModelRunOptions {
                direct_family: Some(ModelFamily::MuseGlimmer),
                parallel: Some(1),
                draft_tokens: Some(DraftTokens::Fixed(7)),
                ..Default::default()
            },
        ),
    ];
    assert_eq!(
        crate::server::draft_tokens::planned_for(&cfg, "q3", false),
        Some(crate::server::draft_tokens::PlannedDrafts {
            kind: "dspine",
            widths: vec![7, 15],
            sampled: true,
            lookup: 0,
            max: 15,
        })
    );
    assert_eq!(
        crate::server::draft_tokens::planned_for(&cfg, "glim", false),
        Some(crate::server::draft_tokens::PlannedDrafts {
            kind: "dfusion",
            widths: vec![15],
            sampled: true,
            lookup: 0,
            max: 15,
        })
    );
    assert_eq!(check_start(&cfg), Ok(()));
    cfg.per_model[0].1.parallel = Some(2);
    assert_eq!(
        crate::server::draft_tokens::planned_for(&cfg, "q3", false).map(|p| p.max),
        Some(7)
    );
    assert!(crate::server::draft_tokens::check_model(&cfg, "q3").unwrap_err().contains("1 to 7"));
    cfg.per_model[0].1.draft_tokens = Some(DraftTokens::Fixed(7));
    cfg.per_model[1].1.parallel = Some(2);
    assert_eq!(crate::server::draft_tokens::planned_for(&cfg, "glim", false), None);
    assert!(crate::server::draft_tokens::check_model(&cfg, "glim").unwrap_err().contains("without a drafter"));
    assert!(check_start(&cfg).unwrap_err().contains("without a drafter"));
    for allowed in [DraftTokens::Auto, DraftTokens::Off] {
        cfg.per_model[1].1.draft_tokens = Some(allowed);
        assert_eq!(crate::server::draft_tokens::check_model(&cfg, "glim"), Ok(()));
        assert_eq!(check_start(&cfg), Ok(()));
    }
}
