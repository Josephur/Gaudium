//! Tests of the Files API's budgets, dates and slow uploads.

use super::*;
use crate::json::JsonValue;

#[test]
fn the_files_one_request_names_share_one_budget() {
    let d = std::env::temp_dir().join(format!("gaudium-files-budget-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let store = FileStore::open(&d, 100, 100, crate::server::file_store::DEFAULT_MAX_FILES).unwrap();
    let f = store
        .create(
            &Owner::everyone(),
            "a.txt",
            None,
            "user_data",
            false,
            b"0123456789",
        )
        .unwrap();
    let r = Resolver {
        store: Some(&store),
        owner: Some(Owner::everyone()),
        left: std::cell::Cell::new(15),
    };
    assert_eq!(r.read(&f.id, "a").unwrap().1, b"0123456789");
    // the same file named again does not fit the 5 bytes left
    let e = r.read(&f.id, "b").unwrap_err();
    assert!(e.contains("together"), "{e}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn responses_input_image_and_input_file_share_one_budget_and_keep_detail() {
    let d = std::env::temp_dir().join(format!(
        "gaudium-files-responses-budget-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    let store = FileStore::open(&d, 4096, 1024, crate::server::file_store::DEFAULT_MAX_FILES)
        .unwrap();
    let img = store
        .create(
            &Owner::everyone(),
            "a.png",
            Some("image/png"),
            "vision",
            false,
            b"\x89PNG\r\n\x1a\n12",
        )
        .unwrap();
    let txt = store
        .create(
            &Owner::everyone(),
            "b.txt",
            Some("text/plain"),
            "user_data",
            false,
            b"0123456789",
        )
        .unwrap();
    assert_eq!((img.bytes, txt.bytes), (10, 10));

    // input_image with file_id preserves detail and drops null image_url
    let mut body = crate::json::parse_json(&format!(
        r#"{{"input":[{{"role":"user","content":[{{"type":"input_image","file_id":"{}","image_url":null,"detail":"high"}}]}}]}}"#,
        img.id
    ))
    .unwrap();
    let r = Resolver {
        store: Some(&store),
        owner: Some(Owner::everyone()),
        left: std::cell::Cell::new(15),
    };
    let told = resolve_responses_with(&r, &mut body).unwrap();
    assert!(told.is_empty(), "{told:?}");
    fn part_at(b: &JsonValue, i: usize, j: usize) -> &JsonValue {
        &b.get("input").unwrap().as_array().unwrap()[i]
            .get("content")
            .unwrap()
            .as_array()
            .unwrap()[j]
    }
    let part = part_at(&body, 0, 0);
    assert_eq!(part.get("type").and_then(JsonValue::as_str), Some("input_image"));
    assert!(
        part.get("image_url")
            .and_then(JsonValue::as_str)
            .is_some_and(|u| u.starts_with("data:image/png;base64,")),
        "{}",
        part.dump()
    );
    assert_eq!(part.get("detail").and_then(JsonValue::as_str), Some("high"));
    assert!(part.get("file_id").is_none());

    // input_image + input_file in the same current turn share one budget (10 + 10 > 15)
    for first_image in [true, false] {
        let p_img = format!(r#"{{"type":"input_image","file_id":"{}"}}"#, img.id);
        let p_txt = format!(r#"{{"type":"input_file","file_id":"{}"}}"#, txt.id);
        let parts = if first_image {
            format!("{p_img},{p_txt}")
        } else {
            format!("{p_txt},{p_img}")
        };
        let mut body = crate::json::parse_json(&format!(
            r#"{{"input":[{{"role":"user","content":[{parts}]}}]}}"#
        ))
        .unwrap();
        let r = Resolver {
            store: Some(&store),
            owner: Some(Owner::everyone()),
            left: std::cell::Cell::new(15),
        };
        let e = resolve_responses_with(&r, &mut body).unwrap_err();
        assert!(e.contains("together"), "{e}");
    }

    // in multi-turn history, the current user turn takes budget first; an older turn's
    // over-budget input_image becomes an unread note instead of blocking the request
    let mut body = crate::json::parse_json(&format!(
        r#"{{"input":[
            {{"role":"user","content":[{{"type":"input_image","file_id":"{}"}}]}},
            {{"role":"assistant","content":"ok"}},
            {{"role":"user","content":[{{"type":"input_image","file_id":"{}"}}]}}
        ]}}"#,
        img.id, img.id
    ))
    .unwrap();
    let r = Resolver {
        store: Some(&store),
        owner: Some(Owner::everyone()),
        left: std::cell::Cell::new(15),
    };
    let told = resolve_responses_with(&r, &mut body).unwrap();
    assert_eq!(told.len(), 1, "{told:?}");
    assert!(told[0].contains("together"), "{told:?}");
    assert_eq!(
        part_at(&body, 0, 0).get("type").and_then(JsonValue::as_str),
        Some("input_text")
    );
    assert_eq!(
        part_at(&body, 2, 0).get("type").and_then(JsonValue::as_str),
        Some("input_image")
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn dates() {
    assert_eq!(rfc3339(0), "1970-01-01T00:00:00Z");
    assert_eq!(rfc3339(1_744_742_244), "2025-04-15T18:37:24Z");
    assert_eq!(rfc3339(951_782_400), "2000-02-29T00:00:00Z");
}

#[test]
fn an_upload_is_cut_off_only_when_it_falls_behind_after_the_grace() {
    let g = Duration::from_secs(30);
    let s = |n| Duration::from_secs(n);
    assert!(!too_slow(0, s(30), g, 1024));
    assert!(!too_slow(10 * 1024, s(40), g, 1024));
    assert!(too_slow(10 * 1024 - 1, s(40), g, 1024));
    assert!(!too_slow(0, s(10_000), g, 0));
    let mut late = Paced {
        inner: &b"abc"[..],
        start: Instant::now() - s(60),
        got: 0,
        rate: 1024,
    };
    let e = late.read(&mut [0u8; 8]).unwrap_err();
    assert!(e.to_string().contains("--files-min-rate-kb"), "{e}");
    let mut early = Paced {
        inner: &b"abc"[..],
        start: Instant::now(),
        got: 0,
        rate: 1024,
    };
    assert_eq!(early.read(&mut [0u8; 8]).unwrap(), 3);
}
