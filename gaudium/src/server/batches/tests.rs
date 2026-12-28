//! Unit tests for batch persistence, restart recovery, cancellation/expiry, and response decoding.

use super::record::{for_each_result, messages_result, new_id, valid_id, JobEnd, Shape};
use super::runner::parse_response;
use super::*;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gaudium-batches-{tag}-{}-{}", std::process::id(), now_secs()));
    let _ = fs::remove_dir_all(&d);
    d
}

fn opts(dir: &Path) -> BatchOptions {
    BatchOptions { dir: Some(dir.to_path_buf()), ..BatchOptions::default() }
}

fn items(n: usize) -> Vec<(String, String, JsonValue)> {
    (0..n)
        .map(|i| (format!("r{i}"), MESSAGES.to_string(), parse_json(&format!("{{\"max_tokens\":{i},\"stream\":false}}")).unwrap()))
        .collect()
}

#[test]
fn a_batch_survives_a_restart_and_reruns_what_was_running() {
    let dir = scratch("restart");
    let owner = Owner::everyone();
    let id = {
        let s = BatchStore::open(opts(&dir)).unwrap();
        let json = s.create(Shape::Messages, &owner, MESSAGES, None, None, items(3)).unwrap();
        let id = parse_json(&json).unwrap().get("id").unwrap().as_str().unwrap().to_string();
        let j = s.next_job(&|_| true).unwrap();
        assert_eq!((j.index, j.body.as_slice()), (0, br#"{"max_tokens":0}"#.as_slice()));
        s.finish_job(&j, JobEnd::Answered { status: 200, body: b"{\"ok\":1}".to_vec() });
        // a second one runs when the server stops
        let j = s.next_job(&|_| true).unwrap();
        assert_eq!(j.index, 1);
        id
    };
    // a result line cut short by the stop is dropped
    let results = dir.join(&id).join("results.jsonl");
    let mut f = OpenOptions::new().append(true).open(&results).unwrap();
    f.write_all(b"{\"i\":1,\"state\":\"succ").unwrap();
    let s = BatchStore::open(opts(&dir)).unwrap();
    {
        let g = s.lock();
        let b = &g.batches[0];
        assert_eq!(b.life.counts().succeeded, 1);
        assert_eq!(b.life.counts().pending, 2);
        assert_eq!(b.custom_ids, vec!["r0", "r1", "r2"]);
    }
    let j = s.next_job(&|_| true).unwrap();
    assert_eq!(j.index, 1);
    s.finish_job(&j, JobEnd::Answered { status: 400, body: b"{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"no\"}}".to_vec() });
    // a request given back runs again
    let j = s.next_job(&|_| true).unwrap();
    s.finish_job(&j, JobEnd::GiveBack);
    let j = s.next_job(&|_| true).unwrap();
    assert_eq!(j.index, 2);
    s.finish_job(&j, JobEnd::Answered { status: 200, body: b"{\"ok\":3}".to_vec() });
    let g = s.lock();
    assert_eq!(g.batches[0].life.phase(), Phase::Ended);
    assert!(g.batches[0].ended_at.is_some());
    let mut lines = Vec::new();
    for_each_result(&results, |i, st, status, body| lines.push(messages_result(&format!("r{i}"), st, status, body)));
    assert_eq!(lines.len(), 3, "{lines:?}");
    assert!(lines[1].contains("\"type\":\"errored\"") && lines[1].contains("invalid_request_error"), "{}", lines[1]);
    assert!(lines[2].contains("\"succeeded\",\"message\":{\"ok\":3}"), "{}", lines[2]);
    drop(g);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cancel_and_expiry_end_pending_requests_and_the_store_is_bounded() {
    let dir = scratch("cancel");
    let owner = Owner::everyone();
    let s = BatchStore::open(opts(&dir)).unwrap();
    let json = s.create(Shape::Messages, &owner, MESSAGES, None, None, items(3)).unwrap();
    let id = parse_json(&json).unwrap().get("id").unwrap().as_str().unwrap().to_string();
    // only a model that may run is taken
    assert!(s.next_job(&|_| false).is_none());
    let _running = s.next_job(&|_| true).unwrap();
    let c = parse_json(&s.cancel(&owner, &id, Shape::Messages).unwrap()).unwrap();
    assert_eq!(c.get("processing_status").and_then(JsonValue::as_str), Some("canceling"));
    assert!(s.cancel_requested(&id));
    // cancel is idempotent, and another owner sees nothing
    assert!(s.cancel(&owner, &id, Shape::Messages).is_some());
    assert!(s.cancel(&Owner::of_key("other"), &id, Shape::Messages).is_none());
    assert!(s.cancel(&owner, &id, Shape::OpenAi).is_none());
    assert_eq!(s.delete(&owner, &id, Shape::Messages), Err(true));
    // a restart while the canceled batch still ran a request ends that request canceled
    drop(s);
    let s = BatchStore::open(opts(&dir)).unwrap();
    assert_eq!(s.lock().batches[0].life.phase(), Phase::Ended);
    {
        let g = s.lock();
        let c = g.batches[0].life.counts();
        assert_eq!((c.canceled, c.pending, c.running), (3, 0, 0));
        assert_eq!(g.batches[0].status(), "ended");
    }
    // expiry
    let json = s.create(Shape::Messages, &owner, MESSAGES, None, None, items(2)).unwrap();
    let id2 = parse_json(&json).unwrap().get("id").unwrap().as_str().unwrap().to_string();
    s.sweep(now_secs() + EXPIRY_SECS + 1, None);
    {
        let g = s.lock();
        let b = g.batches.iter().find(|b| b.id == id2).unwrap();
        assert_eq!(b.life.counts().expired, 2);
    }
    // past the keep, an ended batch is removed
    s.sweep(now_secs() + EXPIRY_SECS + DEFAULT_KEEP_DAYS * 86_400 + 10, None);
    assert_eq!(s.count(), 0);
    assert_eq!(s.usage().0, 0);
    assert!(fs::read_dir(&dir).unwrap().next().is_none());
    // the bounds, refused with the numbers
    let small = BatchStore::open(BatchOptions { quota_bytes: 1500, max_requests: 4, max_input_bytes: 300, ..opts(&dir) }).unwrap();
    let e = small.create(Shape::Messages, &owner, MESSAGES, None, None, items(5)).unwrap_err();
    assert!(e.0 == 413 && e.1.contains("at most 4"), "{e:?}");
    let big: Vec<_> = (0..3).map(|i| (format!("r{i}"), MESSAGES.to_string(), JsonValue::Str("x".repeat(200)))).collect();
    let e = small.create(Shape::Messages, &owner, MESSAGES, None, None, big).unwrap_err();
    assert!(e.0 == 413 && e.1.contains("300 bytes"), "{e:?}");
    small.create(Shape::Messages, &owner, MESSAGES, None, None, items(1)).unwrap();
    let e = small.create(Shape::Messages, &owner, MESSAGES, None, None, items(1)).unwrap_err();
    assert!(e.0 == 413 && e.1.contains("of 1500 bytes"), "{e:?}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn handler_output_is_read_back_plain_or_chunked() {
    let (s, b) = parse_response(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 2\r\n\r\n{}");
    assert_eq!((s, b.as_slice()), (400, b"{}".as_slice()));
    let (s, b) = parse_response(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n");
    assert_eq!((s, b.as_slice()), (200, b"abcde".as_slice()));
    assert_eq!(parse_response(b"").0, 500);
    assert!(valid_id(&new_id(Shape::Messages)) && valid_id(&new_id(Shape::OpenAi)));
    assert!(!valid_id("msgbatch_../../etc") && !valid_id("x"));
}
