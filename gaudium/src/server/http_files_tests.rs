//! The Files API and `file_id` sources over real sockets (a child of `http_tests`, whose
//! harness it uses).

use super::*;

fn tmp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gaudium-http-files-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    d
}

/// `h` with a file store in `dir` (`quota` bytes, files up to `cap`) and the API key `key`.
fn with_files(h: Harness, dir: &Path, quota: u64, cap: u64, key: Option<&str>) -> Harness {
    with_files_max(h, dir, quota, cap, file_store::DEFAULT_MAX_FILES, key)
}

/// As [`with_files`], holding at most `max_files` files.
fn with_files_max(
    h: Harness,
    dir: &Path,
    quota: u64,
    cap: u64,
    max_files: u64,
    key: Option<&str>,
) -> Harness {
    let Harness {
        state,
        replies,
        prompts,
        images,
        tier,
    } = h;
    let mut st = Arc::try_unwrap(state)
        .ok()
        .expect("the harness owns its state");
    st.files = Some(Arc::new(
        file_store::FileStore::open(dir, quota, cap, max_files).unwrap(),
    ));
    st.cfg.api_key = key.map(str::to_string);
    Harness {
        state: Arc::new(st),
        replies,
        prompts,
        images,
        tier,
    }
}

const BOUNDARY: &str = "----gaudiumtest7d1";

/// A multipart body of `(field, file name, content type, bytes)` parts.
fn multipart(parts: &[(&str, Option<&str>, Option<&str>, &[u8])]) -> Vec<u8> {
    let mut b = Vec::new();
    for (name, filename, ct, data) in parts {
        b.extend_from_slice(
            format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"").as_bytes(),
        );
        if let Some(f) = filename {
            b.extend_from_slice(format!("; filename=\"{f}\"").as_bytes());
        }
        b.extend_from_slice(b"\r\n");
        if let Some(t) = ct {
            b.extend_from_slice(format!("Content-Type: {t}\r\n").as_bytes());
        }
        b.extend_from_slice(b"\r\n");
        b.extend_from_slice(data);
        b.extend_from_slice(b"\r\n");
    }
    b.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    b
}

/// One request with `headers` (lines without the final CRLF) and `body`: `(status, head, body)`.
fn send(
    state: &Arc<AppState>,
    method: &str,
    path: &str,
    headers: &str,
    body: &[u8],
) -> (u16, String, String) {
    let addr = serve(state, 1);
    let mut c = TcpStream::connect(addr).unwrap();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n");
    if !headers.is_empty() {
        req.push_str(headers);
        req.push_str("\r\n");
    }
    req.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
    c.write_all(req.as_bytes()).unwrap();
    c.write_all(body).unwrap();
    let mut raw = Vec::new();
    let _ = c.read_to_end(&mut raw);
    split_response(&raw)
}

fn upload(
    state: &Arc<AppState>,
    headers: &str,
    parts: &[(&str, Option<&str>, Option<&str>, &[u8])],
) -> (u16, JsonValue) {
    let ct = format!("Content-Type: multipart/form-data; boundary={BOUNDARY}");
    let h = if headers.is_empty() {
        ct
    } else {
        format!("{headers}\r\n{ct}")
    };
    let (status, _, body) = send(state, "POST", "/v1/files", &h, &multipart(parts));
    (
        status,
        json::parse_json(&body).unwrap_or_else(|e| panic!("{e}: {body}")),
    )
}

fn get_json(state: &Arc<AppState>, method: &str, path: &str, headers: &str) -> (u16, JsonValue) {
    let (status, _, body) = send(state, method, path, headers, b"");
    (
        status,
        json::parse_json(&body).unwrap_or_else(|e| panic!("{e}: {body}")),
    )
}

const ANTHROPIC: &str = "anthropic-version: 2023-06-01";

#[test]
fn files_api_in_the_openai_shape() {
    let dir = tmp_dir("openai");
    let h = with_files(harness(), &dir, 1 << 20, 1 << 16, None);
    let st = &h.state;
    let line = b"{\"custom_id\":\"a\"}\n";
    let (status, f) = upload(
        st,
        "",
        &[
            ("purpose", None, None, b"batch"),
            (
                "file",
                Some("in.jsonl"),
                Some("application/octet-stream"),
                line,
            ),
        ],
    );
    assert_eq!(status, 200, "{}", f.dump());
    let id = s(&f, &["id"]).to_string();
    assert!(id.starts_with("file-"));
    assert_eq!(
        (
            s(&f, &["object"]),
            s(&f, &["filename"]),
            s(&f, &["purpose"])
        ),
        ("file", "in.jsonl", "batch")
    );
    assert_eq!(at(&f, &["bytes"]).as_u64(), Some(line.len() as u64));
    assert!(at(&f, &["created_at"]).as_u64().unwrap() > 1_700_000_000);
    // a second file, purpose first or last: both work
    let (status, g) = upload(
        st,
        "",
        &[
            ("file", Some("notes.txt"), None, b"hello"),
            ("purpose", None, None, b"user_data"),
        ],
    );
    assert_eq!(status, 200, "{}", g.dump());
    let id2 = s(&g, &["id"]).to_string();

    // list: newest first by default, purpose filter, paging by `after`
    let (status, l) = get_json(st, "GET", "/v1/files", "");
    assert_eq!(status, 200);
    assert_eq!(s(&l, &["object"]), "list");
    let ids: Vec<&str> = at(&l, &["data"])
        .as_array()
        .unwrap()
        .iter()
        .map(|m| s(m, &["id"]))
        .collect();
    assert_eq!(ids, [id2.as_str(), id.as_str()]);
    assert_eq!(at(&l, &["has_more"]).as_bool(), Some(false));
    let (_, l) = get_json(st, "GET", "/v1/files?purpose=batch", "");
    assert_eq!(at(&l, &["data"]).as_array().unwrap().len(), 1);
    let (_, l) = get_json(st, "GET", "/v1/files?order=asc&limit=1", "");
    assert_eq!(
        (s(&l, &["first_id"]), s(&l, &["last_id"])),
        (id.as_str(), id.as_str())
    );
    assert_eq!(at(&l, &["has_more"]).as_bool(), Some(true));
    let (_, l) = get_json(
        st,
        "GET",
        &format!("/v1/files?order=asc&limit=1&after={id}"),
        "",
    );
    assert_eq!(s(&l, &["first_id"]), id2);
    assert_eq!(at(&l, &["has_more"]).as_bool(), Some(false));

    // retrieve, content, delete
    let (status, m) = get_json(st, "GET", &format!("/v1/files/{id}"), "");
    assert_eq!((status, s(&m, &["id"])), (200, id.as_str()));
    let (status, head, body) = send(st, "GET", &format!("/v1/files/{id}/content"), "", b"");
    assert_eq!(status, 200);
    assert!(head.contains("content-type: application/jsonl"), "{head}");
    assert_eq!(body.as_bytes(), line);
    let (status, d) = get_json(st, "DELETE", &format!("/v1/files/{id}"), "");
    assert_eq!(status, 200);
    assert_eq!(
        (
            s(&d, &["id"]),
            s(&d, &["object"]),
            at(&d, &["deleted"]).as_bool()
        ),
        (id.as_str(), "file", Some(true))
    );
    let (status, e) = get_json(st, "GET", &format!("/v1/files/{id}"), "");
    assert_eq!(status, 404, "{}", e.dump());
    let (status, _) = get_json(st, "DELETE", &format!("/v1/files/{id}"), "");
    assert_eq!(status, 404);

    // refusals: no purpose, an unknown one, an expiry, no file part, not multipart
    let (status, e) = upload(st, "", &[("file", Some("x"), None, b"x")]);
    assert_eq!(status, 400);
    assert!(s(&e, &["error", "message"]).contains("'purpose' is required"));
    let (status, e) = upload(
        st,
        "",
        &[
            ("purpose", None, None, b"nonsense"),
            ("file", Some("x"), None, b"x"),
        ],
    );
    assert_eq!(status, 400);
    assert!(s(&e, &["error", "message"]).contains("unknown purpose"));
    let (status, e) = upload(
        st,
        "",
        &[
            ("purpose", None, None, b"batch"),
            ("expires_after[seconds]", None, None, b"3600"),
            ("file", Some("x"), None, b"x"),
        ],
    );
    assert_eq!(status, 400);
    assert!(s(&e, &["error", "message"]).contains("expiry is not supported"));
    let (status, e) = upload(st, "", &[("purpose", None, None, b"batch")]);
    assert_eq!(status, 400);
    assert!(s(&e, &["error", "message"]).contains("needs a 'file' part"));
    let (status, _, body) = send(
        st,
        "POST",
        "/v1/files",
        "Content-Type: application/json",
        b"{}",
    );
    assert_eq!(status, 400);
    assert!(body.contains("multipart/form-data"), "{body}");
    let _ = fs::remove_dir_all(&dir);
}

/// A download under way when the server stops is sent whole; an event stream does not hold the process.
#[test]
fn a_stop_waits_for_a_download_and_for_no_event_stream() {
    let dir = tmp_dir("stop");
    let h = with_files(harness(), &dir, 1 << 30, 1 << 30, None);
    // (more than the buffers of a connection take)
    let bytes: Vec<u8> = (0..32u32 << 20).map(|i| b'a' + (i % 26) as u8).collect();
    let (status, file) = upload(&h.state, "", &[("purpose", None, None, b"user_data"), ("file", Some("a.txt"), Some("text/plain"), &bytes)]);
    assert_eq!(status, 200, "{}", file.dump());
    let ask = |path: &str| {
        let mut c = TcpStream::connect(serve(&h.state, 1)).unwrap();
        write!(c, "GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
        let mut first = [0; 16];
        c.read_exact(&mut first).unwrap();
        assert!(first.starts_with(b"HTTP/1.1 200"), "{path}");
        (c, first.to_vec())
    };
    let _events = ask("/gaudium/events");
    // (what a stop allows its replies counts from here: a loaded machine may take longer than that for a file)
    let stopped = Instant::now() + WAIT;
    assert_eq!(h.state.fault_exit.answered(stopped), 0);
    let (mut c, mut got) = ask(&format!("/v1/files/{}/content", s(&file, &["id"])));
    thread::scope(|scope| {
        let stop = scope.spawn(|| h.state.fault_exit.answered(stopped));
        thread::sleep(Duration::from_millis(100));
        assert!(!stop.is_finished(), "the process would end with half a file sent");
        c.read_to_end(&mut got).unwrap();
        assert_eq!(stop.join().unwrap(), 0);
    });
    assert!(got.ends_with(&bytes));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn files_api_in_the_messages_shape() {
    let dir = tmp_dir("messages");
    let h = with_files(harness(), &dir, 1 << 20, 1 << 16, None);
    let st = &h.state;
    let mut ids = Vec::new();
    for (i, name) in ["a.txt", "b.txt", "c.txt"].iter().enumerate() {
        let (status, f) = upload(
            st,
            ANTHROPIC,
            &[(
                "file",
                Some(name),
                Some("text/plain"),
                format!("text {i}").as_bytes(),
            )],
        );
        assert_eq!(status, 200, "{}", f.dump());
        assert_eq!(
            (
                s(&f, &["type"]),
                s(&f, &["filename"]),
                s(&f, &["mime_type"])
            ),
            ("file", *name, "text/plain")
        );
        assert_eq!(at(&f, &["size_bytes"]).as_u64(), Some(6));
        assert_eq!(at(&f, &["downloadable"]).as_bool(), Some(false));
        let created = s(&f, &["created_at"]);
        assert!(
            created.len() == 20 && created.ends_with('Z') && created.as_bytes()[10] == b'T',
            "{created}"
        );
        ids.push(s(&f, &["id"]).to_string());
    }
    // the stable list: newest first, `limit` and `page`
    let (status, l) = get_json(st, "GET", "/v1/files?limit=2", ANTHROPIC);
    assert_eq!(status, 200);
    let got: Vec<&str> = at(&l, &["data"])
        .as_array()
        .unwrap()
        .iter()
        .map(|m| s(m, &["id"]))
        .collect();
    assert_eq!(got, [ids[2].as_str(), ids[1].as_str()]);
    let next = s(&l, &["next_page"]).to_string();
    assert_eq!(next, format!("page_{}", ids[1]));
    let (_, l) = get_json(
        st,
        "GET",
        &format!("/v1/files?limit=2&page={next}"),
        ANTHROPIC,
    );
    let got: Vec<&str> = at(&l, &["data"])
        .as_array()
        .unwrap()
        .iter()
        .map(|m| s(m, &["id"]))
        .collect();
    assert_eq!(got, [ids[0].as_str()]);
    assert_eq!(at(&l, &["next_page"]), &JsonValue::Null);
    let (_, l) = get_json(
        st,
        "GET",
        &format!("/v1/files?ids={},{}", ids[0], ids[2]),
        ANTHROPIC,
    );
    assert_eq!(at(&l, &["data"]).as_array().unwrap().len(), 2);
    // the legacy beta pages by ids and says has_more
    let legacy = "anthropic-beta: files-api-2025-04-14";
    let (_, l) = get_json(st, "GET", "/v1/files?limit=1", legacy);
    assert_eq!(
        (s(&l, &["first_id"]), at(&l, &["has_more"]).as_bool()),
        (ids[2].as_str(), Some(true))
    );
    let (_, l) = get_json(
        st,
        "GET",
        &format!("/v1/files?limit=1&before_id={}", ids[0]),
        legacy,
    );
    assert_eq!(s(&l, &["first_id"]), ids[1]);
    assert_eq!(at(&l, &["has_more"]).as_bool(), Some(true));
    // metadata; uploads are not downloadable in this shape, the server's own files are
    let (status, m) = get_json(st, "GET", &format!("/v1/files/{}", ids[0]), ANTHROPIC);
    assert_eq!((status, s(&m, &["id"])), (200, ids[0].as_str()));
    let (status, e) = get_json(
        st,
        "GET",
        &format!("/v1/files/{}/content", ids[0]),
        ANTHROPIC,
    );
    assert_eq!(status, 400);
    assert_eq!(
        s(&e, &["error", "details", "error_code"]),
        "file_not_downloadable"
    );
    let own = st
        .files
        .as_ref()
        .unwrap()
        .create(
            &file_store::Owner::everyone(),
            "out.jsonl",
            None,
            "batch_output",
            true,
            b"{}\n",
        )
        .unwrap();
    let (status, _, body) = send(
        st,
        "GET",
        &format!("/v1/files/{}/content", own.id),
        ANTHROPIC,
        b"",
    );
    assert_eq!((status, body.as_str()), (200, "{}\n"));
    // delete
    let (status, d) = get_json(st, "DELETE", &format!("/v1/files/{}", ids[0]), ANTHROPIC);
    assert_eq!(status, 200);
    assert_eq!(
        (s(&d, &["id"]), s(&d, &["type"])),
        (ids[0].as_str(), "file_deleted")
    );
    let (status, e) = get_json(st, "GET", &format!("/v1/files/{}", ids[0]), ANTHROPIC);
    assert_eq!(
        (status, s(&e, &["type"]), s(&e, &["error", "type"])),
        (404, "error", "not_found_error")
    );
    // one store for both shapes
    let (status, m) = get_json(st, "GET", &format!("/v1/files/{}", ids[1]), "");
    assert_eq!(
        (status, s(&m, &["object"]), s(&m, &["purpose"])),
        (200, "file", "user_data")
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn uploads_of_no_bytes_stop_at_the_file_count() {
    let dir = tmp_dir("count");
    let h = with_files_max(harness(), &dir, 10, 10, 5, None);
    let st = &h.state;
    let part = |data: &'static [u8]| {
        [
            ("purpose", None, None, &b"batch"[..]),
            ("file", Some("f"), None, data),
        ]
    };
    // the quota is full; files of no bytes still fit it, up to the file count
    assert_eq!(upload(st, "", &part(&[b'x'; 10])).0, 200);
    for _ in 0..4 {
        assert_eq!(upload(st, "", &part(b"")).0, 200);
    }
    for _ in 0..20 {
        let (status, e) = upload(st, "", &part(b""));
        assert_eq!(status, 400, "{}", e.dump());
        let msg = s(&e, &["error", "message"]);
        assert!(
            msg.contains("holds 5 files") && msg.contains("--files-max-count"),
            "{msg}"
        );
        let (status, _) = upload(st, ANTHROPIC, &[("file", Some("f"), None, b"")]);
        assert_eq!(status, 400);
    }
    let (_, list) = get_json(st, "GET", "/v1/files", "");
    assert_eq!(list.get("data").and_then(|d| d.as_array()).map(|a| a.len()), Some(5));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn uploads_past_the_cap_or_the_quota_are_refused_with_their_numbers() {
    let dir = tmp_dir("quota");
    let h = with_files(harness(), &dir, 20, 15, None);
    let st = &h.state;
    let part = |data: &'static [u8]| {
        [
            ("purpose", None, None, &b"batch"[..]),
            ("file", Some("f"), None, data),
        ]
    };
    let (status, e) = upload(st, "", &part(&[b'x'; 16]));
    assert_eq!(status, 413, "{}", e.dump());
    assert!(s(&e, &["error", "message"]).contains("limit of 15 bytes per file"));
    let (status, _) = upload(st, "", &part(&[b'x'; 15]));
    assert_eq!(status, 200);
    let (status, e) = upload(st, "", &part(&[b'x'; 6]));
    assert_eq!(status, 400);
    let msg = s(&e, &["error", "message"]);
    assert!(
        msg.contains("more than 5 bytes")
            && msg.contains(
                "15 of 20 bytes are in use or reserved by uploads in progress, and 5 are free"
            ),
        "{msg}"
    );
    let (status, e) = upload(st, ANTHROPIC, &[("file", Some("f"), None, &[b'x'; 6])]);
    assert_eq!(status, 400);
    assert_eq!(
        s(&e, &["error", "details", "error_code"]),
        "storage_quota_exceeded"
    );
    // exactly the free bytes fit, sent as a chunked body with Expect: 100-continue
    let body = multipart(&part(&[b'y'; 5]));
    let addr = serve(st, 1);
    let mut c = TcpStream::connect(addr).unwrap();
    write!(
        c,
        "POST /v1/files HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary={BOUNDARY}\r\nExpect: 100-continue\r\nTransfer-Encoding: chunked\r\n\r\n"
    )
    .unwrap();
    for chunk in body.chunks(7) {
        write!(c, "{:x}\r\n", chunk.len()).unwrap();
        c.write_all(chunk).unwrap();
        c.write_all(b"\r\n").unwrap();
    }
    c.write_all(b"0\r\n\r\n").unwrap();
    let mut raw = Vec::new();
    let _ = c.read_to_end(&mut raw);
    let rest = raw
        .strip_prefix(b"HTTP/1.1 100 Continue\r\n\r\n".as_slice())
        .expect("a 100 Continue first");
    let (status, _, text) = split_response(rest);
    assert_eq!(status, 200, "{text}");
    assert_eq!(st.files.as_ref().unwrap().usage(), (20, 0, 20));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn files_belong_to_their_key_and_outlive_a_restart() {
    let dir = tmp_dir("owner");
    let h = with_files(harness(), &dir, 1 << 20, 1 << 16, Some("k1"));
    let st = &h.state;
    let key = "Authorization: Bearer k1";
    let (status, _) = upload(
        st,
        "",
        &[
            ("purpose", None, None, b"batch"),
            ("file", Some("f"), None, b"x"),
        ],
    );
    assert_eq!(status, 401);
    let (status, mine) = upload(
        st,
        key,
        &[
            ("purpose", None, None, b"batch"),
            ("file", Some("mine.txt"), None, b"mine"),
        ],
    );
    assert_eq!(status, 200);
    let mine = s(&mine, &["id"]).to_string();
    let theirs = st
        .files
        .as_ref()
        .unwrap()
        .create(
            &file_store::Owner::of_key("another key"),
            "theirs.txt",
            None,
            "batch",
            false,
            b"theirs",
        )
        .unwrap();
    for (m, p) in [
        ("GET", format!("/v1/files/{}", theirs.id)),
        ("GET", format!("/v1/files/{}/content", theirs.id)),
        ("DELETE", format!("/v1/files/{}", theirs.id)),
    ] {
        let (status, _, body) = send(st, m, &p, key, b"");
        assert_eq!(status, 404, "{m} {p}: {body}");
    }
    let (_, l) = get_json(st, "GET", "/v1/files", "x-api-key: k1");
    let ids: Vec<&str> = at(&l, &["data"])
        .as_array()
        .unwrap()
        .iter()
        .map(|m| s(m, &["id"]))
        .collect();
    assert_eq!(ids, [mine.as_str()]);
    // a restart: the store is read back from its directory
    drop(h);
    let h = with_files(harness(), &dir, 1 << 20, 1 << 16, Some("k1"));
    let (status, _, body) = send(
        &h.state,
        "GET",
        &format!("/v1/files/{mine}/content"),
        key,
        b"",
    );
    assert_eq!((status, body.as_str()), (200, "mine"));
    assert_eq!(h.state.files.as_ref().unwrap().usage().0, 4 + 6);
    let _ = fs::remove_dir_all(&dir);
}

/// The ids of the files a `GET /v1/files` with `headers` lists.
fn listed(st: &Arc<AppState>, headers: &str) -> Vec<String> {
    let (status, l) = get_json(st, "GET", "/v1/files", headers);
    assert_eq!(status, 200, "{headers}");
    at(&l, &["data"])
        .as_array()
        .unwrap()
        .iter()
        .map(|m| s(m, &["id"]).to_string())
        .collect()
}

#[test]
fn files_belong_to_the_key_that_let_the_request_in() {
    let dir = tmp_dir("credential");
    let h = with_files(harness(), &dir, 1 << 20, 1 << 16, Some("k1"));
    let st = &h.state;
    // the configured key as x-api-key, a Bearer token that is not it
    let both = "x-api-key: k1\r\nAuthorization: Bearer wrong";
    let (status, up) = upload(
        st,
        both,
        &[
            ("purpose", None, None, b"batch"),
            ("file", Some("mine.txt"), None, b"mine"),
        ],
    );
    assert_eq!(status, 200, "{up:?}");
    let mine = s(&up, &["id"]).to_string();
    // the key alone, in either header, sees, reads and deletes it
    for key in ["x-api-key: k1", "Authorization: Bearer k1", both] {
        assert_eq!(listed(st, key), [mine.as_str()], "{key}");
        let (status, _, body) = send(st, "GET", &format!("/v1/files/{mine}/content"), key, b"");
        assert_eq!((status, body.as_str()), (200, "mine"), "{key}");
    }
    let (status, _, body) = send(
        st,
        "DELETE",
        &format!("/v1/files/{mine}"),
        "x-api-key: k1",
        b"",
    );
    assert_eq!(status, 200, "{body}");
    assert!(listed(st, "x-api-key: k1").is_empty());

    // files under a key the server no longer has (rotated), and under no key
    let store = st.files.as_ref().unwrap();
    let old = store
        .create(
            &file_store::Owner::of_key("old"),
            "old.txt",
            None,
            "batch",
            false,
            b"old",
        )
        .unwrap();
    let open = store
        .create(
            &file_store::Owner::everyone(),
            "open.txt",
            None,
            "batch",
            false,
            b"open",
        )
        .unwrap();
    // a wrong key, alone or beside the configured one, never selects their namespace
    for wrong in [
        "Authorization: Bearer old",
        "x-api-key: old",
        "Authorization: Bearer ",
    ] {
        let (status, _) = upload(st, wrong, &[("file", Some("f"), None, b"x")]);
        assert_eq!(status, 401, "{wrong}");
        for id in [&old.id, &open.id] {
            for (m, p) in [
                ("GET", "/v1/files".to_string()),
                ("GET", format!("/v1/files/{id}")),
                ("GET", format!("/v1/files/{id}/content")),
                ("DELETE", format!("/v1/files/{id}")),
            ] {
                let (status, _, body) = send(st, m, &p, wrong, b"");
                assert_eq!(status, 401, "{wrong}: {m} {p}: {body}");
            }
        }
    }
    for mixed in [
        "x-api-key: k1\r\nAuthorization: Bearer old",
        "x-api-key: old\r\nAuthorization: Bearer k1",
    ] {
        assert!(listed(st, mixed).is_empty(), "{mixed}");
        for id in [&old.id, &open.id] {
            for (m, p) in [
                ("GET", format!("/v1/files/{id}")),
                ("GET", format!("/v1/files/{id}/content")),
                ("DELETE", format!("/v1/files/{id}")),
            ] {
                let (status, _, body) = send(st, m, &p, mixed, b"");
                assert_eq!(status, 404, "{mixed}: {m} {p}: {body}");
            }
        }
        let (status, up) = upload(
            st,
            mixed,
            &[
                ("purpose", None, None, b"batch"),
                ("file", Some("k1.txt"), None, b"k1"),
            ],
        );
        assert_eq!(status, 200, "{up:?}");
        let id = s(&up, &["id"]).to_string();
        assert_eq!(listed(st, "x-api-key: k1"), [id.as_str()], "{mixed}");
        let (status, _, _) = send(
            st,
            "DELETE",
            &format!("/v1/files/{id}"),
            "x-api-key: k1",
            b"",
        );
        assert_eq!(status, 200);
    }
    // the files under the old key and under none are still there, for their owners
    assert_eq!(
        store
            .get(&file_store::Owner::of_key("old"), &old.id)
            .unwrap()
            .id,
        old.id
    );
    assert_eq!(
        store
            .get(&file_store::Owner::everyone(), &open.id)
            .unwrap()
            .id,
        open.id
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_files_api_is_off_without_a_directory() {
    let h = harness();
    let (status, e) = upload(
        &h.state,
        "",
        &[
            ("purpose", None, None, b"batch"),
            ("file", Some("f"), None, b"x"),
        ],
    );
    assert_eq!(status, 404);
    assert!(s(&e, &["error", "message"]).contains("--files-dir"));
    let (status, _, body) = send(&h.state, "GET", "/v1/files", ANTHROPIC, b"");
    assert_eq!(status, 404);
    assert!(
        body.contains("--files-dir") && body.contains("\"type\":\"error\""),
        "{body}"
    );
    // a client waiting for 100 Continue gets the refusal without sending its body
    let addr = serve(&h.state, 1);
    let mut c = TcpStream::connect(addr).unwrap();
    c.set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .unwrap();
    write!(
        c,
        "POST /v1/files HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary={BOUNDARY}\r\nExpect: 100-continue\r\nContent-Length: 100000\r\n\r\n"
    )
    .unwrap();
    let mut raw = Vec::new();
    let _ = c.read_to_end(&mut raw);
    let (status, _, text) = split_response(&raw);
    assert_eq!(status, 404, "{text}");
    let req = r#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":[{"type":"document","source":{"type":"file","file_id":"file-000000000000000000000000"}}]}]}"#;
    let (status, text) = h.post("/v1/messages", req);
    assert_eq!(status, 400);
    assert!(
        text.contains("file_id sources need the Files API"),
        "{text}"
    );
    let msg_img = r#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"file","file_id":"file-000000000000000000000000"}}]}]}"#;
    let (status, text) = h.post("/v1/messages", msg_img);
    assert_eq!(status, 400, "{text}");
    assert!(
        text.contains("file_id sources need the Files API") && text.contains("--files-dir"),
        "{text}"
    );
    let resp_img = r#"{"input":[{"role":"user","content":[{"type":"input_image","file_id":"file-000000000000000000000000"}]}]}"#;
    let (status, text) = h.post("/v1/responses", resp_img);
    assert_eq!(status, 400, "{text}");
    assert!(
        text.contains("file_id sources need the Files API")
            && text.contains("--files-dir")
            && !text.contains("keeps no files"),
        "{text}"
    );
}

/// A minimal valid RGB PNG of `w` x `h` pixels with solid colour `rgb` (uncompressed zlib stored
/// blocks), so uploads exercise real PNG sniffing and decoding.
fn png_bytes(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(crc & 1));
            }
        }
        !crc
    }
    fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], body: &[u8]) {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(body);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }
    let mut raw = Vec::with_capacity(h as usize * (1 + w as usize * 3));
    for _ in 0..h {
        raw.push(0); // filter type None
        for _ in 0..w {
            raw.extend_from_slice(&rgb);
        }
    }
    let mut zlib = vec![0x78, 0x01];
    let mut blocks = raw.chunks(65535).peekable();
    while let Some(block) = blocks.next() {
        zlib.push(u8::from(blocks.peek().is_none()));
        let len = block.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &raw {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    zlib.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB, no interlace
    let mut out = Vec::from(b"\x89PNG\r\n\x1a\n".as_slice());
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &zlib);
    chunk(&mut out, b"IEND", &[]);
    out
}

/// The bytes of the synthetic image `image_url` makes.
fn image_bytes(w: usize, hgt: usize, k: usize) -> Vec<u8> {
    let url = image_url(w, hgt, k);
    crate::vision::media::base64_decode(url.split_once(',').unwrap().1).unwrap()
}

#[test]
fn file_ids_in_messages_image_and_document_blocks() {
    let dir = tmp_dir("msg-sources");
    let h = with_files(vision_harness(4096, 4096), &dir, 1 << 22, 1 << 21, None);
    let st = &h.state;
    let img = image_bytes(256, 256, 3);
    let (status, f) = upload(
        st,
        ANTHROPIC,
        &[(
            "file",
            Some("shot.ppm"),
            Some("image/x-portable-pixmap"),
            &img,
        )],
    );
    assert_eq!(status, 200, "{}", f.dump());
    let img_id = s(&f, &["id"]).to_string();
    let (_, f) = upload(
        st,
        ANTHROPIC,
        &[(
            "file",
            Some("notes.txt"),
            Some("text/plain"),
            b"The launch code is 1234.",
        )],
    );
    let doc_id = s(&f, &["id"]).to_string();
    let (_, f) = upload(
        st,
        ANTHROPIC,
        &[("file", Some("paper.pdf"), None, b"%PDF-1.7 not really")],
    );
    let pdf_id = s(&f, &["id"]).to_string();

    h.script("Seen.");
    let body = format!(
        r#"{{"model":"vl","max_tokens":64,"messages":[{{"role":"user","content":[{{"type":"document","title":"Notes","source":{{"type":"file","file_id":"{doc_id}"}}}},{{"type":"image","source":{{"type":"file","file_id":"{img_id}"}}}},{{"type":"text","text":"What is this?"}}]}}]}}"#
    );
    let (status, text) = h.post("/v1/messages", &body);
    assert_eq!(status, 200, "{text}");
    let prompt = h.last_prompt();
    assert!(
        prompt.contains("Notes\n\nThe launch code is 1234.<|vision_start|>"),
        "{prompt}"
    );
    assert_eq!(prompt.matches("<|image_pad|>").count(), 64);
    // the same tower input as the image sent inline
    assert_eq!(
        h.images.lock().unwrap().last().unwrap(),
        &vec![(16, 16, 256 * 1536)]
    );
    let (status, text) = h.post("/v1/messages/count_tokens", &body);
    assert_eq!(status, 200, "{text}");

    // a text file is not an image; a PDF takes the path of an inline PDF; unknown ids are refused
    let as_image = format!(
        r#"{{"model":"vl","max_tokens":8,"messages":[{{"role":"user","content":[{{"type":"image","source":{{"type":"file","file_id":"{doc_id}"}}}}]}}]}}"#
    );
    let (status, text) = h.post("/v1/messages", &as_image);
    assert_eq!(status, 400);
    assert!(text.contains("is text/plain, not an image"), "{text}");
    let pdf = format!(
        r#"{{"model":"vl","max_tokens":8,"messages":[{{"role":"user","content":[{{"type":"document","source":{{"type":"file","file_id":"{pdf_id}"}}}}]}}]}}"#
    );
    let inline_pdf = r#"{"model":"vl","max_tokens":8,"messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0xLjcgbm90IHJlYWxseQ=="}}]}]}"#;
    let (status, by_id) = h.post("/v1/messages", &pdf);
    let (status_inline, inline) = h.post("/v1/messages", inline_pdf);
    assert_eq!(status, status_inline, "{by_id} / {inline}");
    if status != 200 {
        assert_eq!(by_id, inline);
    }
    let missing = r#"{"model":"vl","max_tokens":8,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"file","file_id":"file-00000000ffff000000000000"}}]}]}"#;
    let (status, text) = h.post("/v1/messages", missing);
    assert_eq!(status, 400);
    assert!(text.contains("not found"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn file_ids_in_chat_file_parts() {
    let dir = tmp_dir("chat-sources");
    let h = with_files(vision_harness(4096, 4096), &dir, 1 << 22, 1 << 21, None);
    let st = &h.state;
    let (_, f) = upload(
        st,
        "",
        &[
            ("purpose", None, None, b"user_data"),
            ("file", Some("notes.txt"), None, b"Remember the milk."),
        ],
    );
    let txt = s(&f, &["id"]).to_string();
    let img = image_bytes(256, 256, 1);
    let (_, f) = upload(
        st,
        "",
        &[
            ("purpose", None, None, b"vision"),
            ("file", Some("x.ppm"), Some("image/x-portable-pixmap"), &img),
        ],
    );
    let pic = s(&f, &["id"]).to_string();
    h.script("Noted.");
    let body = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"file","file":{{"file_id":"{txt}"}}}},{{"type":"file","file":{{"file_id":"{pic}"}}}},{{"type":"text","text":" What now?"}}]}}]}}"#
    );
    let (status, text) = h.post("/v1/chat/completions", &body);
    assert_eq!(status, 200, "{text}");
    let prompt = h.last_prompt();
    assert!(
        prompt.contains("Remember the milk.<|vision_start|>"),
        "{prompt}"
    );
    assert!(prompt.contains("<|vision_end|> What now?"), "{prompt}");
    assert_eq!(
        h.images.lock().unwrap().last().unwrap(),
        &vec![(16, 16, 256 * 1536)]
    );
    // an id of another shape's upload works too; an unknown one is refused
    let (_, f) = upload(
        st,
        ANTHROPIC,
        &[("file", Some("m.txt"), None, b"From the other shape.")],
    );
    let other = s(&f, &["id"]).to_string();
    h.script("Ok.");
    let body = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"file","file":{{"file_id":"{other}"}}}}]}}]}}"#
    );
    let (status, text) = h.post("/v1/chat/completions", &body);
    assert_eq!(status, 200, "{text}");
    assert!(h.last_prompt().contains("From the other shape."));
    // a PDF named by its id takes the path of an inline PDF
    let (_, f) = upload(
        st,
        "",
        &[
            ("purpose", None, None, b"user_data"),
            ("file", Some("paper.pdf"), None, b"%PDF-1.7 not really"),
        ],
    );
    let pdf = s(&f, &["id"]).to_string();
    let by_id = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"file","file":{{"file_id":"{pdf}"}}}}]}}]}}"#
    );
    let inline = r#"{"messages":[{"role":"user","content":[{"type":"file","file":{"filename":"paper.pdf","file_data":"data:application/pdf;base64,JVBERi0xLjcgbm90IHJlYWxseQ=="}}]}]}"#;
    let (status, by_id) = h.post("/v1/chat/completions", &by_id);
    let (status_inline, inline) = h.post("/v1/chat/completions", inline);
    assert_eq!(status, status_inline, "{by_id} / {inline}");
    if status != 200 {
        assert_eq!(by_id, inline);
    }
    let body = r#"{"messages":[{"role":"user","content":[{"type":"file","file":{"file_id":"file-0000000fffff000000000000"}}]}]}"#;
    let (status, text) = h.post("/v1/chat/completions", body);
    assert_eq!(status, 400);
    assert!(text.contains("not found"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

/// A one-page PDF without an xref table that shows `text`.
fn small_pdf(text: &str) -> Vec<u8> {
    let content = format!("BT /F1 12 Tf 72 700 Td ({text}) Tj ET");
    format!(
        "%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n\
         2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n\
         3 0 obj << /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n\
         4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n\
         5 0 obj << /Length {} >>\nstream\n{content}\nendstream endobj\n\
         trailer << /Root 1 0 R >>\n%%EOF\n",
        content.len()
    )
    .into_bytes()
}

#[test]
fn file_ids_are_read_by_their_recorded_media_type() {
    // Codex (#136): an explicit text type is honoured, also when the text mentions `%PDF-`; only
    // a file recorded as generic binary is sniffed for a PDF
    let dir = tmp_dir("media-types");
    let h = with_files(vision_harness(4096, 4096), &dir, 1 << 22, 1 << 21, None);
    let st = &h.state;
    let (_, f) = upload(
        st,
        ANTHROPIC,
        &[(
            "file",
            Some("notes.txt"),
            Some("text/plain"),
            b"Our files start with %PDF-1.7 and end with %%EOF.",
        )],
    );
    assert_eq!(s(&f, &["mime_type"]), "text/plain", "{}", f.dump());
    let txt = s(&f, &["id"]).to_string();
    let mut blob = b"\x00\x01 a header\n".to_vec();
    blob.extend(small_pdf("Sniffed by id"));
    let (_, f) = upload(
        st,
        ANTHROPIC,
        &[(
            "file",
            Some("blob"),
            Some("application/octet-stream"),
            &blob,
        )],
    );
    assert_eq!(
        s(&f, &["mime_type"]),
        "application/octet-stream",
        "{}",
        f.dump()
    );
    let bin = s(&f, &["id"]).to_string();
    for (id, seen) in [
        (&txt, "start with %PDF-1.7 and end"),
        (&bin, "--- Page 1 ---\nSniffed by id"),
    ] {
        h.script("Ok.");
        let chat = format!(
            r#"{{"messages":[{{"role":"user","content":[{{"type":"file","file":{{"file_id":"{id}"}}}}]}}]}}"#
        );
        let (status, text) = h.post("/v1/chat/completions", &chat);
        assert_eq!(status, 200, "{text}");
        assert!(h.last_prompt().contains(seen), "{}", h.last_prompt());
        h.script("Ok.");
        let messages = format!(
            r#"{{"model":"vl","max_tokens":8,"messages":[{{"role":"user","content":[{{"type":"document","source":{{"type":"file","file_id":"{id}"}}}}]}}]}}"#
        );
        let (status, text) = h.post("/v1/messages", &messages);
        assert_eq!(status, 200, "{text}");
        assert!(h.last_prompt().contains(seen), "{}", h.last_prompt());
    }
    let _ = fs::remove_dir_all(&dir);
}

use crate::base64::encode as b64;

#[test]
fn responses_input_files_are_read_as_in_the_other_apis() {
    // a Responses `input_file` part takes the path of a chat `file` part: inline data or an
    // uploaded file, a PDF read as its text layer, a text file as its text
    let dir = tmp_dir("responses-files");
    let h = with_files(vision_harness(4096, 4096), &dir, 1 << 22, 1 << 21, None);
    let st = &h.state;
    let pdf = small_pdf("Quarterly figures");
    let (_, f) = upload(
        st,
        "",
        &[
            ("purpose", None, None, b"user_data"),
            ("file", Some("report.pdf"), Some("application/pdf"), &pdf),
        ],
    );
    let pdf_id = s(&f, &["id"]).to_string();
    let (_, f) = upload(
        st,
        "",
        &[
            ("purpose", None, None, b"user_data"),
            ("file", Some("notes.txt"), None, b"Remember the milk."),
        ],
    );
    let txt_id = s(&f, &["id"]).to_string();
    let data = format!("data:application/pdf;base64,{}", b64(&pdf));
    for (part, seen) in [
        (
            format!(r#"{{"type":"input_file","filename":"report.pdf","file_data":"{data}"}}"#),
            "report.pdf\n\n--- Page 1 ---\nQuarterly figures",
        ),
        (
            format!(r#"{{"type":"input_file","file_id":"{pdf_id}"}}"#),
            "report.pdf\n\n--- Page 1 ---\nQuarterly figures",
        ),
        (
            format!(r#"{{"type":"input_file","file_id":"{txt_id}"}}"#),
            "Remember the milk.",
        ),
    ] {
        h.script("Ok.");
        let body = format!(
            r#"{{"input":[{{"role":"user","content":[{part},{{"type":"input_text","text":" Sum up."}}]}}]}}"#
        );
        let (status, text) = h.post("/v1/responses", &body);
        assert_eq!(status, 200, "{part}: {text}");
        assert!(h.last_prompt().contains(seen), "{}", h.last_prompt());
        assert!(h.last_prompt().contains(" Sum up."), "{}", h.last_prompt());
    }
    // a file url is fetched only through the proxy, which this server runs without
    let body = r#"{"input":[{"role":"user","content":[{"type":"input_file","file_url":"http://127.0.0.1:9/a.pdf"}]}]}"#;
    let (status, text) = h.post("/v1/responses", body);
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("input[0].content[0].file_url"), "{text}");
    assert!(text.contains("--mcp-proxy"), "{text}");
    // a PDF without a text layer is refused, an unknown id too, a part with nothing is refused
    for (part, says) in [
        (
            format!(
                r#"{{"type":"input_file","file_data":"data:application/pdf;base64,{}"}}"#,
                b64(&small_pdf(""))
            ),
            "input[0].content[0]",
        ),
        (
            r#"{"type":"input_file","file_id":"file-0000000fffff000000000000"}"#.to_string(),
            "not found",
        ),
        (
            r#"{"type":"input_file","filename":"x.pdf"}"#.to_string(),
            "needs file_data",
        ),
    ] {
        let body = format!(r#"{{"input":[{{"role":"user","content":[{part}]}}]}}"#);
        let (status, text) = h.post("/v1/responses", &body);
        assert_eq!(status, 400, "{part}: {text}");
        assert!(text.contains(says), "{part}: {text}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_messages_documents_notes_reach_the_reply() {
    // the fields a document carries but the server does not apply (citations) are in the reply's
    // list, beside the translation's own
    let h = vision_harness(4096, 4096);
    h.script("Ok.");
    let body = format!(
        r#"{{"model":"vl","max_tokens":8,"messages":[{{"role":"user","content":[{{"type":"document","citations":{{"enabled":true}},"source":{{"type":"base64","media_type":"application/pdf","data":"{}"}}}},{{"type":"text","text":"Sum up."}}]}}]}}"#,
        b64(&small_pdf("Quarterly figures"))
    );
    let (status, text) = h.post("/v1/messages", &body);
    assert_eq!(status, 200, "{text}");
    assert!(h.last_prompt().contains("Quarterly figures"), "{}", h.last_prompt());
    let r = json::parse_json(&text).unwrap();
    let ignored = at(&r, &["gaudium", "ignored"]).dump();
    assert!(ignored.contains("citations"), "{ignored}");
}

/// A file or document that cannot be read refuses the message it comes with, and only that one: in
/// an earlier message the model reads a note in its place and the client is told why. Chat, Messages
/// (a tool's result included) and Responses alike.
#[test]
fn an_earlier_file_that_cannot_be_read_does_not_block_the_conversation() {
    let dir = tmp_dir("earlier-files");
    let h = with_files(vision_harness(4096, 4096), &dir, 1 << 22, 1 << 21, None);
    let gone = "file-0000000fffff000000000000";
    let broken = "data:application/pdf;base64,JVBERi0xLjcgbm90IHJlYWxseQ==";
    let good = format!("data:application/pdf;base64,{}", b64(&small_pdf("Quarterly figures")));
    let user = |parts: &str| format!(r#"{{"role":"user","content":[{parts}]}}"#);
    let (answer, next) = (r#"{"role":"assistant","content":"ok"}"#, r#"{"role":"user","content":"And now?"}"#);
    let doc = |source: &str| format!(r#"{{"type":"document","title":"a.pdf","source":{source}}}"#);
    let (chat, messages, responses) = ("/v1/chat/completions", "/v1/messages", "/v1/responses");
    let broken_doc = doc(r#"{"type":"base64","media_type":"application/pdf","data":"JVBERi0xLjcgbm90IHJlYWxseQ=="}"#);
    for (path, part, named) in [
        (chat, format!(r#"{{"type":"file","file":{{"filename":"a.pdf","file_data":"{broken}"}}}}"#), true),
        (chat, r#"{"type":"file","file":{"filename":"a.pdf","file_data":"data:application/zip;base64,AAAA"}}"#.into(), true),
        (chat, format!(r#"{{"type":"file","file":{{"file_id":"{gone}"}}}}"#), false),
        (chat, r#"{"type":"file","file":{}}"#.into(), false),
        (chat, r#"{"type":"file"}"#.into(), false),
        (messages, broken_doc.clone(), true),
        (messages, doc(r#"{"type":"base64","media_type":"application/zip","data":"AAAA"}"#), true),
        (messages, doc(&format!(r#"{{"type":"file","file_id":"{gone}"}}"#)), true),
        (messages, doc(r#"{"type":"url","url":"https://example.com/a.pdf"}"#), true),
        (messages, r#"{"type":"document"}"#.into(), false),
        (messages, format!(r#"{{"type":"image","source":{{"type":"file","file_id":"{gone}"}}}}"#), false),
        (responses, format!(r#"{{"type":"input_file","filename":"a.pdf","file_data":"{broken}"}}"#), true),
        (responses, format!(r#"{{"type":"input_file","file_id":"{gone}"}}"#), false),
        (responses, format!(r#"{{"type":"input_image","file_id":"{gone}"}}"#), false),
        (responses, r#"{"type":"input_file","filename":"a.pdf","file_url":"https://example.com/a.pdf"}"#.into(), true),
        (responses, r#"{"type":"input_file","filename":"a.pdf"}"#.into(), true),
    ] {
        let body = |msgs: &[&str]| {
            let list = if path == responses { "input" } else { "messages" };
            format!(r#"{{"max_tokens":8,"max_output_tokens":16,"{list}":[{}]}}"#, msgs.join(","))
        };
        let turn = user(&part);
        for new in [body(&[&turn]), body(&[next, answer, &turn])] {
            let (status, text) = h.post(path, &new);
            assert_eq!(status, 400, "{path} {part}: {text}");
        }
        h.script("ok");
        let (status, text) = h.post(path, &body(&[&turn, answer, next]));
        assert_eq!(status, 200, "{path} {part}: {text}");
        let file = if named { r#"The file "a.pdf""# } else { "A file" };
        let note = format!("[{file} is not shown: this server could not read it.]");
        assert!(h.last_prompt().contains(&note), "{part}: {}", h.last_prompt());
        let ignored = at(&json::parse_json(&text).unwrap(), &["gaudium", "ignored"]).dump();
        assert!(ignored.contains("file (left out: "), "{path} {part}: {ignored}");
    }
    // a tool's result is not what the user sent: it never refuses the request, and a good document
    // beside a bad one is still read
    let good_doc = doc(&format!(r#"{{"type":"base64","media_type":"application/pdf","data":"{}"}}"#, good.split_once(',').unwrap().1));
    let result = user(&format!(r#"{{"type":"tool_result","tool_use_id":"t1","content":[{broken_doc},{good_doc}]}}"#));
    let call = r#"{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"read","input":{}}]}"#;
    let body = format!(r#"{{"max_tokens":8,"messages":[{next},{call},{result}]}}"#);
    h.script("ok");
    let (status, text) = h.post(messages, &body);
    assert_eq!(status, 200, "{text}");
    let prompt = h.last_prompt();
    assert!(prompt.contains("is not shown") && prompt.contains("Quarterly figures"), "{prompt}");
    // the token count is that of the prompt that runs
    let (status, text) = h.post("/v1/messages/count_tokens", &body);
    assert_eq!(status, 200, "{text}");
    let _ = fs::remove_dir_all(&dir);
}

/// A one-page PDF whose page is a scan: a 64 x 64 grey image (Flate samples), no text.
fn scanned_pdf() -> Vec<u8> {
    let samples: Vec<u8> = (0..64 * 64).map(|i| (i % 251) as u8).collect();
    let mut z = vec![0x78, 0x01, 1];
    let n = samples.len() as u16;
    z.extend_from_slice(&n.to_le_bytes());
    z.extend_from_slice(&(!n).to_le_bytes());
    z.extend_from_slice(&samples);
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &samples {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    z.extend_from_slice(&(b << 16 | a).to_be_bytes());
    let content = "q 612 0 0 792 0 0 cm /Im1 Do Q";
    let mut out = format!(
        "%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n\
         2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n\
         3 0 obj << /Type /Page /Parent 2 0 R /Resources << /XObject << /Im1 4 0 R >> >> /Contents 5 0 R >> endobj\n\
         4 0 obj << /Type /XObject /Subtype /Image /Width 64 /Height 64 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode /Length {} >>\nstream\n",
        z.len()
    )
    .into_bytes();
    out.extend_from_slice(&z);
    out.extend_from_slice(
        format!(
            "\nendstream endobj\n5 0 obj << /Length {} >>\nstream\n{content}\nendstream endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n",
            content.len()
        )
        .as_bytes(),
    );
    out
}

#[test]
fn a_scanned_pdf_page_reaches_a_vision_model_as_an_image() {
    // #115: a page without text is read as the image it draws, on every API shape; the text
    // says which image shows it
    let data = b64(&scanned_pdf());
    let bodies = [
        (
            "/v1/messages",
            format!(
                r#"{{"model":"vl","max_tokens":8,"messages":[{{"role":"user","content":[{{"type":"document","source":{{"type":"base64","media_type":"application/pdf","data":"{data}"}}}},{{"type":"text","text":"Read it."}}]}}]}}"#
            ),
        ),
        (
            "/v1/chat/completions",
            format!(
                r#"{{"model":"vl","messages":[{{"role":"user","content":[{{"type":"file","file":{{"filename":"scan.pdf","file_data":"data:application/pdf;base64,{data}"}}}},{{"type":"text","text":"Read it."}}]}}]}}"#
            ),
        ),
        (
            "/v1/responses",
            format!(
                r#"{{"model":"vl","input":[{{"role":"user","content":[{{"type":"input_file","filename":"scan.pdf","file_data":"data:application/pdf;base64,{data}"}},{{"type":"input_text","text":"Read it."}}]}}]}}"#
            ),
        ),
    ];
    for (path, body) in &bodies {
        let h = vision_harness(4096, 4096);
        h.script("A scan.");
        let (status, text) = h.post(path, body);
        assert_eq!(status, 200, "{path}: {text}");
        let prompt = h.last_prompt();
        assert!(prompt.contains("--- Page 1 ---\n[this page is scanned: it is shown as image 1 of this document]"), "{path}: {prompt}");
        // the image follows the document's text, before the question
        let (doc_at, pad_at) = (prompt.find("--- Page 1").unwrap(), prompt.find("<|image_pad|>").unwrap());
        assert!(doc_at < pad_at && pad_at < prompt.find("Read it.").unwrap(), "{path}: {prompt}");
        assert_eq!(h.images.lock().unwrap().last().unwrap().len(), 1, "{path}");
    }
    // a text-only model refuses the scan, and says why
    let h = harness();
    let (status, text) = h.post("/v1/messages", &bodies[0].1.replace(r#""model":"vl""#, r#""model":"m""#));
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("read as images only by a model that takes images"), "{text}");
}

/// `h` with the request document limits `limits`.
fn with_pdf_limits(h: Harness, limits: crate::pdf::Limits) -> Harness {
    let Harness {
        state,
        replies,
        prompts,
        images,
        tier,
    } = h;
    let mut st = Arc::try_unwrap(state)
        .ok()
        .expect("the harness owns its state");
    st.cfg.pdf = limits;
    Harness {
        state: Arc::new(st),
        replies,
        prompts,
        images,
        tier,
    }
}

#[test]
fn uploaded_text_files_are_counted_with_the_request_documents() {
    // Codex sweep (#136, thread 4728998849): a text file named by file_id became text before
    // the request's documents were counted, so `--pdf-max-docs` and the text budget never saw
    // it; it now goes to the expansion as inline data, on every API and in count_tokens too
    let dir = tmp_dir("text-docs-counted");
    let h = with_files(vision_harness(4096, 4096), &dir, 1 << 22, 1 << 21, None);
    let h = with_pdf_limits(
        h,
        crate::pdf::Limits {
            max_docs: 1,
            ..crate::pdf::Limits::default()
        },
    );
    let st = &h.state;
    let (_, f) = upload(
        st,
        "",
        &[
            ("purpose", None, None, b"user_data"),
            ("file", Some("a.txt"), Some("text/plain"), b"Alpha text."),
        ],
    );
    let a = s(&f, &["id"]).to_string();
    let messages = |n: usize| {
        let block = format!(r#"{{"type":"document","source":{{"type":"file","file_id":"{a}"}}}}"#);
        format!(
            r#"{{"model":"vl","max_tokens":8,"messages":[{{"role":"user","content":[{}]}}]}}"#,
            vec![block; n].join(",")
        )
    };
    let chat = |n: usize| {
        let part = format!(r#"{{"type":"file","file":{{"file_id":"{a}"}}}}"#);
        format!(
            r#"{{"messages":[{{"role":"user","content":[{}]}}]}}"#,
            vec![part; n].join(",")
        )
    };
    let responses = |n: usize| {
        let part = format!(r#"{{"type":"input_file","file_id":"{a}"}}"#);
        format!(
            r#"{{"input":[{{"role":"user","content":[{}]}}]}}"#,
            vec![part; n].join(",")
        )
    };
    let apis: [(&str, &dyn Fn(usize) -> String); 4] = [
        ("/v1/messages", &messages),
        ("/v1/messages/count_tokens", &messages),
        ("/v1/chat/completions", &chat),
        ("/v1/responses", &responses),
    ];
    for (path, body) in apis {
        h.script("Ok.");
        let (status, text) = h.post(path, &body(1));
        assert_eq!(status, 200, "{path}: {text}");
        if !path.ends_with("count_tokens") {
            // the text reads as it did: the file's text alone
            assert!(h.last_prompt().contains("Alpha text."), "{}", h.last_prompt());
            assert!(!h.last_prompt().contains("a.txt"), "{}", h.last_prompt());
        }
        let (status, text) = h.post(path, &body(2));
        assert_eq!(status, 400, "{path}: {text}");
        assert!(text.contains("(--pdf-max-docs)"), "{path}: {text}");
    }
    // a text file that is not UTF-8 is refused where it is read
    let (_, f) = upload(
        st,
        "",
        &[
            ("purpose", None, None, b"user_data"),
            ("file", Some("b.txt"), Some("text/plain"), b"\xff\xfe bad"),
        ],
    );
    let b = s(&f, &["id"]).to_string();
    let body = format!(r#"{{"messages":[{{"role":"user","content":[{{"type":"file","file":{{"file_id":"{b}"}}}}]}}]}}"#);
    let (status, text) = h.post("/v1/chat/completions", &body);
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("text/plain document is not UTF-8 text"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_upload_past_the_uploads_in_progress_is_refused_with_429() {
    let dir = tmp_dir("max-uploads");
    let mut h = with_files_max(harness(), &dir, 1000, 100, 10, None);
    Arc::get_mut(&mut h.state).unwrap().cfg.files.max_uploads = 1;
    let st = &h.state;
    let part = [
        ("purpose", None, None, &b"batch"[..]),
        ("file", Some("f"), None, &b"abc"[..]),
    ];
    let busy = st.files.as_ref().unwrap().begin_upload(1).expect("the first upload");
    let (status, body) = upload(st, "", &part);
    assert_eq!(status, 429, "{body:?}");
    assert!(format!("{body:?}").contains("--files-max-uploads"), "{body:?}");
    drop(busy);
    assert_eq!(upload(st, "", &part).0, 200);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn responses_input_image_file_id_resolves_and_validates() {
    let dir = tmp_dir("responses-input-image");
    let h = with_files(vision_harness(4096, 4096), &dir, 1 << 22, 1 << 21, Some("k1"));
    let st = &h.state;
    let auth = "Authorization: Bearer k1";
    let png = png_bytes(256, 256, [220, 40, 40]);

    // upload a real PNG without an explicit Content-Type so magic-byte sniffing records image/png
    let (status, f) = upload(
        st,
        auth,
        &[
            ("purpose", None, None, b"vision"),
            ("file", Some("red.png"), None, &png),
        ],
    );
    assert_eq!(status, 200, "{}", f.dump());
    let png_id = s(&f, &["id"]).to_string();

    // upload non-image files (text and PDF) and a file belonging to a different API key
    let (_, f) = upload(
        st,
        auth,
        &[
            ("purpose", None, None, b"user_data"),
            ("file", Some("notes.txt"), Some("text/plain"), b"Not an image."),
        ],
    );
    let txt_id = s(&f, &["id"]).to_string();
    let pdf = small_pdf("Not an image");
    let (_, f) = upload(
        st,
        auth,
        &[
            ("purpose", None, None, b"user_data"),
            ("file", Some("doc.pdf"), Some("application/pdf"), &pdf),
        ],
    );
    let pdf_id = s(&f, &["id"]).to_string();
    let other_owner = st
        .files
        .as_ref()
        .unwrap()
        .create(
            &file_store::Owner::of_key("k2"),
            "secret.png",
            Some("image/png"),
            "vision",
            false,
            &png,
        )
        .unwrap();

    // baseline inline image_url tower input
    h.script("Red square.");
    let inline_body = format!(
        r#"{{"model":"vl","input":[{{"role":"user","content":[{{"type":"input_image","image_url":"data:image/png;base64,{}"}},{{"type":"input_text","text":"Describe it."}}]}}]}}"#,
        b64(&png)
    );
    let (status, _, text) = send(st, "POST", "/v1/responses", auth, inline_body.as_bytes());
    assert_eq!(status, 200, "{text}");
    let expected_tower = h.images.lock().unwrap().last().unwrap().clone();
    assert_eq!(expected_tower, vec![(16, 16, 256 * 1536)]);

    // input_image with file_id (plus detail and null image_url) reaches the vision path identically
    h.script("Red square.");
    let by_id_body = format!(
        r#"{{"model":"vl","input":[{{"role":"user","content":[{{"type":"input_image","file_id":"{png_id}","image_url":null,"detail":"high"}},{{"type":"input_text","text":"Describe it."}}]}}]}}"#
    );
    let (status, _, text) = send(st, "POST", "/v1/responses", auth, by_id_body.as_bytes());
    assert_eq!(status, 200, "{text}");
    let prompt = h.last_prompt();
    assert_eq!(prompt.matches("<|image_pad|>").count(), 64, "{prompt}");
    assert!(prompt.contains("Describe it."), "{prompt}");
    assert_eq!(
        h.images.lock().unwrap().last().unwrap(),
        &expected_tower
    );
    let first_resp_id = s(&json::parse_json(&text).unwrap(), &["id"]).to_string();

    // /v1/responses/input_tokens resolves input_image file_id too
    let (status, _, text) = send(
        st,
        "POST",
        "/v1/responses/input_tokens",
        auth,
        by_id_body.as_bytes(),
    );
    assert_eq!(status, 200, "{text}");

    // function_call_output with input_image file_id reaches vision
    h.script("Tool image seen.");
    let tool_body = format!(
        r#"{{"model":"vl","input":[{{"type":"function_call_output","call_id":"call_1","output":[{{"type":"input_image","file_id":"{png_id}"}},{{"type":"input_text","text":"Screenshot."}}]}}]}}"#
    );
    let (status, _, text) = send(st, "POST", "/v1/responses", auth, tool_body.as_bytes());
    assert_eq!(status, 200, "{text}");
    assert_eq!(
        h.images.lock().unwrap().last().unwrap(),
        &expected_tower
    );

    // non-image files (text and PDF) are refused with 400 and never silently become text
    for (bad_id, mime) in [(&txt_id, "text/plain"), (&pdf_id, "application/pdf")] {
        let body = format!(
            r#"{{"model":"vl","input":[{{"role":"user","content":[{{"type":"input_image","file_id":"{bad_id}"}}]}}]}}"#
        );
        let (status, _, text) = send(st, "POST", "/v1/responses", auth, body.as_bytes());
        assert_eq!(status, 400, "{bad_id}: {text}");
        assert!(
            text.contains(&format!("is {mime}, not an image")),
            "{bad_id}: {text}"
        );
    }

    // setting both non-null image_url and file_id is refused cleanly
    let conflict = format!(
        r#"{{"model":"vl","input":[{{"role":"user","content":[{{"type":"input_image","image_url":"data:image/png;base64,{}","file_id":"{png_id}"}}]}}]}}"#,
        b64(&png)
    );
    let (status, _, text) = send(st, "POST", "/v1/responses", auth, conflict.as_bytes());
    assert_eq!(status, 400, "{text}");
    assert!(
        text.contains("cannot set both image_url and file_id"),
        "{text}"
    );

    // non-string file_id is refused
    let bad_type = r#"{"model":"vl","input":[{"role":"user","content":[{"type":"input_image","file_id":123}]}]}"#;
    let (status, _, text) = send(st, "POST", "/v1/responses", auth, bad_type.as_bytes());
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("file_id"), "{text}");

    // unknown file_id and another owner's file_id are refused with 400 not found
    for missing_id in ["file-0000000fffff000000000000", other_owner.id.as_str()] {
        let body = format!(
            r#"{{"model":"vl","input":[{{"role":"user","content":[{{"type":"input_image","file_id":"{missing_id}"}}]}}]}}"#
        );
        let (status, _, text) = send(st, "POST", "/v1/responses", auth, body.as_bytes());
        assert_eq!(status, 400, "{missing_id}: {text}");
        assert!(text.contains("not found"), "{missing_id}: {text}");
    }

    // delete the uploaded PNG: current turn refuses it, earlier turn becomes an unread note,
    // and previous_response_id chaining still works because the stored turn kept the data URL
    let (status, _) = get_json(st, "DELETE", &format!("/v1/files/{png_id}"), auth);
    assert_eq!(status, 200);
    let (status, _, text) = send(st, "POST", "/v1/responses", auth, by_id_body.as_bytes());
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("not found"), "{text}");

    h.script("Still works.");
    let chained = format!(
        r#"{{"model":"vl","previous_response_id":"{first_resp_id}","input":"What colour was it?"}}"#
    );
    let (status, _, text) = send(st, "POST", "/v1/responses", auth, chained.as_bytes());
    assert_eq!(status, 200, "{text}");
    assert_eq!(
        h.images.lock().unwrap().last().unwrap(),
        &expected_tower
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn messages_image_file_source_png_parity() {
    let dir = tmp_dir("messages-image-png");
    let h = with_files(vision_harness(4096, 4096), &dir, 1 << 22, 1 << 21, Some("k1"));
    let st = &h.state;
    let auth = "x-api-key: k1\r\nanthropic-version: 2023-06-01";
    let png = png_bytes(256, 256, [30, 180, 70]);

    let (status, f) = upload(
        st,
        auth,
        &[("file", Some("green.png"), None, &png)],
    );
    assert_eq!(status, 200, "{}", f.dump());
    assert_eq!(s(&f, &["mime_type"]), "image/png");
    let png_id = s(&f, &["id"]).to_string();

    let pdf = small_pdf("Not an image");
    let (_, f) = upload(
        st,
        auth,
        &[("file", Some("doc.pdf"), Some("application/pdf"), &pdf)],
    );
    let pdf_id = s(&f, &["id"]).to_string();
    let other_owner = st
        .files
        .as_ref()
        .unwrap()
        .create(
            &file_store::Owner::of_key("k2"),
            "other.png",
            Some("image/png"),
            "user_data",
            false,
            &png,
        )
        .unwrap();

    // PNG via file_id reaches vision tower identically to inline base64 PNG
    h.script("Green square.");
    let body = format!(
        r#"{{"model":"vl","max_tokens":32,"messages":[{{"role":"user","content":[{{"type":"image","source":{{"type":"file","file_id":"{png_id}"}}}},{{"type":"text","text":"What color?"}}]}}]}}"#
    );
    let (status, _, text) = send(st, "POST", "/v1/messages", auth, body.as_bytes());
    assert_eq!(status, 200, "{text}");
    assert_eq!(h.last_prompt().matches("<|image_pad|>").count(), 64);
    assert_eq!(
        h.images.lock().unwrap().last().unwrap(),
        &vec![(16, 16, 256 * 1536)]
    );

    // tool_result image with file_id reaches vision too
    h.script("Tool green square.");
    let tool_body = format!(
        r#"{{"model":"vl","max_tokens":32,"messages":[{{"role":"user","content":"Check."}},{{"role":"assistant","content":[{{"type":"tool_use","id":"tu_1","name":"snap","input":{{}}}}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"tu_1","content":[{{"type":"image","source":{{"type":"file","file_id":"{png_id}"}}}}]}}]}}]}}"#
    );
    let (status, _, text) = send(st, "POST", "/v1/messages", auth, tool_body.as_bytes());
    assert_eq!(status, 200, "{text}");
    assert_eq!(
        h.images.lock().unwrap().last().unwrap(),
        &vec![(16, 16, 256 * 1536)]
    );

    // PDF refused as image, other owner's file refused as not found, deleted file refused as not found
    let pdf_img = format!(
        r#"{{"model":"vl","max_tokens":8,"messages":[{{"role":"user","content":[{{"type":"image","source":{{"type":"file","file_id":"{pdf_id}"}}}}]}}]}}"#
    );
    let (status, _, text) = send(st, "POST", "/v1/messages", auth, pdf_img.as_bytes());
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("is application/pdf, not an image"), "{text}");

    let other_img = format!(
        r#"{{"model":"vl","max_tokens":8,"messages":[{{"role":"user","content":[{{"type":"image","source":{{"type":"file","file_id":"{}"}}}}]}}]}}"#,
        other_owner.id
    );
    let (status, _, text) = send(st, "POST", "/v1/messages", auth, other_img.as_bytes());
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("not found"), "{text}");

    let (status, _) = get_json(st, "DELETE", &format!("/v1/files/{png_id}"), auth);
    assert_eq!(status, 200);
    let (status, _, text) = send(st, "POST", "/v1/messages", auth, body.as_bytes());
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("not found"), "{text}");

    let _ = fs::remove_dir_all(&dir);
}
