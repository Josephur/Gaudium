//! The Files API over the file store (`file_store.rs`), in the OpenAI shape and the Messages-API
//! shape, and `file_id` sources in chat and Messages requests.
//!
//! `POST /v1/files` (multipart `file`, and `purpose` in the OpenAI shape), `GET /v1/files`,
//! `GET /v1/files/{id}`, `GET /v1/files/{id}/content`, `DELETE /v1/files/{id}`. Both APIs use
//! the same paths; a request with an `anthropic-version` or `anthropic-beta` header gets the
//! Messages-API shape (its objects, list paging and errors), any other the OpenAI shape. Files
//! are shared between the two: an id from one shape works in the other.
//!
//! Resolving `file_id` sources (before a request is translated, so the existing source handling
//! runs on the result):
//! - a Messages `image` block with `{"type":"file","file_id"}` becomes a base64 image source;
//! - a Messages `document` block's file source becomes a text source for a text file, else a
//!   base64 source of the file's media type (which the document path takes or refuses as it does
//!   inline data);
//! - a chat `{"type":"file","file":{"file_id"}}` part becomes an image part for an image, a text
//!   part for a text file, and else a `file_data` part (the path inline file data takes);
//! - a Responses `input_image` part with `file_id` becomes an `input_image` with its `image_url`
//!   data URL (refusing non-image files), and a Responses `input_file` part with `file_id` becomes
//!   an `input_image` for an image or an `input_file` with `file_data` otherwise.

use std::io::{self, Read, Write};
use std::time::{Duration, Instant};

use crate::base64;
use crate::json::JsonValue;

use super::chat::last_user;
use super::conn::Conn;
use super::documents::{last_own_message, newest_first, unread};
use super::file_store::{is_media_type, FileError, FileMeta, FileStore, Owner};
use super::multipart::{boundary, BodyReader, Multipart};
use super::readout::jq;
use super::{anthropic, write_error, write_json, AppState, HttpRequest, MAX_REQUEST_BODY_BYTES};

/// The purposes an OpenAI-shape upload may name.
const PURPOSES: &[&str] = &[
    "assistants",
    "batch",
    "fine-tune",
    "vision",
    "user_data",
    "evals",
];
/// The longest value of a small form field (`purpose`).
const MAX_FIELD_BYTES: u64 = 1024;
/// How much of a refused upload's body is still read, so the client sees the answer instead of
/// a reset connection.
const DRAIN_BYTES: u64 = 64 << 20;
/// How long an upload may arrive at any rate before `--files-min-rate-kb` applies.
const UPLOAD_GRACE: Duration = Duration::from_secs(30);
/// The legacy beta of the Messages-API Files API, whose list pages by `before_id` / `after_id`.
const LEGACY_BETA: &str = "files-api-2025-04-14";

/// Whether a request's body is left unread by the request parser for its handler to stream.
pub(super) fn streams_body(method: &str, path: &str) -> bool {
    method == "POST" && path == "/v1/files"
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Shape {
    OpenAi,
    Messages { legacy: bool },
}

fn shape_of(req: &HttpRequest) -> Shape {
    let beta = req.headers.get("anthropic-beta");
    if beta.is_some() || req.headers.contains_key("anthropic-version") {
        Shape::Messages {
            legacy: beta.is_some_and(|b| b.split(',').any(|x| x.trim() == LEGACY_BETA)),
        }
    } else {
        Shape::OpenAi
    }
}

/// The owner a request acts as: the configured API key that let it in (`super::credential`, the
/// function authentication reads too), or everyone on a server without one. `None` for a request
/// no credential lets in: it acts as no owner at all.
pub(super) fn owner_of(state: &AppState, req: &HttpRequest) -> Option<Owner> {
    super::credential(&state.cfg, req).map(|c| match c {
        super::Credential::Open => Owner::everyone(),
        super::Credential::Key(k) => Owner::of_key(k),
    })
}

const NO_OWNER: &str = "invalid or missing API key";

fn error(shape: Shape, stream: &mut Conn, status: u16, msg: &str) {
    match shape {
        Shape::OpenAi => {
            let t = match status {
                401 => "authentication_error",
                404 => "not_found_error",
                429 => "rate_limit_error",
                s if s >= 500 => "server_error",
                _ => "invalid_request_error",
            };
            write_error(stream, status, t, msg)
        }
        Shape::Messages { .. } => write_json(stream, status, &anthropic::error_json(status, msg)),
    }
}

fn file_error(shape: Shape, stream: &mut Conn, e: &FileError) {
    if let (Shape::Messages { .. }, FileError::OverQuota { .. }) = (shape, e) {
        let body = format!(
            "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":{},\"details\":{{\"error_code\":\"storage_quota_exceeded\"}}}}}}",
            jq(&e.message())
        );
        return write_json(stream, 400, &body);
    }
    error(shape, stream, e.status(), &e.message())
}

const FILES_OFF: &str = "the Files API is off on this server: start it with --files-dir <dir>";

fn store<'a>(state: &'a AppState, shape: Shape, stream: &mut Conn) -> Option<&'a FileStore> {
    let s = state.files.as_deref();
    if s.is_none() {
        error(shape, stream, 404, FILES_OFF);
    }
    s
}

/// Unix seconds as RFC 3339 (`2025-04-15T18:37:24Z`).
pub(crate) fn rfc3339(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // civil date from days since 1970-01-01 (proleptic Gregorian)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

fn object_json(shape: Shape, m: &FileMeta) -> String {
    match shape {
        Shape::OpenAi => format!(
            "{{\"id\":{},\"object\":\"file\",\"bytes\":{},\"created_at\":{},\"expires_at\":null,\"filename\":{},\"purpose\":{},\"status\":\"processed\",\"status_details\":null}}",
            jq(&m.id),
            m.bytes,
            m.created_at,
            jq(&m.filename),
            jq(&m.purpose)
        ),
        Shape::Messages { .. } => format!(
            "{{\"id\":{},\"type\":\"file\",\"filename\":{},\"mime_type\":{},\"size_bytes\":{},\"created_at\":{},\"downloadable\":{},\"expires_at\":null}}",
            jq(&m.id),
            jq(&m.filename),
            jq(&m.mime_type),
            m.bytes,
            jq(&rfc3339(m.created_at)),
            m.downloadable
        ),
    }
}

/// Reads what is left of a refused upload's body (up to [`DRAIN_BYTES`]).
fn drain(body: &mut dyn Read) {
    let _ = std::io::copy(&mut body.take(DRAIN_BYTES), &mut std::io::sink());
}

/// Refuses an upload before its body is read: the answer first, then (only when the client is
/// sending the body, not waiting for a `100 Continue`) what is left of the body.
fn refuse_unread(
    shape: Shape,
    stream: &mut Conn,
    body: &mut dyn Read,
    expect: bool,
    status: u16,
    msg: &str,
) {
    error(shape, stream, status, msg);
    if !expect {
        drain(body);
    }
}

/// Whether an upload that has received `got` bytes `elapsed` after it began is too slow: past
/// `grace`, it must average `rate` bytes per second over the time since the grace ended
/// (`rate` 0: no minimum).
// TODO(rusty-bends-overhaul): an upload is cut off only when, past the grace period, it has received fewer than rate × (elapsed − grace) bytes.
fn too_slow(got: u64, elapsed: Duration, grace: Duration, rate: u64) -> bool {
    let over = elapsed.saturating_sub(grace).as_millis();
    u128::from(got) * 1000 < u128::from(rate) * over
}

/// An upload's body that must keep up `--files-min-rate-kb` after [`UPLOAD_GRACE`]: a read that
/// finds it behind fails, so a slow client cannot hold its reservation and file-count slot (or a
/// server thread, draining) for longer than its bytes justify.
struct Paced<R> {
    inner: R,
    start: Instant,
    got: u64,
    rate: u64,
}

impl<R: Read> Read for Paced<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.got += n as u64;
        if too_slow(self.got, self.start.elapsed(), UPLOAD_GRACE, self.rate) {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "the upload arrived slower than {} KiB/s (--files-min-rate-kb)",
                    self.rate >> 10
                ),
            ));
        }
        Ok(n)
    }
}

/// `POST /v1/files`: one multipart `file` part, streamed to the store.
pub(super) fn handle_upload(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let shape = shape_of(req);
    let expect = req
        .headers
        .get("expect")
        .is_some_and(|v| v.eq_ignore_ascii_case("100-continue"));
    let prefix = req.streamed.clone().unwrap_or_default();
    let Ok(conn) = stream.try_clone() else {
        return error(shape, stream, 500, "cannot read the upload");
    };
    let _ = conn.set_read_timeout(Some(std::time::Duration::from_secs(60)));
    let mut body = match BodyReader::new(prefix, conn, &req.headers) {
        Ok(b) => Paced {
            inner: b,
            start: Instant::now(),
            got: 0,
            rate: state.cfg.files.min_rate_bytes,
        },
        Err(e) => return error(shape, stream, 400, &e),
    };
    let Some(store) = state.files.as_deref() else {
        return refuse_unread(shape, stream, &mut body, expect, 404, FILES_OFF);
    };
    let Some(owner) = owner_of(state, req) else {
        return refuse_unread(shape, stream, &mut body, expect, 401, NO_OWNER);
    };
    let max_uploads = state.cfg.files.max_uploads;
    let Some(_admitted) = store.begin_upload(max_uploads) else {
        let msg = format!(
            "{max_uploads} uploads are in progress, the most this server takes at once \
             (--files-max-uploads); try again shortly"
        );
        return refuse_unread(shape, stream, &mut body, expect, 429, &msg);
    };
    let ct = req.headers.get("content-type").map_or("", String::as_str);
    let b = match boundary(ct) {
        Ok(b) => b,
        Err(e) => return refuse_unread(shape, stream, &mut body, expect, 400, &e),
    };
    if expect {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }
    // the file part is at most the body: the store reserves that much (or its cap) before reading
    let declared = body.inner.declared_len();
    let parsed = read_upload(store, &mut body, &b, shape, declared);
    // what follows the closing delimiter, or the rest of a refused upload
    drain(&mut body);
    match parsed {
        Ok(up) => {
            let purpose = match (shape, up.purpose) {
                (Shape::OpenAi, None) => {
                    return error(shape, stream, 400, "'purpose' is required: one of assistants, batch, fine-tune, vision, user_data, evals")
                }
                (Shape::OpenAi, Some(p)) if !PURPOSES.contains(&p.as_str()) => {
                    return error(
                        shape,
                        stream,
                        400,
                        &format!("unknown purpose '{p}': one of assistants, batch, fine-tune, vision, user_data, evals"),
                    )
                }
                (_, Some(p)) => p,
                (Shape::Messages { .. }, None) => "user_data".to_string(),
            };
            match store.commit(
                up.staged,
                &owner,
                up.filename.as_deref().unwrap_or(""),
                up.content_type.as_deref(),
                &purpose,
                false,
            ) {
                Ok(m) => write_json(stream, 200, &object_json(shape, &m)),
                Err(e) => file_error(shape, stream, &e),
            }
        }
        Err(e) => file_error(shape, stream, &e),
    }
}

struct Upload<'a> {
    staged: super::file_store::Staged<'a>,
    filename: Option<String>,
    content_type: Option<String>,
    purpose: Option<String>,
}

fn read_upload<'a>(
    store: &'a FileStore,
    body: &mut dyn Read,
    boundary: &str,
    shape: Shape,
    declared: Option<u64>,
) -> Result<Upload<'a>, FileError> {
    let io = |e: std::io::Error| FileError::BadUpload(format!("invalid multipart body: {e}"));
    let bad = |m: String| FileError::BadUpload(m);
    let mut mp = Multipart::new(body, boundary);
    let mut file = None;
    let mut purpose = None;
    while let Some(head) = mp.next_part().map_err(io)? {
        match head.name.as_str() {
            "file" => {
                if file.is_some() {
                    return Err(bad("an upload holds one 'file' part".into()));
                }
                let staged = store.stage(declared, &mut mp.part())?;
                // a file the store will refuse is not read further
                store.precheck(&staged)?;
                file = Some((staged, head.filename, head.content_type));
            }
            "purpose" => {
                let mut v = String::new();
                mp.part()
                    .take(MAX_FIELD_BYTES)
                    .read_to_string(&mut v)
                    .map_err(|_| bad("'purpose' must be UTF-8 text".into()))?;
                purpose = Some(v.trim().to_string());
            }
            k if k.starts_with("expires_after") || k == "expires_in_seconds" => {
                return Err(bad(format!(
                    "'{k}': file expiry is not supported by this server (files are kept until deleted)"
                )))
            }
            other => {
                return Err(bad(format!(
                    "unknown form field '{other}' (an upload takes 'file'{})",
                    if shape == Shape::OpenAi { " and 'purpose'" } else { "" }
                )))
            }
        }
    }
    let (staged, filename, content_type) =
        file.ok_or_else(|| bad("an upload needs a 'file' part".into()))?;
    Ok(Upload {
        staged,
        filename,
        content_type,
        purpose,
    })
}

fn limit_param(req: &HttpRequest, default: usize, max: usize) -> Result<usize, String> {
    match req.query.get("limit") {
        None => Ok(default),
        Some(v) => v
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=max).contains(n))
            .ok_or_else(|| format!("'limit' must be 1 to {max}")),
    }
}

/// The position after the entry `id` in `files`, or an error naming the unknown cursor.
fn after(files: &[FileMeta], id: &str, key: &str) -> Result<usize, String> {
    files
        .iter()
        .position(|m| m.id == id)
        .map(|i| i + 1)
        .ok_or_else(|| format!("'{key}': no file '{id}'"))
}

fn page_json(shape: Shape, page: &[FileMeta]) -> String {
    page.iter()
        .map(|m| object_json(shape, m))
        .collect::<Vec<_>>()
        .join(",")
}

fn first_last(page: &[FileMeta]) -> (String, String) {
    let id = |m: Option<&FileMeta>| m.map_or("null".to_string(), |m| jq(&m.id));
    (id(page.first()), id(page.last()))
}

/// `GET /v1/files`.
pub(super) fn handle_list(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let shape = shape_of(req);
    let Some(store) = store(state, shape, stream) else {
        return;
    };
    let Some(owner) = owner_of(state, req) else {
        return error(shape, stream, 401, NO_OWNER);
    };
    let mut files = store.list(&owner);
    match list_json(shape, req, &mut files) {
        Ok(j) => write_json(stream, 200, &j),
        Err(e) => error(shape, stream, 400, &e),
    }
}

fn list_json(shape: Shape, req: &HttpRequest, files: &mut Vec<FileMeta>) -> Result<String, String> {
    let q = |k: &str| req.query.get(k).map(String::as_str);
    match shape {
        Shape::OpenAi => {
            if let Some(p) = q("purpose") {
                files.retain(|m| m.purpose == p);
            }
            match q("order").unwrap_or("desc") {
                "desc" => files.reverse(),
                "asc" => {}
                o => return Err(format!("'order' must be asc or desc (got '{o}')")),
            }
            let limit = limit_param(req, 10_000, 10_000)?;
            let start = match q("after") {
                Some(id) => after(files, id, "after")?,
                None => 0,
            };
            let rest = &files[start..];
            let page = &rest[..limit.min(rest.len())];
            let (first, last) = first_last(page);
            Ok(format!(
                "{{\"object\":\"list\",\"data\":[{}],\"first_id\":{first},\"last_id\":{last},\"has_more\":{}}}",
                page_json(shape, page),
                rest.len() > page.len()
            ))
        }
        Shape::Messages { legacy } => {
            files.reverse(); // newest first
            if let Some(ids) = q("ids") {
                if q("page").is_some() || q("limit").is_some() {
                    return Err("'ids' cannot be combined with 'page' or 'limit'".into());
                }
                let want: Vec<&str> = ids
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                if want.len() > 100 {
                    return Err("'ids' names at most 100 files".into());
                }
                files.retain(|m| want.contains(&m.id.as_str()));
                return Ok(format!(
                    "{{\"data\":[{}],\"next_page\":null}}",
                    page_json(shape, files)
                ));
            }
            let limit = limit_param(req, 20, 1000)?;
            if legacy {
                let lo = match q("after_id") {
                    Some(id) => after(files, id, "after_id")?,
                    None => 0,
                };
                let hi = match q("before_id") {
                    Some(id) => after(files, id, "before_id")? - 1,
                    None => files.len(),
                };
                let window = &files[lo.min(hi)..hi];
                // only a before_id cursor: the entries just before it
                let page = if q("before_id").is_some() && q("after_id").is_none() {
                    &window[window.len().saturating_sub(limit)..]
                } else {
                    &window[..limit.min(window.len())]
                };
                let (first, last) = first_last(page);
                return Ok(format!(
                    "{{\"data\":[{}],\"has_more\":{},\"first_id\":{first},\"last_id\":{last}}}",
                    page_json(shape, page),
                    window.len() > page.len()
                ));
            }
            let start = match q("page") {
                Some(p) => {
                    let id = p
                        .strip_prefix("page_")
                        .ok_or("'page' is a next_page value")?;
                    after(files, id, "page")?
                }
                None => 0,
            };
            let rest = &files[start..];
            let page = &rest[..limit.min(rest.len())];
            let next = match page.last() {
                Some(m) if rest.len() > page.len() => jq(&format!("page_{}", m.id)),
                _ => "null".into(),
            };
            Ok(format!(
                "{{\"data\":[{}],\"next_page\":{next}}}",
                page_json(shape, page)
            ))
        }
    }
}

/// `GET` / `DELETE /v1/files/{id}` and `GET /v1/files/{id}/content`.
pub(super) fn handle_file(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let shape = shape_of(req);
    let Some(store) = store(state, shape, stream) else {
        return;
    };
    let Some(owner) = owner_of(state, req) else {
        return error(shape, stream, 401, NO_OWNER);
    };
    let rest = &req.path["/v1/files/".len()..];
    let (id, content) = match rest.strip_suffix("/content") {
        Some(id) => (id, true),
        None => (rest, false),
    };
    match (req.method.as_str(), content) {
        ("GET", false) => match store.get(&owner, id) {
            Ok(m) => write_json(stream, 200, &object_json(shape, &m)),
            Err(e) => file_error(shape, stream, &e),
        },
        ("DELETE", false) => match store.delete(&owner, id) {
            Ok(m) => {
                let body = match shape {
                    Shape::OpenAi => {
                        format!(
                            "{{\"id\":{},\"object\":\"file\",\"deleted\":true}}",
                            jq(&m.id)
                        )
                    }
                    Shape::Messages { .. } => {
                        format!("{{\"id\":{},\"type\":\"file_deleted\"}}", jq(&m.id))
                    }
                };
                write_json(stream, 200, &body)
            }
            Err(e) => file_error(shape, stream, &e),
        },
        ("GET", true) => match store.open_content(&owner, id) {
            Ok((m, f)) => {
                if matches!(shape, Shape::Messages { .. }) && !m.downloadable {
                    let body = format!(
                        "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":{},\"details\":{{\"error_code\":\"file_not_downloadable\"}}}}}}",
                        jq(&format!("file '{id}' is not downloadable: uploaded files are not (the OpenAI shape of this endpoint serves them)"))
                    );
                    return write_json(stream, 400, &body);
                }
                send_content(stream, &m, f)
            }
            Err(e) => file_error(shape, stream, &e),
        },
        _ => error(
            shape,
            stream,
            404,
            &format!("unknown endpoint {} {}", req.method, req.path),
        ),
    }
}

fn send_content(stream: &mut Conn, m: &FileMeta, mut f: std::fs::File) {
    let name: String = m
        .filename
        .chars()
        .map(|c| {
            if c == '"' || c == '\\' || !c.is_ascii() {
                '_'
            } else {
                c
            }
        })
        .collect();
    // a type read back from a file written before types were checked is not sent as it is
    let mime = if is_media_type(&m.mime_type) {
        m.mime_type.as_str()
    } else {
        "application/octet-stream"
    };
    let head = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: {}\r\n\
         Content-Length: {}\r\n\
         Content-Disposition: attachment; filename=\"{name}\"\r\n\
         Cache-Control: no-store\r\n\
         Access-Control-Allow-Origin: *\r\n\
         {}\
         Connection: close\r\n\r\n",
        mime,
        m.bytes,
        stream.hsts_line()
    );
    if stream.write_all(head.as_bytes()).is_ok() {
        let _ = std::io::copy(&mut (&mut f).take(m.bytes), stream);
    }
    let _ = stream.flush();
}

// ------------------------------------------------------------------------------------------------
// file_id sources
// ------------------------------------------------------------------------------------------------


/// Whether `mime` (an essence, lower case) is a text type: the file is UTF-8 text.
pub(super) fn is_text(mime: &str) -> bool {
    mime.starts_with("text/")
        || matches!(
            mime,
            "application/json" | "application/jsonl" | "application/x-ndjson" | "application/xml"
        )
}

fn obj(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn s(v: &str) -> JsonValue {
    JsonValue::Str(v.to_string())
}

fn get_mut<'a>(v: &'a mut JsonValue, key: &str) -> Option<&'a mut JsonValue> {
    match v {
        JsonValue::Object(e) => e.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

/// Reads `id` for use in a request: its metadata and bytes. All the files one request names hold
/// at most the size an inline request body may have, together (`left`: what is left of it).
struct Resolver<'a> {
    store: Option<&'a FileStore>,
    /// `None`: the request is let in by no credential, and no file is read for it.
    owner: Option<Owner>,
    left: std::cell::Cell<u64>,
}

impl Resolver<'_> {
    fn read(&self, id: &str, path: &str) -> Result<(FileMeta, Vec<u8>), String> {
        let Some(store) = self.store else {
            return Err(format!(
                "{path}: file_id sources need the Files API, which is off on this server (start it with --files-dir <dir>)"
            ));
        };
        let Some(owner) = &self.owner else {
            return Err(format!("{path}: {NO_OWNER}"));
        };
        let left = self.left.get();
        match store.read_limited(owner, id, left) {
            Ok(Ok(x)) => {
                self.left.set(left - x.1.len() as u64);
                Ok(x)
            }
            Ok(Err(size)) if size > MAX_REQUEST_BODY_BYTES as u64 => Err(format!(
                "{path}: file '{id}' has {size} bytes, more than a request may hold ({MAX_REQUEST_BODY_BYTES})"
            )),
            Ok(Err(size)) => Err(format!(
                "{path}: file '{id}' ({size} bytes) takes the files this request names past the {MAX_REQUEST_BODY_BYTES} bytes a request may hold together"
            )),
            Err(FileError::NotFound(_)) => Err(format!("{path}: file '{id}' not found")),
            Err(e) => Err(format!("{path}: {}", e.message())),
        }
    }

    /// A Messages `source` object: a `file` source rewritten into the inline source it stands
    /// for; any other source is left as it is.
    fn message_source(&self, src: &mut JsonValue, image: bool, path: &str) -> Result<(), String> {
        if src.get("type").and_then(JsonValue::as_str) != Some("file") {
            return Ok(());
        }
        let id = src
            .get("file_id")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("{path}.file_id: Field required (a string)"))?
            .to_string();
        let (meta, bytes) = self.read(&id, path)?;
        *src = if image {
            if !meta.mime_type.starts_with("image/") {
                return Err(format!(
                    "{path}: file '{id}' is {}, not an image",
                    meta.mime_type
                ));
            }
            obj(vec![
                ("type", s("base64")),
                ("media_type", s(&meta.mime_type)),
                ("data", JsonValue::Str(base64::encode(&bytes))),
            ])
        } else {
            // a document of any type stays its bytes here: the request's document expansion
            // reads it (a text file too), counted with the request's other documents
            obj(vec![
                ("type", s("base64")),
                ("media_type", s(&meta.mime_type)),
                ("data", JsonValue::Str(base64::encode(&bytes))),
            ])
        };
        Ok(())
    }

    /// `current`: the blocks came with the last user message; a tool's result never does.
    fn message_blocks(&self, blocks: &mut [JsonValue], current: bool, in_results: bool, path: &str, told: &mut Vec<String>) -> Result<(), String> {
        for (i, b) in blocks.iter_mut().enumerate() {
            let p = format!("{path}.{i}");
            let kind = b
                .get("type")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            match kind.as_str() {
                "image" | "document" => {
                    let read = get_mut(b, "source").map_or(Ok(()), |src| self.message_source(src, kind == "image", &format!("{p}.source")));
                    if let Err(e) = read {
                        unread(b, current, "text", e, told)?;
                    }
                }
                "tool_result" => {
                    if let Some(JsonValue::Array(inner)) = get_mut(b, "content") {
                        self.message_blocks(inner, in_results, in_results, &format!("{p}.content"), told)?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// A chat `file` part that names a `file_id`, rewritten into the part it stands for.
    fn chat_part(&self, part: &mut JsonValue, path: &str) -> Result<(), String> {
        let Some(id) = part
            .get("file")
            .and_then(|f| f.get("file_id"))
            .and_then(JsonValue::as_str)
            .map(str::to_string)
        else {
            return Ok(());
        };
        let (meta, bytes) = self.read(&id, path)?;
        *part = if meta.mime_type.starts_with("image/") {
            let url = format!("data:{};base64,{}", meta.mime_type, base64::encode(&bytes));
            obj(vec![
                ("type", s("image_url")),
                ("image_url", obj(vec![("url", JsonValue::Str(url))])),
            ])
        } else if is_text(&meta.mime_type) {
            // read by the request's document expansion, counted with its other documents;
            // without a filename, so its text reads as the file's text alone
            let data = format!("data:{};base64,{}", meta.mime_type, base64::encode(&bytes));
            obj(vec![
                ("type", s("file")),
                ("file", obj(vec![("file_data", JsonValue::Str(data))])),
            ])
        } else {
            let data = format!("data:{};base64,{}", meta.mime_type, base64::encode(&bytes));
            obj(vec![
                ("type", s("file")),
                (
                    "file",
                    obj(vec![
                        ("filename", s(&meta.filename)),
                        ("file_data", JsonValue::Str(data)),
                    ]),
                ),
            ])
        };
        Ok(())
    }

    /// A Responses `input_image` part that names an uploaded file (`file_id`), rewritten into an
    /// `input_image` carrying its `image_url` data URL (keeping any other non-null fields such as
    /// `detail`). Refuses non-image files and parts that set both `image_url` and `file_id`.
    // TODO(rusty-bends-overhaul): every Responses input_image file_id is read through Resolver::read
    // under the shared request byte budget and accepted only when its recorded MIME type is image/*.
    fn responses_image_part(&self, part: &mut JsonValue, path: &str) -> Result<(), String> {
        let Some(fid) = part.get("file_id").filter(|v| !matches!(v, JsonValue::Null)) else {
            return Ok(());
        };
        if part
            .get("image_url")
            .is_some_and(|v| !matches!(v, JsonValue::Null))
        {
            return Err(format!(
                "{path}: an input_image part cannot set both image_url and file_id"
            ));
        }
        let id = fid
            .as_str()
            .ok_or_else(|| format!("{path}.file_id: Field required (a string)"))?
            .to_string();
        let (meta, bytes) = self.read(&id, path)?;
        if !meta.mime_type.starts_with("image/") {
            return Err(format!(
                "{path}: file '{id}' is {}, not an image",
                meta.mime_type
            ));
        }
        let url = format!("data:{};base64,{}", meta.mime_type, base64::encode(&bytes));
        let mut out = vec![
            ("type".to_string(), s("input_image")),
            ("image_url".to_string(), JsonValue::Str(url)),
        ];
        if let Some(fields) = part.as_object() {
            for (k, v) in fields {
                if !matches!(k.as_str(), "type" | "image_url" | "file_id")
                    && !matches!(v, JsonValue::Null)
                {
                    out.push((k.clone(), v.clone()));
                }
            }
        }
        *part = JsonValue::Object(out);
        Ok(())
    }

    /// A Responses `input_file` part that names an uploaded file, in the shape of a part that
    /// carries it: an image as `input_image`, anything else (a PDF, a text file) as `input_file`
    /// with its `file_data` (`documents.rs` reads it, a text file without its filename).
    fn responses_part(&self, part: &mut JsonValue, path: &str) -> Result<(), String> {
        let Some(id) = part
            .get("file_id")
            .and_then(JsonValue::as_str)
            .map(str::to_string)
        else {
            return Ok(());
        };
        let (meta, bytes) = self.read(&id, path)?;
        *part = if meta.mime_type.starts_with("image/") {
            let url = format!("data:{};base64,{}", meta.mime_type, base64::encode(&bytes));
            obj(vec![
                ("type", s("input_image")),
                ("image_url", JsonValue::Str(url)),
            ])
        } else if is_text(&meta.mime_type) {
            // read by the request's document expansion, counted with its other documents;
            // without a filename, so its text reads as the file's text alone
            let data = format!("data:{};base64,{}", meta.mime_type, base64::encode(&bytes));
            obj(vec![
                ("type", s("input_file")),
                ("file_data", JsonValue::Str(data)),
            ])
        } else {
            let data = format!("data:{};base64,{}", meta.mime_type, base64::encode(&bytes));
            obj(vec![
                ("type", s("input_file")),
                ("filename", s(&meta.filename)),
                ("file_data", JsonValue::Str(data)),
            ])
        };
        Ok(())
    }
}

fn resolver<'a>(state: &'a AppState, req: &HttpRequest) -> Resolver<'a> {
    Resolver {
        store: state.files.as_deref(),
        owner: owner_of(state, req),
        left: std::cell::Cell::new(MAX_REQUEST_BODY_BYTES as u64),
    }
}

/// A Messages request body with its `file` sources resolved. Like the other two, it returns the files
/// left out (`documents::unread`).
pub(super) fn resolve_messages(
    state: &AppState,
    req: &HttpRequest,
    body: &mut JsonValue,
) -> Result<Vec<String>, String> {
    let r = resolver(state, req);
    let mut told = Vec::new();
    let Some(JsonValue::Array(msgs)) = get_mut(body, "messages") else {
        return Ok(told);
    };
    let last = last_own_message(msgs);
    for (i, current) in newest_first(msgs.len(), last) {
        if let Some(JsonValue::Array(blocks)) = get_mut(&mut msgs[i], "content") {
            r.message_blocks(blocks, current, last.is_none(), &format!("messages.{i}.content"), &mut told)?;
        }
    }
    Ok(told)
}

/// A chat-completions request body with its `file_id` parts resolved.
pub(super) fn resolve_chat(
    state: &AppState,
    req: &HttpRequest,
    body: &mut JsonValue,
) -> Result<Vec<String>, String> {
    let r = resolver(state, req);
    let mut told = Vec::new();
    let Some(JsonValue::Array(msgs)) = get_mut(body, "messages") else {
        return Ok(told);
    };
    for (i, current) in newest_first(msgs.len(), last_user(msgs)) {
        if let Some(JsonValue::Array(parts)) = get_mut(&mut msgs[i], "content") {
            for (j, p) in parts.iter_mut().enumerate() {
                if p.get("type").and_then(JsonValue::as_str) == Some("file") {
                    if let Err(e) = r.chat_part(p, &format!("messages.{i}.content.{j}")) {
                        unread(p, current, "text", e, &mut told)?;
                    }
                }
            }
        }
    }
    Ok(told)
}

/// A Responses request body with its `input_file` and `input_image` parts that name uploaded
/// files resolved.
pub(super) fn resolve_responses(
    state: &AppState,
    req: &HttpRequest,
    body: &mut JsonValue,
) -> Result<Vec<String>, String> {
    resolve_responses_with(&resolver(state, req), body)
}

fn resolve_responses_with(r: &Resolver<'_>, body: &mut JsonValue) -> Result<Vec<String>, String> {
    let mut told = Vec::new();
    let Some(JsonValue::Array(items)) = get_mut(body, "input") else {
        return Ok(told);
    };
    for (i, current) in newest_first(items.len(), last_user(items)) {
        let is_tool_output =
            items[i].get("type").and_then(JsonValue::as_str) == Some("function_call_output");
        let field = if is_tool_output { "output" } else { "content" };
        if let Some(JsonValue::Array(parts)) = get_mut(&mut items[i], field) {
            for (j, p) in parts.iter_mut().enumerate() {
                let path = format!("input[{i}].{field}[{j}]");
                let res = match p.get("type").and_then(JsonValue::as_str) {
                    Some("input_file") if !is_tool_output => r.responses_part(p, &path),
                    Some("input_image") => r.responses_image_part(p, &path),
                    _ => continue,
                };
                if let Err(e) = res {
                    unread(p, current, "input_text", e, &mut told)?;
                }
            }
        }
    }
    Ok(told)
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
