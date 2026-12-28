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

use super::conn::Conn;
use super::file_store::{FileError, FileMeta, FileStore, Owner};
use super::multipart::{boundary, BodyReader, Multipart};
use super::readout::jq;
use super::{anthropic, write_error, write_json, AppState, HttpRequest};

mod resolve;
mod routes;
#[cfg(test)]
mod tests;

pub(super) use resolve::{resolve_chat, resolve_messages, resolve_responses};
pub(super) use routes::{handle_file, handle_list, is_text};
#[cfg(test)]
use resolve::{resolve_responses_with, Resolver};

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
