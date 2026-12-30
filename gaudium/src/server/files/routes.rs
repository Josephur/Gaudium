//! The routes of the Files API that list, read and delete files.

use std::io::{Read, Write};

use super::super::conn::Conn;
use super::super::file_store::{is_media_type, FileMeta};
use super::super::readout::jq;
use super::super::{write_json, AppState, HttpRequest};
use super::{
    error, file_error, object_json, owner_of, shape_of, store, Shape, NO_OWNER,
};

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
pub(in crate::server) fn handle_list(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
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
pub(in crate::server) fn handle_file(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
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
pub(in crate::server) fn is_text(mime: &str) -> bool {
    mime.starts_with("text/")
        || matches!(
            mime,
            "application/json" | "application/jsonl" | "application/x-ndjson" | "application/xml"
        )
}
