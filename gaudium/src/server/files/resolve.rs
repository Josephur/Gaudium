//! Puts the content of an uploaded file where a request names its `file_id`.

use crate::base64;
use crate::json::JsonValue;

use super::super::chat::last_user;
use super::super::documents::{last_own_message, newest_first, unread};
use super::super::file_store::{FileError, FileMeta, FileStore, Owner};
use super::super::{AppState, HttpRequest, MAX_REQUEST_BODY_BYTES};
use super::{is_text, owner_of, NO_OWNER};

fn obj(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

pub(super) fn s(v: &str) -> JsonValue {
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
pub(super) struct Resolver<'a> {
    pub(super) store: Option<&'a FileStore>,
    /// `None`: the request is let in by no credential, and no file is read for it.
    pub(super) owner: Option<Owner>,
    pub(super) left: std::cell::Cell<u64>,
}

impl Resolver<'_> {
    pub(super) fn read(&self, id: &str, path: &str) -> Result<(FileMeta, Vec<u8>), String> {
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
pub(in crate::server) fn resolve_messages(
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
pub(in crate::server) fn resolve_chat(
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
pub(in crate::server) fn resolve_responses(
    state: &AppState,
    req: &HttpRequest,
    body: &mut JsonValue,
) -> Result<Vec<String>, String> {
    resolve_responses_with(&resolver(state, req), body)
}

pub(super) fn resolve_responses_with(r: &Resolver<'_>, body: &mut JsonValue) -> Result<Vec<String>, String> {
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
