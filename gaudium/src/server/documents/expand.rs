//! Turns the document parts of a request into text and page images, for each of the three APIs.

use crate::json::JsonValue;
use crate::pdf;

use super::{
    admit, bytes_text, data_url, decode_base64, field_mut, image_block, insert_after, keep,
    kind, last_own_message, newest_first, obj, read_as, s, unread, Ctx, Read, R,
};

/// Rewrites the Messages request's document blocks whose source is a PDF or a text file
/// (`base64`, or a `url`) into text sources, and counts the documents that carry their text
/// (`text` and `content` sources) with them, so the translation decodes nothing. Returns the
/// request fields accepted but not applied (`citations`) and the documents left out ([`unread`]).
pub(in crate::server) fn expand_messages(body: &mut JsonValue, ctx: &Ctx) -> R<Vec<String>> {
    let mut ignored = Vec::new();
    let req = &mut pdf::Request::new(&ctx.limits);
    let Some(JsonValue::Array(messages)) = field_mut(body, "messages") else {
        return Ok(ignored);
    };
    let last = last_own_message(messages);
    for (i, current) in newest_first(messages.len(), last) {
        let Some(JsonValue::Array(blocks)) = field_mut(&mut messages[i], "content") else {
            continue;
        };
        // the images of a document's scanned pages follow it
        let mut extra = Vec::new();
        for (j, b) in blocks.iter_mut().enumerate() {
            let p = format!("messages.{i}.content.{j}");
            match kind(b) {
                "document" => {
                    let images = document_or_note(b, current, &p, ctx, req, &mut ignored)?;
                    if !images.is_empty() {
                        extra.push((j, images.iter().map(image_block).collect()));
                    }
                }
                "tool_result" => {
                    if let Some(JsonValue::Array(inner)) = field_mut(b, "content") {
                        let mut inner_extra = Vec::new();
                        for (k, x) in inner.iter_mut().enumerate() {
                            if kind(x) == "document" {
                                let p = format!("{p}.content.{k}");
                                let images = document_or_note(x, last.is_none(), &p, ctx, req, &mut ignored)?;
                                if !images.is_empty() {
                                    inner_extra.push((k, images.iter().map(image_block).collect()));
                                }
                            }
                        }
                        insert_after(inner, inner_extra);
                    }
                }
                _ => {}
            }
        }
        insert_after(blocks, extra);
    }
    Ok(ignored)
}

/// [`document`], and [`unread`] for one that cannot be read. The translation refuses some documents
/// (a type this server does not read, a missing source); those are left out here too.
fn document_or_note(b: &mut JsonValue, current: bool, path: &str, ctx: &Ctx, req: &mut pdf::Request, ignored: &mut Vec<String>) -> R<Vec<pdf::PageImage>> {
    let read = document(b, path, ctx, req, ignored).and_then(|images| {
        let is_text = b.get("source").is_some_and(|x| kind(x) == "text" && x.get("data").and_then(JsonValue::as_str).is_some());
        if !current && !is_text {
            super::super::anthropic::document_text(b, path)?;
        }
        Ok(images)
    });
    match read {
        Ok(images) => Ok(images),
        Err(e) => unread(b, current, "text", e, ignored).map(|()| Vec::new()),
    }
}

/// Rewrites one document block's source into text; returns the images of its scanned pages.
pub(super) fn document(
    b: &mut JsonValue,
    path: &str,
    ctx: &Ctx,
    req: &mut pdf::Request,
    ignored: &mut Vec<String>,
) -> R<Vec<pdf::PageImage>> {
    if b.get("citations")
        .and_then(|c| c.get("enabled"))
        .and_then(JsonValue::as_bool)
        == Some(true)
    {
        ignored.push(format!("{path}.citations (citations are not served)"));
    }
    let Some(src) = b.get("source").filter(|x| x.as_object().is_some()) else {
        return Ok(Vec::new()); // the translation reports the missing source
    };
    let sp = format!("{path}.source");
    let (text, images) = match kind(src) {
        "base64" => {
            let media = src
                .get("media_type")
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            // a PDF, a text file, or a generic binary type whose bytes show a PDF; the refusal
            // of other types stays for the translation, which decodes nothing
            let how = read_as(media);
            if how == Read::Other {
                return Ok(Vec::new());
            }
            let Some(data) = src.get("data").and_then(JsonValue::as_str) else {
                return Err(format!("{sp}.data: Field required (a string)"));
            };
            admit(req, path)?;
            let bytes = decode_base64(data, &format!("{sp}.data"))?;
            if how == Read::Sniff && !pdf::is_pdf(&bytes) {
                return Ok(Vec::new());
            }
            bytes_text(&bytes, media, ctx, req, path)?
        }
        // text the request carries: counted as a document, and its bytes as kept text, like
        // the text a decoded document yields
        "text" => {
            admit(req, path)?;
            if let Some(t) = src.get("data").and_then(JsonValue::as_str) {
                keep(req, t.len(), path)?;
            }
            return Ok(Vec::new());
        }
        "content" => {
            admit(req, path)?;
            let n = match src.get("content") {
                Some(JsonValue::Str(t)) => t.len(),
                Some(JsonValue::Array(parts)) => parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(JsonValue::as_str))
                    .map(str::len)
                    .sum(),
                _ => 0,
            };
            keep(req, n, path)?;
            return Ok(Vec::new());
        }
        "url" => {
            let Some(url) = src.get("url").and_then(JsonValue::as_str) else {
                return Err(format!("{sp}.url: Field required (a string)"));
            };
            let Some(fetch) = ctx.fetch else {
                return Err(format!(
                    "{sp}: document url sources are fetched through the server's outbound proxy, which is off (start the server with --mcp-proxy and an allow-list that names the host); send the document as base64"
                ));
            };
            admit(req, path)?;
            let (bytes, ctype) =
                fetch(url, ctx.limits.max_bytes).map_err(|e| format!("{sp}: {e}"))?;
            bytes_text(&bytes, ctype.as_deref().unwrap_or(""), ctx, req, path)?
        }
        _ => return Ok(Vec::new()),
    };
    if let Some(slot) = field_mut(b, "source") {
        *slot = obj(vec![
            ("type", s("text")),
            ("media_type", s("text/plain")),
            ("data", JsonValue::Str(text)),
        ]);
    }
    Ok(images)
}

/// Rewrites the chat request's `file` content parts that carry their data
/// (`{"type":"file","file":{"file_data":"data:application/pdf;base64,...","filename":...}}`)
/// into text parts. A part of the last user message that names an uploaded file (`file_id`) is left
/// for the renderer, which refuses it. Returns the documents left out ([`unread`]).
pub(in crate::server) fn expand_chat(body: &mut JsonValue, ctx: &Ctx) -> R<Vec<String>> {
    let mut told = Vec::new();
    let Some(JsonValue::Array(messages)) = field_mut(body, "messages") else {
        return Ok(told);
    };
    let req = &mut pdf::Request::new(&ctx.limits);
    for (i, current) in newest_first(messages.len(), super::super::chat::last_user(messages)) {
        let Some(JsonValue::Array(parts)) = field_mut(&mut messages[i], "content") else {
            continue;
        };
        let mut extra = Vec::new();
        for (j, part) in parts.iter_mut().enumerate() {
            if kind(part) != "file" {
                continue;
            }
            let path = format!("messages[{i}].content[{j}].file");
            let file = part.get("file").filter(|f| f.as_object().is_some());
            let read = match (file, file.and_then(|f| f.get("file_data")).and_then(JsonValue::as_str)) {
                (None, _) => Err(format!("{path}: a file content part needs a 'file' object")),
                (Some(file), Some(data)) => file_data_text(data, ctx, req, &path).map(|(text, images)| (named(file, text), images)),
                (Some(_), None) if current => continue,
                (Some(_), None) => Err(format!("{path}: {}", super::super::chat::NEEDS_FILE_DATA)),
            };
            let (text, images) = match read {
                Ok(x) => x,
                Err(e) => {
                    unread(part, current, "text", e, &mut told)?;
                    continue;
                }
            };
            *part = obj(vec![("type", s("text")), ("text", JsonValue::Str(text))]);
            if !images.is_empty() {
                let parts = images.iter().map(|im| {
                    obj(vec![
                        ("type", s("image_url")),
                        ("image_url", obj(vec![("url", JsonValue::Str(data_url(im)))])),
                    ])
                });
                extra.push((j, parts.collect()));
            }
        }
        insert_after(parts, extra);
    }
    Ok(told)
}

/// The text of a part's `file_data`: a base64 data URL (`data:<type>;base64,...`), or bare
/// base64 without a type. The document is counted before it is decoded.
fn file_data_text(
    data: &str,
    ctx: &Ctx,
    req: &mut pdf::Request,
    path: &str,
) -> R<(String, Vec<pdf::PageImage>)> {
    let (media, b64) = match data.strip_prefix("data:") {
        Some(rest) => match rest.split_once(',') {
            Some((head, b64)) if head.ends_with(";base64") => {
                (head.trim_end_matches(";base64").to_string(), b64)
            }
            _ => {
                return Err(format!(
                    "{path}.file_data: must be a base64 data URL (data:<type>;base64,...)"
                ))
            }
        },
        None => (String::new(), data),
    };
    admit(req, path)?;
    let bytes = decode_base64(b64, &format!("{path}.file_data"))?;
    bytes_text(&bytes, &media, ctx, req, path)
}

/// `text` led by the part's `filename`, when it gives one.
fn named(part: &JsonValue, text: String) -> String {
    match part
        .get("filename")
        .and_then(JsonValue::as_str)
        .filter(|n| !n.is_empty())
    {
        Some(name) => format!("{name}\n\n{text}"),
        None => text,
    }
}

/// Rewrites the Responses request's `input_file` parts that carry their document (`file_data`,
/// a base64 data URL, or `file_url`, fetched as a Messages document `url` is) into
/// `input_text` parts, before the request is translated. A part that names an uploaded file
/// (`file_id`) was given its `file_data` before (`files::resolve_responses`); one with none of
/// them in the last user message is left for the translation, which refuses it. Returns the documents
/// left out ([`unread`]).
pub(in crate::server) fn expand_responses(body: &mut JsonValue, ctx: &Ctx) -> R<Vec<String>> {
    let mut told = Vec::new();
    let Some(JsonValue::Array(items)) = field_mut(body, "input") else {
        return Ok(told); // a string input holds no parts
    };
    let req = &mut pdf::Request::new(&ctx.limits);
    for (i, current) in newest_first(items.len(), super::super::chat::last_user(items)) {
        let Some(JsonValue::Array(parts)) = field_mut(&mut items[i], "content") else {
            continue;
        };
        let mut extra = Vec::new();
        for (j, part) in parts.iter_mut().enumerate() {
            if kind(part) != "input_file" {
                continue;
            }
            let path = format!("input[{i}].content[{j}]");
            let read = if let Some(data) = part.get("file_data").and_then(JsonValue::as_str) {
                file_data_text(data, ctx, req, &path)
            } else if let Some(url) = part.get("file_url").and_then(JsonValue::as_str) {
                file_url_text(url, ctx, req, &path)
            } else if current {
                continue;
            } else {
                Err(format!("{path}: an input_file part needs file_data, file_url or file_id"))
            };
            let (text, images) = match read {
                Ok(x) => x,
                Err(e) => {
                    unread(part, current, "input_text", e, &mut told)?;
                    continue;
                }
            };
            let text = named(part, text);
            *part = obj(vec![("type", s("input_text")), ("text", JsonValue::Str(text))]);
            if !images.is_empty() {
                let parts = images.iter().map(|im| {
                    obj(vec![
                        ("type", s("input_image")),
                        ("image_url", JsonValue::Str(data_url(im))),
                    ])
                });
                extra.push((j, parts.collect()));
            }
        }
        insert_after(parts, extra);
    }
    Ok(told)
}

/// The text of a part's `file_url`, fetched as a Messages document `url` is.
fn file_url_text(url: &str, ctx: &Ctx, req: &mut pdf::Request, path: &str) -> R<(String, Vec<pdf::PageImage>)> {
    let Some(fetch) = ctx.fetch else {
        return Err(format!(
            "{path}.file_url: file urls are fetched through the server's outbound proxy, which is off (start the server with --mcp-proxy and an allow-list that names the host); send file_data"
        ));
    };
    admit(req, path)?;
    let (bytes, ctype) = fetch(url, ctx.limits.max_bytes).map_err(|e| format!("{path}.file_url: {e}"))?;
    bytes_text(&bytes, ctype.as_deref().unwrap_or(""), ctx, req, path)
}
