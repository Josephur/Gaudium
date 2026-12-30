//! Documents in requests: Messages `document` blocks with a PDF or text source (`base64` or
//! `url`), chat-completions `file` parts and Responses `input_file` parts (`file_data` or
//! `file_url`) become the text of the document before the request is translated and rendered,
//! so the translation decodes nothing.
//!
//! The media type a document is sent with decides how it is read (`read_as`): a PDF type as a
//! PDF, a text type as UTF-8 text (even when the text mentions `%PDF-`), and no type or a
//! generic binary one (`application/octet-stream`) by its bytes: a PDF when its first 1,024
//! bytes show the PDF header, else UTF-8 text. A `url` source's type is its response's
//! `Content-Type`, an uploaded file's the type the file store recorded.
//!
//! A PDF is reduced to its text layer (`crate::pdf`), page by page. For a model that takes
//! images, a page without text (a scanned page) is read as the images it draws
//! (`crate::pdf::extract`): they follow the document as image blocks (image parts), within the
//! model's media limits, and the document's text says which image shows which page. A page with
//! text stays text. A PDF that gives neither text nor an image is refused with a 400 that says
//! so. Pages are not rendered: vector drawings and text drawn as outlines are not seen.
//!
//! A `url` source (and a Responses `file_url`) is fetched only through the MCP proxy's
//! outbound rules (`McpProxy::fetch_document`, a request of the server's own decided by the
//! proxy's gate on the verdicts of the request that names it, `gaudium/decisions/src/mcp_proxy.rs`), and
//! only when the server was started with the proxy on; otherwise it is refused with a 400 that
//! says how to send the document instead. Uploaded files (`file` sources, `file_id` parts) are
//! read from the file store before (`files.rs`), so they arrive here as inline data, text files
//! too.
//!
//! The documents of one request are charged together to one [`pdf::Request`] budget (verified
//! like the budgets of one PDF), whatever their type and however they were sent: each is
//! counted before it is decoded or fetched, its text before it is kept, and the heap the
//! expansion holds across all of them is checked at every charge, so many documents that each
//! fit cannot add up past the caps. A Messages document that carries its text (a `text` or
//! `content` source) is counted too, and its text charged as kept.

use crate::json::JsonValue;
use crate::pdf;

mod expand;
#[cfg(test)]
mod tests;

pub(super) use expand::{expand_chat, expand_messages, expand_responses};

/// Fetches a document URL: `(url, max_bytes)` -> (body, content type). `None`: the server
/// fetches no URLs.
pub(super) type Fetch<'a> = &'a dyn Fn(&str, u64) -> Result<(Vec<u8>, Option<String>), String>;

/// What the expansion may use.
pub(super) struct Ctx<'a> {
    pub limits: pdf::Limits,
    pub fetch: Option<Fetch<'a>>,
    /// The media limits of the request's model when it takes images: scanned pages are read as
    /// images within them (`None`: a text-only model, a scanned page is refused).
    pub page_images: Option<pdf::ImageLimits>,
}

type R<T> = Result<T, String>;

fn field_mut<'v>(v: &'v mut JsonValue, key: &str) -> Option<&'v mut JsonValue> {
    match v {
        JsonValue::Object(e) => e.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

fn kind(v: &JsonValue) -> &str {
    v.get("type").and_then(JsonValue::as_str).unwrap_or("")
}

fn obj(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn s(v: &str) -> JsonValue {
    JsonValue::Str(v.to_string())
}

/// The places of a conversation's messages in the order their documents are read, and whether each is
/// the last user message (`last`): that one first, then the newest, so that a request's budgets go to
/// them. Without a user message every message counts as it.
pub(super) fn newest_first(n: usize, last: Option<usize>) -> Vec<(usize, bool)> {
    match last {
        None => (0..n).map(|i| (i, true)).collect(),
        Some(l) => std::iter::once((l, true)).chain((0..n).rev().filter(|&i| i != l).map(|i| (i, false))).collect(),
    }
}

/// The last Messages request's message a user wrote: tool results are sent under the same role.
pub(super) fn last_own_message(messages: &[JsonValue]) -> Option<usize> {
    messages.iter().rposition(|m| {
        m.get("role").and_then(JsonValue::as_str) == Some("user")
            && match m.get("content") {
                Some(JsonValue::Array(blocks)) => blocks.iter().any(|b| kind(b) != "tool_result"),
                _ => true,
            }
    })
}

/// What becomes of a file or a document that cannot be read, by the rule of images, videos and clips
/// (`MediaPart::unusable`): it refuses the request when it came with the last user message, else the
/// model reads a note (a `text_type` part) in its place and the client is told why. A conversation
/// repeats its documents with every turn, so a refusal would repeat too.
// TODO(proof #1217): a document outside the last user message never refuses the request.
pub(super) fn unread(part: &mut JsonValue, current: bool, text_type: &str, why: String, told: &mut Vec<String>) -> R<()> {
    if current {
        return Err(why);
    }
    let name = ["title", "filename"].iter().find_map(|k| part.get(k)).or_else(|| part.get("file")?.get("filename"));
    let which = match name.and_then(JsonValue::as_str).filter(|n| !n.is_empty()) {
        Some(n) => format!("The file \"{n}\""),
        None => "A file".to_string(),
    };
    told.push(format!("file (left out: {why})"));
    *part = obj(vec![
        ("type", s(text_type)),
        ("text", JsonValue::Str(format!("[{which} is not shown: this server could not read it.]"))),
    ]);
    Ok(())
}

/// Counts one more document of the request, before it is decoded or fetched.
fn admit(req: &mut pdf::Request, path: &str) -> R<()> {
    // once a budget ran out, the older documents are not even decoded
    if req.is_full() {
        return Err(format!("{path}: the request's newer documents take all it may hold"));
    }
    req.admit().map_err(|e| format!("{path}: {e}"))
}

/// Charges `n` bytes of a document's text to the request's text budget, before it is kept.
fn keep(req: &mut pdf::Request, n: usize, path: &str) -> R<()> {
    req.keep(n as u64).map_err(|e| format!("{path}: {e}"))
}

/// How a document is read, by the media type it was sent with.
#[derive(Debug, PartialEq, Clone, Copy)]
enum Read {
    /// Named a PDF.
    Pdf,
    /// Named a text type: read as UTF-8 text, even when it mentions `%PDF-`.
    Text,
    /// Named no type, or a generic binary one: a PDF if its first bytes show one, else UTF-8
    /// text.
    Sniff,
    /// Named a type this server does not read.
    Other,
}

/// The essence of a media type (`type/subtype`, lower case, without parameters).
fn essence(media: &str) -> String {
    media
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

/// How a document sent as `media` is read. An explicit type is honoured; the bytes are sniffed
/// only when the type says nothing about them.
fn read_as(media: &str) -> Read {
    let m = essence(media);
    match m.as_str() {
        "application/pdf" | "application/x-pdf" => Read::Pdf,
        ""
        | "application/octet-stream"
        | "binary/octet-stream"
        | "application/binary"
        | "application/unknown" => Read::Sniff,
        _ if super::files::is_text(&m) => Read::Text,
        _ => Read::Other,
    }
}

/// The text of a document's bytes: a PDF's text layer, or UTF-8 text, charged to the
/// request's text budget before it is kept, and the images of a PDF's scanned pages (on a model
/// that takes images), charged to its image budget. The media type decides how it is read
/// (`read_as`).
fn bytes_text(
    bytes: &[u8],
    media: &str,
    ctx: &Ctx,
    req: &mut pdf::Request,
    path: &str,
) -> R<(String, Vec<pdf::PageImage>)> {
    let how = match read_as(media) {
        Read::Sniff if pdf::is_pdf(bytes) => Read::Pdf,
        Read::Sniff => Read::Text,
        r => r,
    };
    let mut images = Vec::new();
    let text = match how {
        Read::Pdf => {
            let mut e = pdf::extract(bytes, &ctx.limits, ctx.page_images.as_ref())
                .map_err(|e| format!("{path}: {e}"))?;
            images = std::mem::take(&mut e.images);
            let n: usize = images.iter().map(|im| im.bytes.len()).sum();
            req.keep_images(n as u64).map_err(|e| format!("{path}: {e}"))?;
            // the text says which image shows which page
            e.images = images
                .iter()
                .map(|im| pdf::PageImage {
                    page: im.page,
                    media: im.media,
                    bytes: Vec::new(),
                })
                .collect();
            e.text()
        }
        Read::Text => match std::str::from_utf8(bytes) {
            Ok(t) => t,
            Err(_) => return Err(not_utf8(&essence(media), path)),
        }
        .to_string(),
        Read::Sniff | Read::Other => return Err(unsupported(&essence(media), path)),
    };
    keep(req, text.len(), path)?;
    Ok((text, images))
}

/// A page image as a data URL.
fn data_url(im: &pdf::PageImage) -> String {
    format!(
        "data:{};base64,{}",
        im.media,
        crate::vision::media::base64_encode(&im.bytes)
    )
}

/// A page image as a Messages image block.
fn image_block(im: &pdf::PageImage) -> JsonValue {
    obj(vec![
        ("type", s("image")),
        (
            "source",
            obj(vec![
                ("type", s("base64")),
                ("media_type", s(im.media)),
                (
                    "data",
                    JsonValue::Str(crate::vision::media::base64_encode(&im.bytes)),
                ),
            ]),
        ),
    ])
}

/// Puts each `(index, items)` of `extra` right after the element at that index (ascending
/// indices).
fn insert_after(list: &mut Vec<JsonValue>, extra: Vec<(usize, Vec<JsonValue>)>) {
    for (at, items) in extra.into_iter().rev() {
        let at = (at + 1).min(list.len());
        list.splice(at..at, items);
    }
}

fn unsupported(media: &str, path: &str) -> String {
    let what = if media.is_empty() { "this" } else { media };
    format!(
        "{path}: {what} documents are not supported by this server (PDF and plain-text documents are); send the text"
    )
}

fn not_utf8(media: &str, path: &str) -> String {
    let what = if media.is_empty() { "the" } else { media };
    format!("{path}: {what} document is not UTF-8 text; send it as UTF-8")
}

fn decode_base64(data: &str, path: &str) -> R<Vec<u8>> {
    crate::base64::decode(data).ok_or_else(|| format!("{path}: invalid base64 data"))
}
