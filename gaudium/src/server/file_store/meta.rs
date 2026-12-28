//! File id parsing, filename sanitization, MIME sniffing, and atomic metadata serialization.

use super::*;

/// The counter value of an id `file-<12 hex digits><12 hex digits>`.
pub(super) fn id_num(id: &str) -> Option<u64> {
    let rest = id.strip_prefix("file-")?;
    if rest.len() != 24 || !rest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(&rest[..12], 16).ok()
}

/// Random bits for the second half of an id (so ids are not guessed from the counter).
pub(super) fn id_tail() -> u64 {
    let mut b = [0u8; 8];
    if fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut b))
        .is_err()
    {
        let t = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        b = (t ^ u64::from(std::process::id()).rotate_left(32)).to_le_bytes();
    }
    u64::from_le_bytes(b) & ((1 << 48) - 1)
}

pub(super) fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The name a file is kept under: the last path component, without control characters, at
/// most 255 characters; `unnamed` when nothing is left.
pub fn clean_filename(raw: &str) -> String {
    let last = raw.rsplit(['/', '\\']).next().unwrap_or("");
    let name: String = last
        .chars()
        .filter(|c| !c.is_control())
        .take(MAX_FILENAME_CHARS)
        .collect();
    let name = name.trim();
    if name.is_empty() || name == "." || name == ".." {
        "unnamed".into()
    } else {
        name.to_string()
    }
}

/// A file's media type: what its first bytes show (images, PDF), else the type the client gave,
/// else what its name's extension says, else `text/plain` for UTF-8 text, else
/// `application/octet-stream`.
pub fn detect_mime(hint: Option<&str>, filename: &str, head: &[u8]) -> String {
    let magic: &[(&[u8], &str)] = &[
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"GIF87a", "image/gif"),
        (b"GIF89a", "image/gif"),
        (b"%PDF-", "application/pdf"),
    ];
    for (m, t) in magic {
        if head.starts_with(m) {
            return (*t).into();
        }
    }
    if head.len() >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"WEBP" {
        return "image/webp".into();
    }
    if let Some(h) = hint {
        let t = h
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if is_media_type(&t) && t != "application/octet-stream" {
            return t;
        }
    }
    let ext = filename
        .rsplit_once('.')
        .map(|(_, e)| e.to_ascii_lowercase())
        .unwrap_or_default();
    let by_ext = match ext.as_str() {
        "txt" | "text" | "log" => Some("text/plain"),
        "md" | "markdown" => Some("text/markdown"),
        "csv" => Some("text/csv"),
        "html" | "htm" => Some("text/html"),
        "xml" => Some("application/xml"),
        "json" => Some("application/json"),
        "jsonl" | "ndjson" => Some("application/jsonl"),
        "pdf" => Some("application/pdf"),
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "gif" => Some("image/gif"),
        "webp" => Some("image/webp"),
        _ => None,
    };
    if let Some(t) = by_ext {
        return t.into();
    }
    let text = match std::str::from_utf8(head) {
        Ok(_) => true,
        // a character cut at the end of the sniffed bytes
        Err(e) => e.error_len().is_none() && head.len() - e.valid_up_to() < 4,
    };
    if text && !head.contains(&0) {
        "text/plain".into()
    } else {
        "application/octet-stream".into()
    }
}

/// Whether `t` is a media type `type/subtype` of HTTP token characters (RFC 9110), at most 255
/// bytes: nothing that could end a header line or break the header it is sent in.
pub fn is_media_type(t: &str) -> bool {
    let token = |s: &str| {
        !s.is_empty()
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
    };
    t.len() <= 255 && t.split_once('/').is_some_and(|(a, b)| token(a) && token(b))
}

/// Writes `bytes` to `path` through a temporary file and a rename.
pub(super) fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)
}

pub(super) fn meta_json(m: &FileMeta) -> String {
    format!(
        "{{\"id\":{},\"filename\":{},\"bytes\":{},\"created_at\":{},\"purpose\":{},\"mime_type\":{},\"downloadable\":{},\"owner\":{}}}\n",
        jq(&m.id),
        jq(&m.filename),
        m.bytes,
        m.created_at,
        jq(&m.purpose),
        jq(&m.mime_type),
        m.downloadable,
        jq(&m.owner)
    )
}

pub(super) fn meta_from_json(text: &str, num: u64) -> Option<FileMeta> {
    let v: JsonValue = parse_json(text).ok()?;
    let s = |k: &str| v.get(k).and_then(JsonValue::as_str).map(str::to_string);
    Some(FileMeta {
        id: s("id")?,
        filename: s("filename")?,
        bytes: v.get("bytes")?.as_u64()?,
        created_at: v.get("created_at")?.as_u64()?,
        purpose: s("purpose")?,
        mime_type: s("mime_type")?,
        downloadable: v.get("downloadable")?.as_bool()?,
        owner: s("owner")?,
        num,
    })
}

