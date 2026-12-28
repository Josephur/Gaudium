//! Message, tool-call, and multimodal media-part conversion for chat templates.

use super::*;

pub(super) fn object(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

pub(super) fn set(obj: &mut JsonValue, key: &str, value: JsonValue) {
    if let JsonValue::Object(entries) = obj {
        match entries.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = value,
            None => entries.push((key.to_string(), value)),
        }
    }
}

pub(super) fn flag(body: &JsonValue, key: &str) -> Option<bool> {
    body.get(key).and_then(JsonValue::as_bool)
}

/// The URL of a media reference: a string, or an object holding it as `url` or `image_url`.
pub(super) fn media_url(v: &JsonValue) -> Option<&str> {
    match v {
        JsonValue::Str(s) => Some(s.as_str()),
        JsonValue::Object(_) => v
            .get("url")
            .and_then(JsonValue::as_str)
            .or_else(|| v.get("image_url").and_then(media_url)),
        _ => None,
    }
}

/// An image part's reference: `image_url` (a string or `{url}`), `image` or `url` (a string),
/// or a `source` block (`{type: "base64", media_type, data}` or `{type: "url", url}`).
pub(super) fn image_ref(p: &JsonValue) -> Result<MediaRef, String> {
    if let Some(src) = p.get("source").filter(|s| s.as_object().is_some()) {
        return match src.get("type").and_then(JsonValue::as_str) {
            Some("base64") => {
                let data = src
                    .get("data")
                    .and_then(JsonValue::as_str)
                    .ok_or("an image source of type base64 needs a string 'data'")?;
                let mt = src
                    .get("media_type")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("application/octet-stream");
                Ok(MediaRef::Image(format!("data:{mt};base64,{data}").into()))
            }
            Some("url") => src
                .get("url")
                .and_then(JsonValue::as_str)
                .map(|u| MediaRef::Image(u.into()))
                .ok_or_else(|| "an image source of type url needs a string 'url'".to_string()),
            _ => Err("an image source must be of type base64 or url".into()),
        };
    }
    ["image_url", "image", "url"]
        .iter()
        .find_map(|k| p.get(k).and_then(media_url))
        .map(|u| MediaRef::Image(u.into()))
        .ok_or_else(|| "an image content part needs image_url.url (a data: URL)".to_string())
}

/// A video can be an animated image or MP4 data URL, a bare list of frames, or
/// `{"frames": [<data URL> | {"url": ..} ..], "fps": F | "timestamps": [seconds ..]}`.
/// Media preparation checks the container and available decoder.
pub(super) fn video_ref(p: &JsonValue) -> Result<MediaRef, String> {
    let v = ["video", "input_video", "video_url"]
        .iter()
        .find_map(|k| p.get(k))
        .ok_or("a video content part needs 'video', 'input_video' or 'video_url'")?;
    let list = match v {
        JsonValue::Array(a) => Some(a.as_slice()),
        _ => v.get("frames").and_then(JsonValue::as_array),
    };
    let Some(list) = list else {
        return media_url(v)
            .map(|u| MediaRef::Animation(u.into()))
            .ok_or_else(|| {
                "a video needs a list of frames, {\"frames\": [...]}, or a data URL of an animation, MP4 or WebM file"
                    .to_string()
            });
    };
    if list.is_empty() {
        return Err("a video needs at least one frame".into());
    }
    let frames = list
        .iter()
        .map(|f| {
            media_url(f).map(DataUrl::from).ok_or_else(|| {
                "a frame must be a data: URL (a string, or an object with 'url')".to_string()
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let fps = match v.get("fps") {
        None | Some(JsonValue::Null) => None,
        Some(f) => Some(f.as_f64().ok_or("a video's fps must be a number")?),
    };
    let times = match v.get("timestamps") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Array(ts)) => Some(
            ts.iter()
                .map(|t| {
                    t.as_f64()
                        .ok_or("a video's timestamps must be numbers (seconds)")
                })
                .collect::<Result<Vec<_>, _>>()?,
        ),
        Some(_) => return Err("a video's timestamps must be a list of seconds".into()),
    };
    Ok(MediaRef::Frames { frames, fps, times })
}

/// An audio part's clip, as a data URL of a WAV file: `input_audio` (`{data: <base64>, format}`,
/// the chat-completions form; a format other than WAV is refused), `audio_url` (a string or
/// `{url}`), `audio` (a data URL), or a `source` block (`{type: "base64", media_type, data}`).
pub(super) fn audio_ref(p: &JsonValue) -> Result<MediaRef, String> {
    if let Some(ia) = p.get("input_audio") {
        let data = ia
            .get("data")
            .and_then(JsonValue::as_str)
            .ok_or("an input_audio part needs input_audio.data (a WAV file as base64)")?;
        if let Some(f) = ia.get("format").and_then(JsonValue::as_str) {
            if !f.eq_ignore_ascii_case("wav") {
                return Err(format!("input_audio.format '{f}': this server takes WAV files"));
            }
        }
        return Ok(MediaRef::Audio(if data.starts_with("data:") {
            data.into()
        } else {
            format!("data:audio/wav;base64,{data}").into()
        }));
    }
    if let Some(src) = p.get("source").filter(|s| s.as_object().is_some()) {
        if src.get("type").and_then(JsonValue::as_str) != Some("base64") {
            return Err("an audio source must be of type base64 (a WAV file)".into());
        }
        let data = src
            .get("data")
            .and_then(JsonValue::as_str)
            .ok_or("an audio source of type base64 needs a string 'data'")?;
        let mt = src.get("media_type").and_then(JsonValue::as_str).unwrap_or("audio/wav");
        return Ok(MediaRef::Audio(format!("data:{mt};base64,{data}").into()));
    }
    ["audio_url", "audio"]
        .iter()
        .find_map(|k| p.get(k).and_then(media_url))
        .map(|u| MediaRef::Audio(u.into()))
        .ok_or_else(|| {
            "an audio content part needs input_audio.data (a WAV file as base64) or audio_url.url (a data: URL)".to_string()
        })
}

/// A message's content parts as the template gets them. Text-only parts become one string (as
/// before image input). With an image or a video the parts stay a list, each media part reduced
/// to its type (the template writes its placeholder; the bytes stay out of the context) and
/// appended to `media` in order.
pub(super) fn convert_parts(
    parts: &[JsonValue],
    media: &mut Vec<MediaPart>,
    current: bool,
    keep_list: bool,
) -> Result<JsonValue, String> {
    let mut take = |kind, source: Result<MediaRef, String>| match source {
        Err(e) if current => Err(e),
        source => {
            media.push(MediaPart { kind, source, current });
            Ok(())
        }
    };
    let mut out: Vec<JsonValue> = Vec::with_capacity(parts.len());
    let mut text = String::new();
    let mut has_media = false;
    for p in parts {
        if p.as_object().is_none() {
            return Err("content parts must be objects".into());
        }
        let kind = p.get("type").and_then(JsonValue::as_str).unwrap_or("");
        match kind {
            "text" | "input_text" | "" if p.get("text").is_some() => {
                match p.get("text").and_then(JsonValue::as_str) {
                    Some(t) => {
                        text.push_str(t);
                        out.push(object(vec![
                            ("type", JsonValue::Str("text".into())),
                            ("text", JsonValue::Str(t.to_string())),
                        ]));
                    }
                    None => return Err("a text content part needs a string 'text'".into()),
                }
            }
            "image_url" | "image" | "input_image" => {
                take(MediaKind::Image, image_ref(p))?;
                has_media = true;
                out.push(object(vec![("type", JsonValue::Str("image".into()))]));
            }
            "input_video" | "video" | "video_url" => {
                take(MediaKind::Video, video_ref(p))?;
                has_media = true;
                out.push(object(vec![("type", JsonValue::Str("video".into()))]));
            }
            "input_audio" | "audio" | "audio_url" => {
                take(MediaKind::Audio, audio_ref(p))?;
                has_media = true;
                out.push(object(vec![("type", JsonValue::Str("audio".into()))]));
            }
            "file" => {
                // parts with file_data were turned into text before (`documents.rs`)
                return Err(NEEDS_FILE_DATA.into())
            }
            other => return Err(format!("unknown content part type '{other}'")),
        }
    }
    Ok(if has_media || keep_list {
        JsonValue::Array(out)
    } else {
        JsonValue::Str(text)
    })
}

pub(in crate::server) const NEEDS_FILE_DATA: &str =
    "a file content part needs file_data (a base64 data: URL of a PDF or a text file); uploaded files (file_id) are not supported";

/// The conversation's last user message: what it holds is new, the rest is repeated with every turn.
pub(in crate::server) fn last_user(messages: &[JsonValue]) -> Option<usize> {
    messages.iter().rposition(|m| m.get("role").and_then(JsonValue::as_str) == Some("user"))
}

/// Why a model takes no images and videos, and why it takes no audio (`None`: it takes them).
pub struct Untaken {
    pub visual: Option<String>,
    pub audio: Option<String>,
}

/// The request with a note for the model in place of every image, video and clip it does not take, and
/// what the client is told; `None` when there is none. A chat may change its model and keep its media,
/// so only one in the last user message refuses the request.
// TODO(rusty-bends-overhaul): a part the model does not take is refused in the last user message and
// replaced by text everywhere else, so none reaches the template.
pub fn without_untaken(body: &JsonValue, untaken: &Untaken) -> Result<Option<(JsonValue, Vec<String>)>, String> {
    let why = |p: &JsonValue| {
        let kind = media_kind(p)?;
        let why = if kind == MediaKind::Audio { &untaken.audio } else { &untaken.visual };
        why.as_ref().map(|w| (kind, w))
    };
    let parts = |m: &JsonValue| m.get("content").and_then(JsonValue::as_array).is_some_and(|ps| ps.iter().any(|p| why(p).is_some()));
    let Some(list) = body.get("messages").and_then(JsonValue::as_array).filter(|l| l.iter().any(parts)) else {
        return Ok(None);
    };
    let last = last_user(list);
    let mut told = Vec::new();
    let mut place = [0usize; 3];
    let mut body = body.clone();
    let JsonValue::Object(fields) = &mut body else { return Ok(None) };
    let Some((_, JsonValue::Array(list))) = fields.iter_mut().find(|(k, _)| k == "messages") else { return Ok(None) };
    for (i, m) in list.iter_mut().enumerate() {
        let JsonValue::Object(m) = m else { continue };
        let Some((_, JsonValue::Array(parts))) = m.iter_mut().find(|(k, _)| k == "content") else { continue };
        for p in parts {
            let Some((kind, why)) = why(p) else { continue };
            if last.is_none_or(|l| l == i) {
                return Err(why.clone());
            }
            place[kind as usize] += 1;
            let left = LeftOut::not_taken(kind, place[kind as usize], why);
            told.push(left.reason);
            *p = object(vec![("type", JsonValue::Str("text".into())), ("text", JsonValue::Str(left.note))]);
        }
    }
    Ok(Some((body, told)))
}

pub(super) fn media_kind(p: &JsonValue) -> Option<MediaKind> {
    match p.get("type").and_then(JsonValue::as_str)? {
        "image_url" | "image" | "input_image" => Some(MediaKind::Image),
        "input_video" | "video" | "video_url" => Some(MediaKind::Video),
        "input_audio" | "audio" | "audio_url" => Some(MediaKind::Audio),
        _ => None,
    }
}

/// Whether a content part is an image, a video or an audio clip.
pub fn is_media_part(p: &JsonValue) -> bool {
    media_kind(p).is_some()
}

/// One tool call of an assistant message, its `arguments` as an object (clients send JSON text).
pub(in crate::server) fn convert_tool_call(call: &JsonValue) -> Result<JsonValue, String> {
    let mut c = call.clone();
    let nested = c.get("function").is_some_and(|f| f.as_object().is_some());
    let func = if nested {
        c.get("function").unwrap()
    } else {
        &c
    };
    if func.get("name").and_then(JsonValue::as_str).is_none() {
        return Err("a tool call needs function.name".into());
    }
    if let Some(JsonValue::Str(text)) = func.get("arguments") {
        let parsed = if text.is_empty() {
            JsonValue::Object(Vec::new())
        } else {
            match parse_json(text) {
                Ok(v @ JsonValue::Object(_)) => v,
                Ok(_) => return Err("tool call arguments must be a JSON object".into()),
                Err(_) => {
                    let head: String = text.chars().take(200).collect();
                    return Err(format!("tool call arguments are not valid JSON: {head}"));
                }
            }
        };
        if nested {
            if let JsonValue::Object(entries) = &mut c {
                if let Some((_, f)) = entries.iter_mut().find(|(k, _)| k == "function") {
                    set(f, "arguments", parsed);
                }
            }
        } else {
            set(&mut c, "arguments", parsed);
        }
    }
    Ok(c)
}

/// The request's messages as the template gets them, and their images and videos in order.
/// `keep_lists`: text-only content parts stay a list (a template that renders each part as a
/// block of its own), else they are joined into one string.
pub(super) fn convert_messages(
    msgs: &JsonValue,
    keep_lists: bool,
) -> Result<(Vec<JsonValue>, Vec<MediaPart>), String> {
    let Some(list) = msgs.as_array() else {
        return Err("'messages' must be an array".into());
    };
    if list.is_empty() {
        return Err("'messages' must not be empty".into());
    }
    let mut out = Vec::with_capacity(list.len());
    let mut media = Vec::new();
    let last = last_user(list);
    for (i, m) in list.iter().enumerate() {
        // without a user message every part counts as new
        let current = last.is_none_or(|last| i == last);
        let Some(entries) = m.as_object() else {
            return Err("each message must be an object".into());
        };
        if m.get("role").and_then(JsonValue::as_str).is_none() {
            return Err("each message needs a string 'role'".into());
        }
        let mut t: Vec<(String, JsonValue)> = Vec::with_capacity(entries.len());
        for (k, v) in entries {
            let v = match (k.as_str(), v) {
                ("role", JsonValue::Str(r)) if r == "developer" => JsonValue::Str("system".into()),
                ("content", JsonValue::Str(_) | JsonValue::Null) => v.clone(),
                ("content", JsonValue::Array(parts)) => {
                    convert_parts(parts, &mut media, current, keep_lists)?
                }
                ("content", _) => {
                    return Err(
                        "message content must be a string, an array of parts, or null".into(),
                    )
                }
                ("tool_calls", JsonValue::Null) => continue,
                ("tool_calls", JsonValue::Array(calls)) => JsonValue::Array(
                    calls
                        .iter()
                        .map(convert_tool_call)
                        .collect::<Result<_, _>>()?,
                ),
                ("tool_calls", _) => return Err("tool_calls must be an array".into()),
                _ => v.clone(),
            };
            t.push((k.clone(), v));
        }
        out.push(JsonValue::Object(t));
    }
    Ok((out, media))
}

