//! Mistral Tekken tokenizer (`tekken.json`, version `v15`), as shipped with NemoChonk checkpoints.
//!
//! Layout of `tekken.json`:
//! - `config`: `version` (`"v15"`), `pattern` (letter-case pre-tokenizer with right-aligned
//!   3-digit number grouping and no English contractions), `num_vocab_tokens`,
//!   `default_vocab_size`, `default_num_special_tokens`.
//! - `special_tokens`: IDs `0..default_num_special_tokens` (`<unk>`, `<s>`, `</s>`, `[INST]`,
//!   `[/INST]`, `[AVAILABLE_TOOLS]`, `[/AVAILABLE_TOOLS]`, `[TOOL_RESULTS]`, `[/TOOL_RESULTS]`,
//!   `[TOOL_CALLS]`, `[IMG]`, `<pad>`, `[IMG_BREAK]`, `[IMG_END]`, `[SYSTEM_PROMPT]`,
//!   `[/SYSTEM_PROMPT]`, `[ARGS]`, `[THINK]`, `[/THINK]`, `[MODEL_SETTINGS]`, `[/MODEL_SETTINGS]`,
//!   with any unspecified slots filled as `<SPECIAL_{id}>`).
//! - `vocab`: regular byte-level BPE entries `0..(default_vocab_size - default_num_special_tokens)`,
//!   each carrying `rank` and base64 `token_bytes`. Final token IDs are shifted by
//!   `+default_num_special_tokens`; merges follow the lowest rank of joined bytes (`tiktoken_merge`).
//! - Optional `image` config (`image_patch_size`, `max_image_size`, `spatial_merge_size`) and
//!   `model_settings_builder` (`reasoning_effort` enum + default, `json_schema`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use super::{
    byte_level_tables, AddedToken, Pretok, Tokenizer, TokenizerError, FLAG_ADDED, FLAG_SPECIAL,
};
use crate::base64;
use crate::json::{parse_json, JsonValue};

/// The Tekken tokenizer file name in a model directory.
pub const TEKKEN_FILE: &str = "tekken.json";

/// Exact `config.pattern` of Tekken v15 (letter-case words without contractions, right-aligned
/// 3-digit number grouping, punctuation runs with trailing newlines/slashes, whitespace runs).
pub const TEKKEN_V15_PATTERN: &str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// Image tokenization geometry from `tekken.json`'s `image` object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TekkenImageConfig {
    pub image_patch_size: u32,
    pub max_image_size: u32,
    pub spatial_merge_size: u32,
}

/// Allowed reasoning-effort levels and default from `tekken.json`'s `model_settings_builder`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TekkenEffortConfig {
    pub values: Vec<String>,
    pub default: Option<String>,
    pub accepts_none: bool,
}

/// Lightweight metadata parsed from `tekken.json` without allocating the full BPE table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TekkenMeta {
    pub version: String,
    pub vocab_size: usize,
    pub num_special_tokens: usize,
    pub image: Option<TekkenImageConfig>,
    pub reasoning_effort: Option<TekkenEffortConfig>,
    pub json_schema: bool,
}

impl TekkenMeta {
    /// Reads metadata from a directory's `tekken.json`.
    pub fn from_dir(dir: &Path) -> Result<Self, TokenizerError> {
        Self::from_file(&dir.join(TEKKEN_FILE))
    }

    /// Reads metadata from a `tekken.json` file, skipping the large `vocab` array.
    pub fn from_file(path: &Path) -> Result<Self, TokenizerError> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }

    /// Parses metadata from `tekken.json` text without materializing the `vocab` array.
    pub fn from_json_str(text: &str) -> Result<Self, TokenizerError> {
        let sections = split_top_level_sections(text)?;
        let cfg_raw = sections
            .config
            .ok_or_else(|| TokenizerError::Format("tekken.json: missing 'config'".into()))?;
        let cfg = parse_json(cfg_raw)
            .map_err(|e| TokenizerError::Format(format!("tekken.json config: {e}")))?;
        let parsed = parse_config(&cfg)?;
        let image = match sections.image {
            Some(raw) => parse_image_config(
                &parse_json(raw)
                    .map_err(|e| TokenizerError::Format(format!("tekken.json image: {e}")))?,
            )?,
            None => None,
        };
        let (reasoning_effort, json_schema) = match sections.model_settings_builder {
            Some(raw) => parse_model_settings_builder(
                &parse_json(raw).map_err(|e| {
                    TokenizerError::Format(format!("tekken.json model_settings_builder: {e}"))
                })?,
            )?,
            None => (None, false),
        };
        Ok(Self {
            version: parsed.version,
            vocab_size: parsed.default_vocab_size,
            num_special_tokens: parsed.default_num_special_tokens,
            image,
            reasoning_effort,
            json_schema,
        })
    }
}

struct ParsedConfig {
    version: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

fn parse_config(cfg: &JsonValue) -> Result<ParsedConfig, TokenizerError> {
    let version = cfg
        .get("version")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| TokenizerError::Format("tekken.json: missing config.version".into()))?;
    if version != "v15" {
        return Err(TokenizerError::Format(format!(
            "tekken.json: unsupported version '{version}' (expected 'v15')"
        )));
    }
    let pattern = cfg
        .get("pattern")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| TokenizerError::Format("tekken.json: missing config.pattern".into()))?;
    if pattern != TEKKEN_V15_PATTERN {
        return Err(TokenizerError::Format(
            "tekken.json: unsupported config.pattern (only Tekken v15 pattern is supported)".into(),
        ));
    }
    let default_vocab_size = cfg
        .get("default_vocab_size")
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| {
            TokenizerError::Format("tekken.json: missing config.default_vocab_size".into())
        })? as usize;
    let default_num_special_tokens = cfg
        .get("default_num_special_tokens")
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| {
            TokenizerError::Format("tekken.json: missing config.default_num_special_tokens".into())
        })? as usize;
    if default_vocab_size <= default_num_special_tokens {
        return Err(TokenizerError::Format(format!(
            "tekken.json: default_vocab_size ({default_vocab_size}) must exceed default_num_special_tokens ({default_num_special_tokens})"
        )));
    }
    Ok(ParsedConfig {
        version: version.to_string(),
        default_vocab_size,
        default_num_special_tokens,
    })
}

fn parse_image_config(v: &JsonValue) -> Result<Option<TekkenImageConfig>, TokenizerError> {
    if matches!(v, JsonValue::Null) {
        return Ok(None);
    }
    let u32_req = |k: &str| -> Result<u32, TokenizerError> {
        v.get(k)
            .and_then(JsonValue::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| TokenizerError::Format(format!("tekken.json: invalid image.{k}")))
    };
    let spatial_merge_size = match v.get("spatial_merge_size") {
        None | Some(JsonValue::Null) => 1,
        Some(x) => x
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                TokenizerError::Format("tekken.json: invalid image.spatial_merge_size".into())
            })?,
    };
    Ok(Some(TekkenImageConfig {
        image_patch_size: u32_req("image_patch_size")?,
        max_image_size: u32_req("max_image_size")?,
        spatial_merge_size,
    }))
}

fn parse_model_settings_builder(
    v: &JsonValue,
) -> Result<(Option<TekkenEffortConfig>, bool), TokenizerError> {
    if matches!(v, JsonValue::Null) {
        return Ok((None, false));
    }
    let effort = match v.get("reasoning_effort") {
        None | Some(JsonValue::Null) => None,
        Some(obj) => {
            let values_arr = obj
                .get("values")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| {
                    TokenizerError::Format(
                        "tekken.json: model_settings_builder.reasoning_effort.values missing"
                            .into(),
                    )
                })?;
            let mut values = Vec::with_capacity(values_arr.len());
            for item in values_arr {
                let s = item.as_str().ok_or_else(|| {
                    TokenizerError::Format(
                        "tekken.json: reasoning_effort.values must be strings".into(),
                    )
                })?;
                values.push(s.to_string());
            }
            let accepts_none = obj
                .get("accepts_none")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            let default = match obj.get("default") {
                None | Some(JsonValue::Null) => None,
                Some(JsonValue::Str(s)) => Some(s.clone()),
                Some(_) => {
                    return Err(TokenizerError::Format(
                        "tekken.json: reasoning_effort.default must be a string or null".into(),
                    ))
                }
            };
            Some(TekkenEffortConfig {
                values,
                default,
                accepts_none,
            })
        }
    };
    let json_schema = matches!(v.get("json_schema"), Some(JsonValue::Object(_)));
    Ok((effort, json_schema))
}

pub(super) struct TopLevelSections<'a> {
    pub(super) config: Option<&'a str>,
    pub(super) vocab: Option<&'a str>,
    pub(super) special_tokens: Option<&'a str>,
    pub(super) image: Option<&'a str>,
    pub(super) model_settings_builder: Option<&'a str>,
}

/// Scans top-level fields of a JSON object and slices the raw substring of each known key in one
/// linear pass without building a DOM for the 261k-entry `vocab` array.
#[cfg_attr(feature = "rattle", track_caller)]
fn split_top_level_sections(text: &str) -> Result<TopLevelSections<'_>, TokenizerError> {
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    return gaudium_both::both::run(
        gaudium_both::both::Part::Tokenizer,
        text.len(),
        || rattle::SectionsOut(split_top_level_sections_in_rust(text)),
        || rattle::SectionsOut(rattle::split_sections(text)),
    )
    .0;
    #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
    split_top_level_sections_in_rust(text)
}

pub(super) fn split_top_level_sections_in_rust(text: &str) -> Result<TopLevelSections<'_>, TokenizerError> {
    let b = text.as_bytes();
    let mut i = skip_ws(b, 0);
    if b.get(i) != Some(&b'{') {
        return Err(TokenizerError::Format(
            "tekken.json: expected top-level JSON object".into(),
        ));
    }
    i += 1;
    let mut out = TopLevelSections {
        config: None,
        vocab: None,
        special_tokens: None,
        image: None,
        model_settings_builder: None,
    };
    loop {
        i = skip_ws(b, i);
        match b.get(i) {
            Some(&b'}') => break,
            Some(&b'"') => {}
            _ => {
                return Err(TokenizerError::Format(format!(
                    "tekken.json: expected key at byte {i}"
                )))
            }
        }
        let (key_end, key) = scan_simple_string(text, i)?;
        i = skip_ws(b, key_end);
        if b.get(i) != Some(&b':') {
            return Err(TokenizerError::Format(format!(
                "tekken.json: expected ':' after '{key}' at byte {i}"
            )));
        }
        i = skip_ws(b, i + 1);
        let val_start = i;
        let val_end = skip_json_value(b, i)?;
        let slice = &text[val_start..val_end];
        match key {
            "config" => out.config = Some(slice),
            "vocab" => out.vocab = Some(slice),
            "special_tokens" => out.special_tokens = Some(slice),
            "image" => out.image = Some(slice),
            "model_settings_builder" => out.model_settings_builder = Some(slice),
            _ => {}
        }
        i = skip_ws(b, val_end);
        match b.get(i) {
            Some(&b',') => i += 1,
            Some(&b'}') => break,
            _ => {
                return Err(TokenizerError::Format(format!(
                    "tekken.json: expected ',' or '}}' at byte {i}"
                )))
            }
        }
    }
    Ok(out)
}

#[inline]
fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    i
}

/// Scans a JSON string literal with no escape sequences (used for object keys and base64 payloads
/// after checking for backslashes). Returns `(end_index_after_quote, inner_slice)`.
fn scan_simple_string(text: &str, start: usize) -> Result<(usize, &str), TokenizerError> {
    let b = text.as_bytes();
    if b.get(start) != Some(&b'"') {
        return Err(TokenizerError::Format(format!(
            "tekken.json: expected string at byte {start}"
        )));
    }
    let mut i = start + 1;
    while i < b.len() {
        match b[i] {
            b'"' => return Ok((i + 1, &text[start + 1..i])),
            b'\\' => {
                i += 2;
            }
            _ => i += 1,
        }
    }
    Err(TokenizerError::Format(format!(
        "tekken.json: unterminated string at byte {start}"
    )))
}

/// Skips one complete JSON value starting at `start`, returning the byte index right after it.
fn skip_json_value(b: &[u8], start: usize) -> Result<usize, TokenizerError> {
    let i = skip_ws(b, start);
    let Some(&ch) = b.get(i) else {
        return Err(TokenizerError::Format(format!(
            "tekken.json: unexpected EOF at byte {i}"
        )));
    };
    match ch {
        b'"' => skip_json_string(b, i),
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut k = i;
            while k < b.len() {
                match b[k] {
                    b'"' => k = skip_json_string(b, k)?,
                    b'{' | b'[' => {
                        depth += 1;
                        k += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        k += 1;
                        if depth == 0 {
                            return Ok(k);
                        }
                    }
                    _ => k += 1,
                }
            }
            Err(TokenizerError::Format(format!(
                "tekken.json: unterminated container at byte {i}"
            )))
        }
        _ => {
            let mut k = i;
            while k < b.len()
                && !matches!(b[k], b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r')
            {
                k += 1;
            }
            if k == i {
                return Err(TokenizerError::Format(format!(
                    "tekken.json: invalid token at byte {i}"
                )));
            }
            Ok(k)
        }
    }
}

#[inline]
fn skip_json_string(b: &[u8], start: usize) -> Result<usize, TokenizerError> {
    let mut k = start + 1;
    while k < b.len() {
        match b[k] {
            b'"' => return Ok(k + 1),
            b'\\' => k += 2,
            _ => k += 1,
        }
    }
    Err(TokenizerError::Format(format!(
        "tekken.json: unterminated string at byte {start}"
    )))
}

/// Decodes a JSON-encoded base64 string (unescaping `\/` if present).
#[cfg_attr(feature = "rattle", track_caller)]
#[allow(dead_code)]
fn decode_json_b64(raw_inner: &str) -> Option<Vec<u8>> {
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    return gaudium_both::both::run(
        gaudium_both::both::Part::Tokenizer,
        raw_inner.len(),
        || decode_json_b64_in_rust(raw_inner),
        || gaudium_rattle::tokenizer::tekken::decode_b64(raw_inner),
    );
    #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
    decode_json_b64_in_rust(raw_inner)
}

fn decode_json_b64_in_rust(raw_inner: &str) -> Option<Vec<u8>> {
    if raw_inner.contains('\\') {
        let mut clean = String::with_capacity(raw_inner.len());
        let mut chars = raw_inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next()? {
                    '/' => clean.push('/'),
                    other => clean.push(other),
                }
            } else {
                clean.push(c);
            }
        }
        base64::decode_in_rust(&clean)
    } else {
        base64::decode_in_rust(raw_inner)
    }
}

/// Streams the `vocab` JSON array `[ {"rank": i, "token_bytes": "...", ...}, ... ]` directly into
/// a vector of raw token byte sequences, stopping once `inner_vocab_size` entries are validated.
#[cfg_attr(feature = "rattle", track_caller)]
fn parse_tekken_vocab(
    vocab_slice: &str,
    inner_vocab_size: usize,
) -> Result<Vec<Vec<u8>>, TokenizerError> {
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    return gaudium_both::both::run(
        gaudium_both::both::Part::Tokenizer,
        vocab_slice.len(),
        || rattle::VocabOut(parse_tekken_vocab_in_rust(vocab_slice, inner_vocab_size)),
        || rattle::VocabOut(rattle::parse_vocab(vocab_slice, inner_vocab_size)),
    )
    .0;
    #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
    parse_tekken_vocab_in_rust(vocab_slice, inner_vocab_size)
}

pub(super) fn parse_tekken_vocab_in_rust(
    vocab_slice: &str,
    inner_vocab_size: usize,
) -> Result<Vec<Vec<u8>>, TokenizerError> {
    let b = vocab_slice.as_bytes();
    let mut i = skip_ws(b, 0);
    if b.get(i) != Some(&b'[') {
        return Err(TokenizerError::Format(
            "tekken.json: 'vocab' is not a JSON array".into(),
        ));
    }
    i += 1;
    let mut out = Vec::with_capacity(inner_vocab_size);
    let mut idx = 0usize;
    loop {
        i = skip_ws(b, i);
        if b.get(i) == Some(&b']') {
            break;
        }
        if idx >= inner_vocab_size {
            // Skip remaining entries past `inner_vocab_size`, matching Tekkenizer truncation.
            break;
        }
        if b.get(i) != Some(&b'{') {
            return Err(TokenizerError::Format(format!(
                "tekken.json: vocab[{idx}] is not an object"
            )));
        }
        i += 1;
        let mut rank: Option<usize> = None;
        let mut bytes: Option<Vec<u8>> = None;
        loop {
            i = skip_ws(b, i);
            match b.get(i) {
                Some(&b'}') => {
                    i += 1;
                    break;
                }
                Some(&b'"') => {}
                _ => {
                    return Err(TokenizerError::Format(format!(
                        "tekken.json: vocab[{idx}] expected key at byte {i}"
                    )))
                }
            }
            let (key_end, key) = scan_simple_string(vocab_slice, i)?;
            i = skip_ws(b, key_end);
            if b.get(i) != Some(&b':') {
                return Err(TokenizerError::Format(format!(
                    "tekken.json: vocab[{idx}] expected ':'"
                )));
            }
            i = skip_ws(b, i + 1);
            match key {
                "rank" => {
                    let num_start = i;
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                    let parsed: usize = vocab_slice[num_start..i].parse().map_err(|_| {
                        TokenizerError::Format(format!("tekken.json: vocab[{idx}] invalid rank"))
                    })?;
                    rank = Some(parsed);
                }
                "token_bytes" => {
                    let (end, inner) = scan_simple_string(vocab_slice, i)?;
                    i = end;
                    let dec = decode_json_b64_in_rust(inner).ok_or_else(|| {
                        TokenizerError::Format(format!(
                            "tekken.json: vocab[{idx}] invalid base64 token_bytes"
                        ))
                    })?;
                    bytes = Some(dec);
                }
                _ => {
                    i = skip_json_value(b, i)?;
                }
            }
            i = skip_ws(b, i);
            match b.get(i) {
                Some(&b',') => i += 1,
                Some(&b'}') => {
                    i += 1;
                    break;
                }
                _ => {
                    return Err(TokenizerError::Format(format!(
                        "tekken.json: vocab[{idx}] expected ',' or '}}'"
                    )))
                }
            }
        }
        let r = rank.ok_or_else(|| {
            TokenizerError::Format(format!("tekken.json: vocab[{idx}] missing rank"))
        })?;
        if r != idx {
            return Err(TokenizerError::Format(format!(
                "tekken.json: vocab[{idx}] has rank {r} (expected {idx})"
            )));
        }
        let tok_bytes = bytes.ok_or_else(|| {
            TokenizerError::Format(format!("tekken.json: vocab[{idx}] missing token_bytes"))
        })?;
        if idx < 256 && tok_bytes.as_slice() != [idx as u8] {
            return Err(TokenizerError::Format(format!(
                "tekken.json: vocab[{idx}] must be single byte 0x{idx:02X}"
            )));
        }
        out.push(tok_bytes);
        idx += 1;
        i = skip_ws(b, i);
        match b.get(i) {
            Some(&b',') => i += 1,
            Some(&b']') => break,
            _ => {
                return Err(TokenizerError::Format(format!(
                    "tekken.json: expected ',' or ']' after vocab[{idx}]"
                )))
            }
        }
    }
    if out.len() < inner_vocab_size {
        return Err(TokenizerError::Format(format!(
            "tekken.json: vocab has {} entries, need {inner_vocab_size}",
            out.len()
        )));
    }
    Ok(out)
}

/// Reads `(num_special_tokens, regular_vocab_bytes)` from a model directory's `tekken.json`
/// without constructing the full BPE merge maps (used for deterministic draft-shortlist selection).
pub fn tekken_vocab_bytes(dir: &Path) -> Result<(usize, Vec<Vec<u8>>), TokenizerError> {
    let text = std::fs::read_to_string(dir.join(TEKKEN_FILE))?;
    let sections = split_top_level_sections(&text)?;
    let cfg_raw = sections
        .config
        .ok_or_else(|| TokenizerError::Format("tekken.json: missing 'config'".into()))?;
    let cfg = parse_json(cfg_raw)
        .map_err(|e| TokenizerError::Format(format!("tekken.json config: {e}")))?;
    let parsed = parse_config(&cfg)?;
    let vocab_raw = sections
        .vocab
        .ok_or_else(|| TokenizerError::Format("tekken.json: missing 'vocab'".into()))?;
    let inner_vocab_size = parsed.default_vocab_size - parsed.default_num_special_tokens;
    let regular = parse_tekken_vocab(vocab_raw, inner_vocab_size)?;
    Ok((parsed.default_num_special_tokens, regular))
}

impl Tokenizer {
    /// Loads `tekken.json` from a model directory.
    pub fn from_tekken_dir(dir: &Path) -> Result<Self, TokenizerError> {
        Self::from_tekken_file(&dir.join(TEKKEN_FILE))
    }

    /// Loads a Tekken v15 tokenizer from `path`.
    pub fn from_tekken_file(path: &Path) -> Result<Self, TokenizerError> {
        let text = std::fs::read_to_string(path)?;
        Self::from_tekken_str(&text)
    }

    /// Parses a Tekken v15 `tekken.json` document.
    // TODO(rusty-bends-overhaul): every special token occupies 0..num_special_tokens with unique
    // text, every regular token occupies num_special_tokens..vocab_size with unique bytes and
    // contiguous ranks 0..inner_vocab_size, and byte_id[0..256] maps to num_special_tokens + b.
    pub fn from_tekken_str(text: &str) -> Result<Self, TokenizerError> {
        let sections = split_top_level_sections(text)?;
        let cfg_raw = sections
            .config
            .ok_or_else(|| TokenizerError::Format("tekken.json: missing 'config'".into()))?;
        let cfg = parse_json(cfg_raw)
            .map_err(|e| TokenizerError::Format(format!("tekken.json config: {e}")))?;
        let parsed_cfg = parse_config(&cfg)?;
        let n_special = parsed_cfg.default_num_special_tokens;
        let vocab_size = parsed_cfg.default_vocab_size;
        let inner_vocab_size = vocab_size - n_special;

        // Parse special_tokens (required for v15) and fill remaining slots up to n_special.
        let special_raw = sections.special_tokens.ok_or_else(|| {
            TokenizerError::Format("tekken.json: missing 'special_tokens'".into())
        })?;
        let special_val = parse_json(special_raw)
            .map_err(|e| TokenizerError::Format(format!("tekken.json special_tokens: {e}")))?;
        let special_arr = special_val.as_array().ok_or_else(|| {
            TokenizerError::Format("tekken.json: 'special_tokens' is not an array".into())
        })?;
        if special_arr.len() > n_special {
            return Err(TokenizerError::Format(format!(
                "tekken.json: {} special tokens exceed default_num_special_tokens ({n_special})",
                special_arr.len()
            )));
        }

        let mut specials: Vec<(i32, String)> = Vec::with_capacity(n_special);
        let mut seen_special_names = HashMap::with_capacity(n_special);
        for (idx, item) in special_arr.iter().enumerate() {
            let rank = item
                .get("rank")
                .and_then(JsonValue::as_u64)
                .ok_or_else(|| {
                    TokenizerError::Format(format!("tekken.json: special_tokens[{idx}] missing rank"))
                })? as usize;
            if rank != idx {
                return Err(TokenizerError::Format(format!(
                    "tekken.json: special_tokens[{idx}] has rank {rank} (expected {idx})"
                )));
            }
            let token_str = item
                .get("token_str")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    TokenizerError::Format(format!(
                        "tekken.json: special_tokens[{idx}] missing token_str"
                    ))
                })?
                .to_string();
            if seen_special_names.insert(token_str.clone(), rank).is_some() {
                return Err(TokenizerError::Format(format!(
                    "tekken.json: duplicate special token '{token_str}'"
                )));
            }
            specials.push((rank as i32, token_str));
        }
        for rank in special_arr.len()..n_special {
            let token_str = format!("<SPECIAL_{rank}>");
            if seen_special_names.insert(token_str.clone(), rank).is_some() {
                return Err(TokenizerError::Format(format!(
                    "tekken.json: filler special token '{token_str}' collides with defined token"
                )));
            }
            specials.push((rank as i32, token_str));
        }

        // Parse regular BPE vocabulary entries.
        let vocab_raw = sections
            .vocab
            .ok_or_else(|| TokenizerError::Format("tekken.json: missing 'vocab'".into()))?;
        let base_bytes = parse_tekken_vocab(vocab_raw, inner_vocab_size)?;

        let (b2cp, _) = byte_level_tables();
        let mut byte_char = ['\0'; 256];
        for (slot, &cp) in byte_char.iter_mut().zip(b2cp.iter()) {
            *slot = char::from_u32(cp).unwrap_or('\0');
        }

        let mut vocab = HashMap::with_capacity(vocab_size);
        let mut id_bytes = vec![Vec::new(); vocab_size];
        let mut id_piece = vec![String::new(); vocab_size];
        let mut id_flags = vec![0u8; vocab_size];
        let mut byte_id = [-1i32; 256];
        let mut ranks: HashMap<Vec<u8>, i32> = HashMap::with_capacity(inner_vocab_size);

        // Regular tokens occupy [n_special .. vocab_size]. Storing final IDs (rank + n_special)
        // in `ranks` preserves merge rank ordering identically because n_special is a constant
        // offset across all regular entries.
        for (rank, raw) in base_bytes.into_iter().enumerate() {
            let id = (n_special + rank) as i32;
            let uid = id as usize;
            let piece: String = raw.iter().map(|&b| byte_char[b as usize]).collect();
            if ranks.insert(raw.clone(), id).is_some() {
                return Err(TokenizerError::Format(format!(
                    "tekken.json: duplicate token_bytes at rank {rank}"
                )));
            }
            if raw.len() == 1 {
                byte_id[raw[0] as usize] = id;
            }
            vocab.insert(piece.clone(), id);
            id_piece[uid] = piece;
            id_bytes[uid] = raw;
        }
        if let Some(b) = byte_id.iter().position(|&id| id < 0) {
            return Err(TokenizerError::Format(format!(
                "tekken.json: vocab missing single-byte token for 0x{b:02X}"
            )));
        }

        // Special tokens occupy [0 .. n_special].
        let mut added = Vec::with_capacity(n_special);
        let mut added_first_byte = [false; 256];
        for (id, content) in specials {
            let uid = id as usize;
            id_bytes[uid] = content.as_bytes().to_vec();
            id_piece[uid] = content.clone();
            id_flags[uid] |= FLAG_ADDED | FLAG_SPECIAL;
            vocab.insert(content.clone(), id);
            if let Some(&first) = content.as_bytes().first() {
                added_first_byte[first as usize] = true;
            }
            added.push(AddedToken {
                id,
                content,
                special: true,
            });
        }
        // Longest first so leftmost-longest wins when parse_special=true.
        added.sort_by_key(|a| std::cmp::Reverse(a.content.len()));

        Ok(Self {
            byte_fallback: false,
            cuts: None,
            nfc: false,
            pretok: Pretok::TekkenV15,
            ignore_merges: true,
            byte_char,
            vocab,
            id_bytes,
            id_piece,
            id_flags,
            merges: HashMap::new(),
            byte_id,
            added,
            added_first_byte,
            piece_cache: Mutex::new(HashMap::new()),
            tiktoken: Some(ranks),
            #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
            rattle_merges: std::sync::OnceLock::new(),
            #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
            rattle_ranks: std::sync::OnceLock::new(),
        })
    }

    /// True for a Tekken v15 tokenizer (`tekken.json`).
    pub fn is_tekken(&self) -> bool {
        self.pretok == Pretok::TekkenV15
    }
}

#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
pub(super) mod rattle {
    use gaudium_both::both::SameBits;
    use gaudium_rattle::tokenizer::tekken::{
        format_section_error, format_vocab_error, Span,
    };

    use super::{TokenizerError, TopLevelSections};

    pub(super) struct SectionsOut<'a>(pub(super) Result<TopLevelSections<'a>, TokenizerError>);

    impl SameBits for SectionsOut<'_> {
        fn same_bits(&self, other: &Self) -> bool {
            match (&self.0, &other.0) {
                (Ok(a), Ok(b)) => {
                    a.config == b.config
                        && a.vocab == b.vocab
                        && a.special_tokens == b.special_tokens
                        && a.image == b.image
                        && a.model_settings_builder == b.model_settings_builder
                }
                (Err(a), Err(b)) => a.to_string() == b.to_string(),
                _ => false,
            }
        }
    }

    pub(super) struct VocabOut(pub(super) Result<Vec<Vec<u8>>, TokenizerError>);

    impl SameBits for VocabOut {
        fn same_bits(&self, other: &Self) -> bool {
            match (&self.0, &other.0) {
                (Ok(a), Ok(b)) => a == b,
                (Err(a), Err(b)) => a.to_string() == b.to_string(),
                _ => false,
            }
        }
    }

    pub(in crate::tokenizer) fn split_sections(
        text: &str,
    ) -> Result<TopLevelSections<'_>, TokenizerError> {
        let s = gaudium_rattle::tokenizer::tekken::split_sections(text);
        if s.err_code != 0 {
            return Err(TokenizerError::Format(format_section_error(text, &s)));
        }
        let slice = |sp: Span| -> Option<&str> {
            (sp.present != 0).then(|| &text[sp.start..sp.start + sp.len])
        };
        Ok(TopLevelSections {
            config: slice(s.config),
            vocab: slice(s.vocab),
            special_tokens: slice(s.special_tokens),
            image: slice(s.image),
            model_settings_builder: slice(s.model_settings_builder),
        })
    }

    pub(in crate::tokenizer) fn parse_vocab(
        vocab_slice: &str,
        inner_vocab_size: usize,
    ) -> Result<Vec<Vec<u8>>, TokenizerError> {
        let parsed = gaudium_rattle::tokenizer::tekken::parse_vocab(vocab_slice, inner_vocab_size)
            .map_err(|e| TokenizerError::Format(format_vocab_error(e, inner_vocab_size)))?;
        let mut out = Vec::with_capacity(parsed.entries.len());
        for e in parsed.entries {
            out.push(parsed.arena[e.offset..e.offset + e.len].to_vec());
        }
        Ok(out)
    }
}

#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(not(test), allow(dead_code, unused_imports))]
pub mod tests {
    use super::*;
    use crate::base64::encode as b64;
    use crate::json::quote_json;

    /// Builds a minimal valid Tekken v15 `tekken.json` string with `n_special` special slots
    /// (first entries populated from `specials`, rest auto-filled), the 256 single bytes, and
    /// `merged` multi-byte tokens.
    pub fn synthetic_tekken_json(
        n_special: usize,
        specials: &[(usize, &str, bool)],
        merged: &[&str],
    ) -> String {
        let mut sp_entries = Vec::new();
        let mut sp_map: HashMap<usize, (&str, bool)> = HashMap::new();
        for &(rank, s, ctrl) in specials {
            sp_map.insert(rank, (s, ctrl));
        }
        for r in 0..n_special {
            let (s, ctrl) = sp_map
                .get(&r)
                .copied()
                .unwrap_or(("", true));
            let owned;
            let name = if s.is_empty() {
                owned = format!("<SPECIAL_{r}>");
                owned.as_str()
            } else {
                s
            };
            sp_entries.push(format!(
                "{{\"rank\": {r}, \"token_str\": {}, \"is_control\": {ctrl}}}",
                quote_json(name)
            ));
        }

        let mut vocab_entries = Vec::with_capacity(256 + merged.len());
        for b in 0..=255u8 {
            vocab_entries.push(format!(
                "{{\"rank\": {b}, \"token_bytes\": \"{}\", \"token_str\": null}}",
                b64(&[b])
            ));
        }
        for (i, m) in merged.iter().enumerate() {
            let rank = 256 + i;
            vocab_entries.push(format!(
                "{{\"rank\": {rank}, \"token_bytes\": \"{}\", \"token_str\": {}}}",
                b64(m.as_bytes()),
                quote_json(m)
            ));
        }
        let total = n_special + 256 + merged.len();
        format!(
            r#"{{
  "config": {{
    "pattern": {},
    "num_vocab_tokens": {total},
    "default_vocab_size": {total},
    "default_num_special_tokens": {n_special},
    "version": "v15"
  }},
  "vocab": [{}],
  "special_tokens": [{}],
  "image": {{
    "image_patch_size": 14,
    "max_image_size": 1540,
    "spatial_merge_size": 2
  }},
  "model_settings_builder": {{
    "reasoning_effort": {{
      "type": "enum",
      "accepts_none": true,
      "default": "high",
      "values": ["low", "high", "max"]
    }},
    "json_schema": {{
      "type": "json_schema",
      "accepts_none": false,
      "default": null
    }}
  }}
}}"#,
            quote_json(TEKKEN_V15_PATTERN),
            vocab_entries.join(", "),
            sp_entries.join(", "),
        )
    }

    pub fn synthetic_nemo_specials() -> Vec<(usize, &'static str, bool)> {
        vec![
            (0, "<unk>", true),
            (1, "<s>", true),
            (2, "</s>", true),
            (3, "[INST]", true),
            (4, "[/INST]", true),
            (5, "[AVAILABLE_TOOLS]", true),
            (6, "[/AVAILABLE_TOOLS]", true),
            (7, "[TOOL_RESULTS]", true),
            (8, "[/TOOL_RESULTS]", true),
            (9, "[TOOL_CALLS]", true),
            (10, "[IMG]", true),
            (11, "<pad>", true),
            (12, "[IMG_BREAK]", true),
            (13, "[IMG_END]", true),
            (17, "[SYSTEM_PROMPT]", true),
            (18, "[/SYSTEM_PROMPT]", true),
            (32, "[ARGS]", true),
            (33, "[CALL_ID]", true),
            (34, "[THINK]", false),
            (35, "[/THINK]", false),
            (36, "[MODEL_SETTINGS]", true),
            (37, "[/MODEL_SETTINGS]", true),
        ]
    }

    #[test]
    fn tekken_offset_bpe_right_aligned_digits_and_specials() {
        let json = synthetic_tekken_json(
            40,
            &synthetic_nemo_specials(),
            &["ab", "abc", "12", "23", "123", "234", "345", "456", "'s", "it"],
        );
        let meta = TekkenMeta::from_json_str(&json).unwrap();
        assert_eq!(meta.version, "v15");
        assert_eq!(meta.num_special_tokens, 40);
        assert_eq!(meta.vocab_size, 40 + 256 + 10);
        assert_eq!(
            meta.image,
            Some(TekkenImageConfig {
                image_patch_size: 14,
                max_image_size: 1540,
                spatial_merge_size: 2,
            })
        );
        let eff = meta.reasoning_effort.as_ref().unwrap();
        assert_eq!(eff.values, vec!["low", "high", "max"]);
        assert_eq!(eff.default.as_deref(), Some("high"));
        assert!(meta.json_schema);

        let tok = Tokenizer::from_tekken_str(&json).unwrap();
        assert!(tok.is_tekken());
        assert_eq!(tok.vocab_size(), 40 + 256 + 10);
        assert_eq!(tok.token_id("<s>"), Some(1));
        assert_eq!(tok.token_id("[INST]"), Some(3));
        assert_eq!(tok.token_id("[THINK]"), Some(34));
        assert_eq!(tok.token_id("[MODEL_SETTINGS]"), Some(36));

        // Regular token IDs are shifted by +40.
        let id_abc = 40 + 256 + 1;
        assert_eq!(tok.encode("abc", false), vec![id_abc]);

        // Right-aligned 3-digit grouping:
        // "1234" -> ["1", "234"] (NOT ["123", "4"])!
        let id_1 = 40 + b'1' as i32;
        let id_12 = 40 + 256 + 2;
        let id_123 = 40 + 256 + 4;
        let id_234 = 40 + 256 + 5;
        let id_345 = 40 + 256 + 6;
        let id_456 = 40 + 256 + 7;
        assert_eq!(tok.encode("1234", false), vec![id_1, id_234]);
        // "12345" -> ["12", "345"]
        assert_eq!(tok.encode("12345", false), vec![id_12, id_345]);
        // "123456" -> ["123", "456"]
        assert_eq!(tok.encode("123456", false), vec![id_123, id_456]);

        // No English contraction attachment: "it's" splits "it" and "'s" (NOT one piece "it's",
        // and "'s" splits as punctuation "'" + letter "s" wait: "'s" matches `[^\r\n\p{L}\p{N}]?[\p{Ll}]+`!).
        let id_it = 40 + 256 + 9;
        let id_apos_s = 40 + 256 + 8;
        assert_eq!(tok.encode("it's", false), vec![id_it, id_apos_s]);

        // Special tokens recognized only when parse_special=true.
        assert_eq!(tok.encode("[INST]abc[/INST]", true), vec![3, id_abc, 4]);
        let plain = tok.encode("[INST]", false);
        assert!(!plain.contains(&3));
        assert_eq!(tok.decode(&plain, true), "[INST]");
        assert_eq!(tok.decode(&[1, 3, id_abc, 4, 2], true), "abc");
        assert_eq!(tok.decode(&[1, 3, id_abc, 4, 2], false), "<s>[INST]abc[/INST]</s>");
    }

    #[test]
    fn tekken_rejects_unknown_version_or_pattern() {
        let bad_ver = synthetic_tekken_json(40, &synthetic_nemo_specials(), &[])
            .replace("\"v15\"", "\"v99\"");
        assert!(Tokenizer::from_tekken_str(&bad_ver).is_err());
        assert!(TekkenMeta::from_json_str(&bad_ver).is_err());

        let bad_pat = synthetic_tekken_json(40, &synthetic_nemo_specials(), &[])
            .replace(&quote_json(TEKKEN_V15_PATTERN), "\"\\\\w+\"");
        assert!(Tokenizer::from_tekken_str(&bad_pat).is_err());
    }

    #[test]
    fn differential_tekken_sections_b64_and_vocab() {
        let mut seed = 0x5445_4b4b_454e_0003u64;
        let mut next = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let v = (seed ^ (seed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            v ^ (v >> 31)
        };

        // 500 valid & damaged/truncated JSON section scans
        let keys = ["config", "vocab", "special_tokens", "image", "model_settings_builder", "extra"];
        for round in 0..500usize {
            let mut s = String::from("  { ");
            let fields = next() as usize % 6;
            for f in 0..fields {
                if f > 0 {
                    s.push_str(", ");
                }
                let k = keys[next() as usize % keys.len()];
                s.push('"');
                s.push_str(k);
                s.push_str("\": ");
                match next() % 6 {
                    0 => s.push_str("null"),
                    1 => s.push_str("12345"),
                    2 => s.push_str("\"a\\\"b\\\\c\\/d\u{1F600}\""),
                    3 => s.push_str("[{\"a\": [1, 2, \"x\\\"}\"]}, true]"),
                    4 => s.push_str("{\"nested\": {\"deep\": [\"[}\"]}}"),
                    _ => s.push_str("false"),
                }
            }
            s.push_str(" } ");
            if round % 2 == 1 {
                let mut b = s.into_bytes();
                match next() % 5 {
                    0 => {
                        let cut = next() as usize % b.len().max(1);
                        b.truncate(cut);
                    }
                    1 => {
                        let at = next() as usize % b.len().max(1);
                        b[at] = b"\\\":,{}[]x "[next() as usize % 10];
                    }
                    2 => b.push(b'\\'),
                    3 => b[0] = b'[',
                    _ => {
                        b.insert(0, b' ');
                        b.pop();
                    }
                }
                if let Ok(damaged) = String::from_utf8(b) {
                    let _ = split_top_level_sections(&damaged);
                }
            } else {
                let got = split_top_level_sections(&s);
                assert!(got.is_ok());
            }
        }

        // 400 valid & malformed JSON-escaped base64 strings
        for round in 0..400usize {
            let len = next() as usize % 48;
            let raw_bytes: Vec<u8> = (0..len).map(|_| next() as u8).collect();
            let mut enc = b64(&raw_bytes).replace('/', "\\/");
            if round % 2 == 0 {
                assert_eq!(decode_json_b64(&enc), Some(raw_bytes));
            } else {
                match next() % 6 {
                    0 => enc.push('\\'),
                    1 => enc.push('$'),
                    2 => enc.insert(0, 'A'),
                    3 => enc.push_str("\\\u{00E9}"),
                    4 => enc.push_str("==A"),
                    _ => enc.push_str(" \\n "),
                }
                assert_eq!(decode_json_b64(&enc), decode_json_b64_in_rust(&enc));
            }
        }

        // 200 valid & malformed Tekken vocab JSON arrays
        let mut base_entries = Vec::with_capacity(260);
        for b in 0..=255u8 {
            let enc = b64(&[b]).replace('/', "\\/");
            base_entries.push(format!("{{\"rank\": {b}, \"token_bytes\": \"{enc}\", \"token_str\": null}}"));
        }
        for i in 0..8usize {
            let r = 256 + i;
            let enc = b64(format!("tok_{i}/x").as_bytes()).replace('/', "\\/");
            base_entries.push(format!("{{\"rank\": {r}, \"token_bytes\": \"{enc}\", \"extra\": [1, {{}}]}}"));
        }
        let valid_vocab = format!("[{}]", base_entries.join(","));
        assert!(parse_tekken_vocab(&valid_vocab, 260).is_ok());
        assert!(parse_tekken_vocab(&valid_vocab, 256).is_ok());
        for round in 0..200usize {
            let mut v = if round % 4 == 0 {
                format!("[{}]", base_entries[..256 + (next() as usize % 8)].join(", "))
            } else {
                let mut entries = Vec::new();
                let count = next() as usize % 12;
                for idx in 0..count {
                    let b = (idx as u8).wrapping_add(if round % 5 == 0 { 1 } else { 0 });
                    let enc = if round % 7 == 0 { "bad$b64".to_string() } else { b64(&[b]).replace('/', "\\/") };
                    let r = if round % 6 == 0 { idx + 1 } else { idx };
                    entries.push(format!("{{\"rank\": {r}, \"token_bytes\": \"{enc}\"}}"));
                }
                format!("[{}]", entries.join(","))
            };
            if round % 3 == 0 && !v.is_empty() {
                let cut = next() as usize % v.len();
                if v.is_char_boundary(cut) {
                    v.truncate(cut);
                }
            }
            let target = if round % 4 == 0 { 256 } else { next() as usize % 10 };
            let _ = parse_tekken_vocab(&v, target);
        }
    }
}
