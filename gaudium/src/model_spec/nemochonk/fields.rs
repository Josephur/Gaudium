//! Reads one field of a JSON object, or says what is wrong with it.

use super::SpecError;
use crate::json::JsonValue;
use crate::model_spec::checked_layers;
use std::collections::BTreeSet;

pub(super) fn expect_obj<'a>(v: &'a JsonValue, ctx: &str) -> Result<&'a [(String, JsonValue)], SpecError> {
    v.as_object()
        .ok_or_else(|| SpecError(format!("{ctx}: expected JSON object")))
}

pub(super) fn reject_unknown_keys(
    entries: &[(String, JsonValue)],
    allowed: &[&str],
    ctx: &str,
) -> Result<(), SpecError> {
    let mut seen = BTreeSet::new();
    for (k, _) in entries {
        if !seen.insert(k.as_str()) {
            return Err(SpecError(format!("{ctx}: duplicate key {k:?}")));
        }
        if !allowed.contains(&k.as_str()) {
            return Err(SpecError(format!(
                "{ctx}: unsupported or unknown key {k:?}"
            )));
        }
    }
    Ok(())
}

pub(super) fn req_u64(v: &JsonValue, key: &str, ctx: &str) -> Result<u64, SpecError> {
    let n = v
        .get(key)
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| SpecError(format!("{ctx}: missing or non-u64 key {key:?}")))?;
    Ok(n)
}

pub(super) fn req_pos_u64(v: &JsonValue, key: &str, ctx: &str) -> Result<u64, SpecError> {
    let n = req_u64(v, key, ctx)?;
    if n == 0 {
        return Err(SpecError(format!("{ctx}.{key} must be > 0")));
    }
    Ok(n)
}

/// A count of layers that sizes lists and ends loops: at least one, and within the bound of every model file.
// TODO(rusty-bends-overhaul): the layers of the encoder and of the MTP drafter are counted by this, before
// anything is kept per layer. Those of the trunk are as many as the pattern has symbols.
pub(super) fn req_layers(v: &JsonValue, key: &str, ctx: &str) -> Result<u64, SpecError> {
    Ok(checked_layers(&format!("{ctx}.{key}"), req_pos_u64(v, key, ctx)?)?)
}

pub(super) fn req_f64(v: &JsonValue, key: &str, ctx: &str) -> Result<f64, SpecError> {
    let f = v
        .get(key)
        .and_then(JsonValue::as_f64)
        .ok_or_else(|| SpecError(format!("{ctx}: missing or non-numeric key {key:?}")))?;
    if !f.is_finite() {
        return Err(SpecError(format!("{ctx}.{key} must be finite, got {f}")));
    }
    Ok(f)
}

pub(super) fn req_pos_f64(v: &JsonValue, key: &str, ctx: &str) -> Result<f64, SpecError> {
    let f = req_f64(v, key, ctx)?;
    if f <= 0.0 {
        return Err(SpecError(format!("{ctx}.{key} must be > 0, got {f}")));
    }
    Ok(f)
}

pub(super) fn req_bool(v: &JsonValue, key: &str, ctx: &str) -> Result<bool, SpecError> {
    v.get(key)
        .and_then(JsonValue::as_bool)
        .ok_or_else(|| SpecError(format!("{ctx}: missing or non-boolean key {key:?}")))
}

pub(super) fn req_str<'a>(v: &'a JsonValue, key: &str, ctx: &str) -> Result<&'a str, SpecError> {
    v.get(key)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| SpecError(format!("{ctx}: missing or non-string key {key:?}")))
}

pub(super) fn expect_null_or_absent(v: &JsonValue, key: &str, ctx: &str) -> Result<(), SpecError> {
    match v.get(key) {
        None | Some(JsonValue::Null) => Ok(()),
        Some(other) => Err(SpecError(format!(
            "{ctx}.{key} is not supported (expected null, got {})",
            other.dump()
        ))),
    }
}

pub(super) fn expect_eq_str(v: &JsonValue, key: &str, expected: &str, ctx: &str) -> Result<(), SpecError> {
    let got = req_str(v, key, ctx)?;
    if got != expected {
        return Err(SpecError(format!(
            "{ctx}.{key}: unsupported value {got:?} (expected {expected:?})"
        )));
    }
    Ok(())
}

pub(super) fn expect_eq_bool(v: &JsonValue, key: &str, expected: bool, ctx: &str) -> Result<(), SpecError> {
    let got = req_bool(v, key, ctx)?;
    if got != expected {
        return Err(SpecError(format!(
            "{ctx}.{key}: unsupported value {got} (expected {expected})"
        )));
    }
    Ok(())
}

pub(super) fn expect_eq_u64(v: &JsonValue, key: &str, expected: u64, ctx: &str) -> Result<(), SpecError> {
    let got = req_u64(v, key, ctx)?;
    if got != expected {
        return Err(SpecError(format!(
            "{ctx}.{key}: unsupported value {got} (expected {expected})"
        )));
    }
    Ok(())
}
