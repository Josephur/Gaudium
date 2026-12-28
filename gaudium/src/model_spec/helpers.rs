//! Shared JSON field readers, layer-count bounds, YaRN scaling parser, and error helpers for
//! `model_spec`.

use crate::json::JsonValue;

use super::types::SpecError;

/// The most layers that a model, a drafter or an encoder may claim. Real ones have fewer than 200, so this is far
/// from any limit of theirs; and what is kept per layer stays at some megabytes when a file claims this many.
pub const MAX_LAYERS: u64 = 1 << 16;

/// `n`, if a file may claim that many layers under `key`. For every count of layers that is read from a file: memory
/// for an absurd one can't be had, and Rust then aborts the process instead of returning an error.
// TODO(rusty-bends-overhaul): no count of layers from a file sizes memory or ends a loop before this accepted it,
// and an accepted one is at most `MAX_LAYERS`.
pub(crate) fn checked_layers(key: &str, n: u64) -> Result<u64, String> {
    if n > MAX_LAYERS {
        return Err(too_many_layers(key, n));
    }
    Ok(n)
}

pub(super) fn too_many_layers(key: &str, n: u64) -> String {
    format!("{key}={n} (at most {MAX_LAYERS} layers)")
}

/// For the test of every reader of a count of layers: `read` gets `config` with other counts in place of `field`
/// (`"name": count`) and returns the count that it took over. The first count is one above the bound and harmless,
/// so a reader without the check fails here and never gets to the counts that would end the process.
#[cfg(test)]
pub(crate) fn assert_layers_bounded(config: &str, field: &str, read: impl Fn(&str) -> Result<u64, String>) {
    assert_eq!(config.matches(field).count(), 1, "{field}");
    let (name, count) = field.rsplit_once(':').unwrap();
    let with = |n: u64| read(&config.replace(field, &format!("{name}:{n}")));
    assert_eq!(read(config), Ok(count.trim().parse().unwrap()), "as it is");
    // (the JSON reader takes a number above `i64::MAX` as that one)
    for n in [MAX_LAYERS + 1, 100_000_000_000_000, i64::MAX as u64, u64::MAX] {
        let e = with(n).expect_err("a count above the bound");
        assert!(e.contains(&format!("={} (at most {MAX_LAYERS} layers)", n.min(i64::MAX as u64))), "{n}: {e}");
    }
    for n in [1, 27, 200, 1_024, MAX_LAYERS] {
        assert_eq!(with(n), Ok(n));
    }
}

pub(super) fn unknown_family(architecture: &str, model_type: &str) -> SpecError {
    SpecError::Unsupported(format!("unrecognized architecture='{architecture}', model_type='{model_type}'"))
}

pub(super) fn yarn_without_factor(key: &str) -> SpecError {
    SpecError::Unsupported(format!("{key}: yarn without a factor of at least 1"))
}

pub(super) fn yarn_without_original(key: &str) -> SpecError {
    SpecError::Unsupported(format!("{key}: yarn without original_max_position_embeddings"))
}

pub(super) fn unknown_rope_type(key: &str, name: &str) -> SpecError {
    SpecError::Unsupported(format!("{key}: rope_type '{name}' (default and yarn positions are supported)"))
}

pub(super) fn u64_field(v: &JsonValue, key: &str) -> u64 {
    v.get(key).and_then(JsonValue::as_u64).unwrap_or(0)
}

pub(super) fn f64_field(v: &JsonValue, key: &str, default: f64) -> f64 {
    v.get(key).and_then(JsonValue::as_f64).unwrap_or(default)
}

pub(super) fn bool_field(v: &JsonValue, key: &str, default: bool) -> bool {
    v.get(key).and_then(JsonValue::as_bool).unwrap_or(default)
}

pub(super) fn i32_field(v: &JsonValue, key: &str) -> i32 {
    v.get(key).and_then(JsonValue::as_i64).map_or(-1, |x| x as i32)
}

pub(super) fn str_field<'a>(v: &'a JsonValue, key: &str) -> &'a str {
    v.get(key).and_then(JsonValue::as_str).unwrap_or("")
}

/// The YaRN settings of a text configuration (`rope_parameters`, in older files `rope_scaling`).
/// A form of scaling this build has no positions for is refused: run without it, the model would
/// answer with the wrong positions.
pub(super) fn own_yarn(tc: &JsonValue, stated_ctx: Option<u64>) -> Result<Option<crate::engine::rope::Yarn>, SpecError> {
    for key in ["rope_parameters", "rope_scaling"] {
        let Some(r) = tc.get(key).filter(|r| r.as_object().is_some()) else { continue };
        let kind = match str_field(r, "rope_type") {
            "" => str_field(r, "type"),
            t => t,
        };
        match kind {
            "" | "default" | "mrope" => {}
            "yarn" => {
                let factor = r
                    .get("factor")
                    .and_then(JsonValue::as_f64)
                    .filter(|f| f.is_finite() && *f >= 1.0)
                    .ok_or_else(|| yarn_without_factor(key))?;
                let original = match u64_field(r, "original_max_position_embeddings") {
                    // the files that name none state the extended context
                    0 => stated_ctx.map(|n| (n as f64 / factor).round() as u64).ok_or_else(|| yarn_without_original(key))?,
                    n => n,
                };
                let mut y = crate::engine::rope::Yarn::new(factor, original);
                y.beta_fast = f64_field(r, "beta_fast", y.beta_fast);
                y.beta_slow = f64_field(r, "beta_slow", y.beta_slow);
                y.magnitude = r.get("attention_factor").and_then(JsonValue::as_f64);
                return Ok(Some(y));
            }
            other => return Err(unknown_rope_type(key, other)),
        }
    }
    Ok(None)
}
