//! The sampler fields of a request, for every route and model: read and held to their ranges once, before
//! the request takes a lane or wakes an engine. (Penalties and `logit_bias`: `penalty_fields`.)
//!
//! Only a number no engine can sample with is refused. Whatever else is no setting counts as left out:
//! `null`, a value of another type, a negative or broken `top_k` or `seed` (clients send -1 for "none").
use super::SamplerDefaults;
use crate::json::JsonValue;

#[derive(Debug, PartialEq)]
pub(super) struct Sampling {
    pub temperature: f32,
    pub top_k: u64,
    pub top_p: f32,
    pub min_p: f32,
    /// `None`: a random one.
    pub seed: Option<u64>,
}

/// Whether scores can be divided by `t`, or it is 0, which is greedy.
pub(super) fn temperature_taken(t: f64) -> bool {
    let t = t as f32;
    t == 0.0 || t.is_finite() && t > 0.0 && t.recip().is_finite()
}

/// The fields of the request `val`; `own` are the model's where it names none.
// TODO(rusty-bends-overhaul): every value returned is finite and inside its range, so no draw of an
// engine refuses it.
pub(super) fn parse(val: &JsonValue, own: &SamplerDefaults) -> Result<Sampling, String> {
    let number = |key: &str, range: &str, taken: fn(f64) -> bool| match val.get(key).and_then(JsonValue::as_f64) {
        Some(x) if !x.is_finite() || !taken(x) => Err(format!("'{key}' must be {range}, got {x}")),
        x => Ok(x.map(|x| x as f32)),
    };
    let share = |key| number(key, "between 0 and 1", |p| (0.0..=1.0).contains(&(p as f32)));
    let whole = |key| number(key, "a whole number", |_| true).map(|_| val.get(key).and_then(JsonValue::as_u64));
    Ok(Sampling {
        temperature: number("temperature", "0 (greedy) or between 3e-39 and 3.4e38", temperature_taken)?.unwrap_or(own.temperature),
        top_k: whole("top_k")?.unwrap_or(own.top_k),
        top_p: share("top_p")?.unwrap_or(own.top_p),
        min_p: share("min_p")?.unwrap_or(own.min_p),
        seed: whole("seed")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{qwen4::direct::validate_sampler, GenParams};
    use crate::json::parse_json;

    const OWN: SamplerDefaults = SamplerDefaults { temperature: 0.7, top_k: 20, top_p: 0.8, min_p: 0.0 };

    fn of(body: &str) -> Result<Sampling, String> {
        parse(&parse_json(body).unwrap(), &OWN)
    }

    /// How the fields were read before they had ranges.
    fn before(body: &str) -> Sampling {
        let val = parse_json(body).unwrap();
        let float = |key| val.get(key).and_then(JsonValue::as_f64).map(|x| x as f32);
        let whole = |key| val.get(key).and_then(JsonValue::as_u64);
        Sampling {
            temperature: float("temperature").unwrap_or(OWN.temperature),
            top_k: whole("top_k").unwrap_or(OWN.top_k),
            top_p: float("top_p").unwrap_or(OWN.top_p),
            min_p: float("min_p").unwrap_or(0.0),
            seed: whole("seed"),
        }
    }

    /// What clients send and what the engines served stays as it was, to the value.
    #[test]
    fn what_was_served_before_is_read_as_before() {
        for (key, values) in [
            ("temperature", &["0", "0.0", "-0.0", "1", "0.7", "2", "2.0", "5", "1e-7", "1e-38", "1e-60", "1e30", "null", "\"0.7\"", "\"\"", "true"][..]),
            ("top_p", &["0", "1", "1.0", "0.95", "1.00000000001", "null", "\"1\"", "[]"]),
            ("min_p", &["0", "0.0", "0.05", "1", "null", "{}"]),
            ("top_k", &["-1", "0", "1", "40", "40.0", "-1.0", "-2", "1.5", "1000000", "null", "\"5\""]),
            ("seed", &["-1", "0", "7", "7.0", "-7", "0.5", "4294967296", "9223372036854775807", "18446744073709551615", "null", "\"x\""]),
        ] {
            for v in values {
                let body = format!(r#"{{"{key}":{v}}}"#);
                let read = of(&body).unwrap_or_else(|e| panic!("{body}: {e}"));
                assert_eq!(read, before(&body), "{body}");
                // and no engine refuses it
                validate_sampler(&GenParams { temperature: read.temperature, top_p: read.top_p, min_p: read.min_p, ..Default::default() }).unwrap();
            }
        }
        assert_eq!(of("{}"), Ok(Sampling { temperature: 0.7, top_k: 20, top_p: 0.8, min_p: 0.0, seed: None }));
        let all = of(r#"{"temperature":2,"top_k":0,"top_p":1,"min_p":0,"seed":3.0}"#);
        assert_eq!(all, Ok(Sampling { temperature: 2.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: Some(3) }));
        // Non-zero family min_p (e.g. NemoChonk) applies when omitted and is overridden by explicit 0.0 or custom value.
        let nc = SamplerDefaults { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.005 };
        assert_eq!(
            parse(&parse_json("{}").unwrap(), &nc),
            Ok(Sampling { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.005, seed: None })
        );
        assert_eq!(
            parse(&parse_json(r#"{"min_p":0.0,"temperature":0}"#).unwrap(), &nc),
            Ok(Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: None })
        );
        assert_eq!(
            parse(&parse_json(r#"{"min_p":0.05,"top_k":40}"#).unwrap(), &nc),
            Ok(Sampling { temperature: 1.0, top_k: 40, top_p: 1.0, min_p: 0.05, seed: None })
        );
    }

    /// Refused is what the engines' own check refuses, and a number that is none.
    #[test]
    fn a_value_no_engine_samples_with_is_refused_by_the_name_of_its_field() {
        for (key, bad) in [
            ("temperature", &["-1", "-0.1", "1e-40", "1e39"][..]),
            ("top_p", &["1.5", "-0.1"]),
            ("min_p", &["1.01", "-1"]),
        ] {
            for v in bad {
                let body = format!(r#"{{"{key}":{v}}}"#);
                let old = before(&body);
                assert!(validate_sampler(&GenParams { temperature: old.temperature, top_p: old.top_p, min_p: old.min_p, ..Default::default() }).is_err(), "{body}");
                let why = of(&body).unwrap_err();
                assert!(why.starts_with(&format!("'{key}' must be")), "{v}: {why}");
            }
        }
        for key in ["temperature", "top_p", "min_p", "top_k", "seed"] {
            for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut val = parse_json(r#"{"x":0}"#).unwrap();
                let JsonValue::Object(fields) = &mut val else { unreachable!() };
                fields.push((key.into(), JsonValue::Float(x)));
                assert!(parse(&val, &OWN).unwrap_err().starts_with(&format!("'{key}' must be")), "{key} {x}");
            }
        }
    }
}
