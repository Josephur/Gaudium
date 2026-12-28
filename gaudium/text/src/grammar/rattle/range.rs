//! The ranges that the library in Rattle makes, and the messages for its codes.
use super::*;
use gaudium_rattle::grammar::range::{self as library, Limits, RangeWrong, Value};

fn keyword(v: Option<&JsonValue>) -> Value {
    match v {
        None => Value::ABSENT,
        Some(JsonValue::Int(i)) => Value::int(*i),
        Some(JsonValue::Float(f)) => Value::float(*f),
        Some(JsonValue::Bool(b)) => Value::bool(*b),
        Some(_) => Value::OTHER,
    }
}

pub fn step_digits(value: &JsonValue) -> Option<(i128, u32)> {
    library::step_digits(keyword(Some(value)))
}

pub fn scaled(value: &JsonValue) -> Option<i128> {
    library::scaled(keyword(Some(value)))
}

pub fn new(schema: &JsonValue, integer: bool) -> Result<Range, Refused> {
    let get = |k| keyword(schema.get(k));
    let limits = Limits {
        min: get("minimum"),
        above: get("exclusiveMinimum"),
        max: get("maximum"),
        below: get("exclusiveMaximum"),
        step: get("multipleOf"),
        integer,
    };
    let key = |k: u8| ["minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"][k as usize];
    let step = |why| Err(("multipleOf", why));
    match library::range(&limits) {
        Ok(library::Range { min, max, modulus, places, integer }) => Ok(Range { min, max, integer, modulus, places }),
        Err(RangeWrong::Precision(k)) => Err((key(k), PRECISION.to_string())),
        Err(RangeWrong::Without(k, inclusive)) => Err((key(k), without(key(inclusive)))),
        Err(RangeWrong::Empty(k)) => Err((key(k), NO_VALUE.to_string())),
        Err(RangeWrong::StepNumber) => step(NO_STEP.to_string()),
        Err(RangeWrong::StepPlaces(n)) => step(many_places(n)),
        Err(RangeWrong::StepModulus(n)) => step(large_step(n)),
        Err(RangeWrong::StepNone) => step(NO_MULTIPLE.to_string()),
    }
}

pub fn holds(r: &Range, v: &JsonValue) -> bool {
    let Range { min, max, integer, modulus, places } = *r;
    library::holds(&library::Range { min, max, modulus, places, integer }, keyword(Some(v)))
}
