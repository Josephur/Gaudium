//! Number ranges.

/// The value of a schema's keyword, as far as a number range is concerned.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Value {
    kind: u64,
    at: u64,
}

impl Value {
    pub const ABSENT: Self = Self { kind: 0, at: 0 };
    /// Neither a number nor a bool.
    pub const OTHER: Self = Self { kind: 5, at: 0 };

    pub fn int(v: i64) -> Self {
        Self { kind: 1, at: v as u64 }
    }

    pub fn float(v: f64) -> Self {
        Self { kind: 2, at: v.to_bits() }
    }

    pub fn bool(v: bool) -> Self {
        Self { kind: 3 + u64::from(v), at: 0 }
    }
}

/// `minimum`, `exclusiveMinimum`, `maximum`, `exclusiveMaximum` and `multipleOf`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Limits {
    pub min: Value,
    pub above: Value,
    pub max: Value,
    pub below: Value,
    pub step: Value,
    pub integer: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Wide {
    low: u64,
    high: u64,
}

impl Wide {
    fn of(v: i128) -> Self {
        Self { low: v as u64, high: ((v as u128) >> 64) as u64 }
    }

    fn value(self) -> i128 {
        (u128::from(self.high) << 64 | u128::from(self.low)) as i128
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawRange {
    min: Wide,
    max: Wide,
    modulus: u64,
    places: u32,
    integer: bool,
}

#[repr(C)]
#[derive(Default)]
struct Ranged {
    code: u8,
    key: u8,
    n: Wide,
    range: RawRange,
}

/// A range: its ends times 10^18, and its step `modulus / 10^places`.
#[derive(Clone, Copy)]
pub struct Range {
    pub min: i128,
    pub max: i128,
    pub modulus: i128,
    pub places: u32,
    pub integer: bool,
}

/// What is wrong with a range. A `u8` is the keyword's place in `Limits`.
pub enum RangeWrong {
    Precision(u8),
    /// The first is `true` without the second.
    Without(u8, u8),
    Empty(u8),
    StepNumber,
    StepPlaces(i128),
    StepModulus(i128),
    StepNone,
}

extern "C" {
    fn gr_grammar_range(limits: &Limits, out: &mut Ranged);
    fn gr_grammar_holds(range: &RawRange, v: &Value) -> bool;
    fn gr_grammar_scaled(v: &Value, out: &mut Wide) -> bool;
    fn gr_grammar_step(v: &Value, digits: &mut Wide, places: &mut u32) -> bool;
}

/// As `Range::new` of `grammar::range`.
pub fn range(limits: &Limits) -> Result<Range, RangeWrong> {
    let mut out = Ranged::default();
    // SAFETY: two valid references, used during the call only.
    unsafe { gr_grammar_range(limits, &mut out) };
    Err(match out.code {
        0 => {
            let r = out.range;
            return Ok(Range { min: r.min.value(), max: r.max.value(), modulus: r.modulus.into(), places: r.places, integer: r.integer });
        }
        1 => RangeWrong::Precision(out.key),
        2 => RangeWrong::Without(out.key, out.key - 1),
        3 => RangeWrong::Empty(out.key),
        4 => RangeWrong::StepNumber,
        5 => RangeWrong::StepPlaces(out.n.value()),
        6 => RangeWrong::StepModulus(out.n.value()),
        _ => RangeWrong::StepNone,
    })
}

/// The number lies in the range and on its step.
pub fn holds(r: &Range, v: Value) -> bool {
    // one that is out of the library's bounds holds nothing
    let modulus = u64::try_from(r.modulus).unwrap_or(u64::MAX);
    let range = RawRange { min: Wide::of(r.min), max: Wide::of(r.max), modulus, places: r.places, integer: r.integer };
    // SAFETY: two valid references, used during the call only.
    unsafe { gr_grammar_holds(&range, &v) }
}

/// A number times 10^18.
pub fn scaled(v: Value) -> Option<i128> {
    let mut out = Wide::default();
    // SAFETY: as above.
    unsafe { gr_grammar_scaled(&v, &mut out) }.then(|| out.value())
}

/// A `multipleOf` as its digits and how many of them are behind the point.
pub fn step_digits(v: Value) -> Option<(i128, u32)> {
    let (mut digits, mut places) = (Wide::default(), 0);
    // SAFETY: as above.
    unsafe { gr_grammar_step(&v, &mut digits, &mut places) }.then(|| (digits.value(), places))
}
