//! String formats and the patterns of their values.

#[repr(C)]
struct Text {
    at: *const u8,
    n: usize,
}

extern "C" {
    fn gr_grammar_format(name: *const u8, n: usize, pattern: &mut Text) -> u8;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Date,
    Time,
    DateTime,
    Uuid,
    Ipv4,
}

/// A `format` that is supported, and the pattern of its values.
pub fn format(name: &str) -> Option<(Format, &'static str)> {
    let mut text = Text { at: std::ptr::null(), n: 0 };
    // SAFETY: the library reads `name` during the call only.
    let kind = match unsafe { gr_grammar_format(name.as_ptr(), name.len(), &mut text) } {
        1 => Format::Date,
        2 => Format::Time,
        3 => Format::DateTime,
        4 => Format::Uuid,
        5 => Format::Ipv4,
        _ => return None,
    };
    // SAFETY: with a kind comes a constant of the library, which is a part of this program.
    let text = unsafe { std::slice::from_raw_parts(text.at, text.n) };
    Some((kind, std::str::from_utf8(text).expect("a pattern is ASCII")))
}
