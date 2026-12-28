//! Chat templates and the replies of a model.
pub mod jinja;
pub mod outparse;

/// A place in a text.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Span {
    at: usize,
    n: usize,
}

impl Span {
    fn of(self, text: &str) -> &str {
        &text[self.at..][..self.n]
    }
}
