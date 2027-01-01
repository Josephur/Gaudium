//! What a load makes of the number of draft tokens a request names, as `rt/src/safety/draft_tokens.rt` decides it.

/// A wish, in the order of `DraftTokens`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wish {
    Auto,
    Off,
    Fixed(u32),
    UpTo(u32),
}

impl Wish {
    /// The kind and the number, as the library takes them.
    fn parts(self) -> (u8, u64) {
        match self {
            Self::Auto => (0, 0),
            Self::Off => (1, 0),
            Self::Fixed(n) => (2, n.into()),
            Self::UpTo(n) => (3, n.into()),
        }
    }
}

/// Why a number is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// No drafter is loaded.
    NoDrafter,
    /// It is 0 or more than the drafter's maximum.
    OutOfRange,
}

/// As `draft_tokens.rt` has it.
#[repr(C)]
#[derive(Clone, Copy)]
struct Chosen {
    code: u8,
    at: usize,
    width: u64,
}

extern "C" {
    fn gr_draft_tokens_check(kind: u8, n: u64, most: u64) -> u8;
    fn gr_draft_tokens_choose(kind: u8, n: u64, loaded: *const u64, len: usize, out: *mut bool, room: usize, chosen: *mut Chosen);
    fn gr_draft_tokens_most(kind: u8, n: u64) -> u64;
    fn gr_draft_tokens_kept(kind: u8, n: u64, drafts: u64) -> u64;
}

/// The library's code. 3 (no such kind) never comes for a [`Wish`], and refuses like a number out of range.
fn taken(code: u8) -> Result<(), Refused> {
    match code {
        0 => Ok(()),
        1 => Err(Refused::NoDrafter),
        _ => Err(Refused::OutOfRange),
    }
}

/// Whether a drafter that verifies at most `most` drafts can do it (0: there is no drafter).
#[inline]
pub fn check(wish: Wish, most: u64) -> Result<(), Refused> {
    let (kind, n) = wish.parts();
    // SAFETY: plain numbers; the library never panics.
    taken(unsafe { gr_draft_tokens_check(kind, n, most) })
}

/// The widths of the `loaded` ones that the request's steps may have, in their order.
pub fn widths(wish: Wish, loaded: &[u64]) -> Result<Vec<u64>, Refused> {
    let (kind, n) = wish.parts();
    let mut serves = vec![false; loaded.len()];
    let mut chosen = Chosen { code: u8::MAX, at: 0, width: 0 };
    // SAFETY: the library reads the widths during the call, writes at most as many marks as there are widths, each a
    // `bool`, and all of `chosen`. It keeps nothing and never panics.
    unsafe { gr_draft_tokens_choose(kind, n, loaded.as_ptr(), loaded.len(), serves.as_mut_ptr(), serves.len(), &mut chosen) };
    taken(chosen.code)?;
    Ok(loaded.iter().zip(serves).filter_map(|(&k, serves)| serves.then_some(k)).collect())
}

/// The narrowest loaded width that covers the number a wish names, and its place among them. `None` for `Auto`, `Off`
/// and a number that is refused.
pub fn cover(wish: Wish, loaded: &[u64]) -> Option<(usize, u64)> {
    let (kind, n) = wish.parts();
    let mut chosen = Chosen { code: u8::MAX, at: 0, width: 0 };
    // SAFETY: as in `widths`, with no room for a mark.
    unsafe { gr_draft_tokens_choose(kind, n, loaded.as_ptr(), loaded.len(), [].as_mut_ptr(), 0, &mut chosen) };
    (chosen.code == 0 && kind >= 2).then_some((chosen.at, chosen.width))
}

/// The most drafts of a step that may count.
#[inline]
pub fn most(wish: Wish) -> u64 {
    let (kind, n) = wish.parts();
    // SAFETY: plain numbers; the library never panics.
    unsafe { gr_draft_tokens_most(kind, n) }
}

/// How many of `drafts` drafts at hand count.
#[inline]
pub fn kept(wish: Wish, drafts: u64) -> u64 {
    let (kind, n) = wish.parts();
    // SAFETY: plain numbers; the library never panics.
    unsafe { gr_draft_tokens_kept(kind, n, drafts) }
}
