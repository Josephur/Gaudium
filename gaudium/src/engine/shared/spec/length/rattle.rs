//! What a load makes of the number of draft tokens a request names, asked of the library in Rattle: the only file that
//! names `gaudium_rattle::safety::draft_tokens`.
use super::{DraftTokens, Refused};
use gaudium_rattle::safety::draft_tokens as rt;

fn wish(of: DraftTokens) -> rt::Wish {
    match of {
        DraftTokens::Auto => rt::Wish::Auto,
        DraftTokens::Off => rt::Wish::Off,
        DraftTokens::Fixed(n) => rt::Wish::Fixed(n),
        DraftTokens::UpTo(n) => rt::Wish::UpTo(n),
    }
}

fn refused(why: rt::Refused) -> Refused {
    match why {
        rt::Refused::NoDrafter => Refused::NoDrafter,
        rt::Refused::OutOfRange => Refused::OutOfRange,
    }
}

pub(super) fn allowed_in_rattle(of: DraftTokens, most: u64) -> Result<(), Refused> {
    rt::check(wish(of), most).map_err(refused)
}

pub(super) fn chosen_in_rattle(of: DraftTokens, loaded: &[u64]) -> Result<Vec<u64>, Refused> {
    rt::widths(wish(of), loaded).map_err(refused)
}

/// The narrowest loaded width that covers the number, and its place among the loaded ones.
#[cfg(test)]
pub(super) fn cover_in_rattle(of: DraftTokens, loaded: &[u64]) -> Option<(usize, u64)> {
    rt::cover(wish(of), loaded)
}

/// The most drafts of a step that may count, and how many of `drafts` do. Asked in tests alone: a decode loop asks
/// Rust for every step, and it holds a card.
#[cfg(test)]
pub(super) fn kept_in_rattle(of: DraftTokens, drafts: usize) -> (usize, usize) {
    let fits = |n: u64| usize::try_from(n).expect("a number of drafts");
    (fits(rt::most(wish(of))), fits(rt::kept(wish(of), drafts as u64)))
}
