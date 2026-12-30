//! Which models one page of the model list holds.

/// Position `i` lies between the two cursors and inside the list.
#[inline]
pub(crate) fn ml_in_window(i: u64, n: u64, lo: u64, hi: u64) -> bool {
    ((((lo) <= (i))) && (((i) < ((hi).min(n)))))
}

/// Position `i` is close enough to the end the page is read from: within `limit` entries of the
/// start (forward) or of the end (`back`) of the window.
#[inline]
pub(crate) fn ml_in_reach(i: u64, n: u64, lo: u64, hi: u64, limit: u64, back: bool) -> bool {
    match back {
        false => (((i).saturating_sub(lo)) < (limit)),
        true => ((((hi).min(n)).saturating_sub(i)) <= (limit)),
    }
}

/// Whether position `i` of the list is on the page.
#[inline]
pub fn ml_on_page(i: u64, n: u64, lo: u64, hi: u64, limit: u64, back: bool) -> bool {
    ((ml_in_window(i, n, lo, hi)) && (ml_in_reach(i, n, lo, hi, limit, back)))
}

/// Whether the window holds more entries than the page (`has_more`). An empty page never claims
/// more, so a client that pages on from it always stops.
#[inline]
pub fn ml_more(n: u64, lo: u64, hi: u64, limit: u64) -> bool {
    ((((0_u64) < (limit))) && (((limit) < (((hi).min(n)).saturating_sub(lo)))))
}
