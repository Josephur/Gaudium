//! Every offset, length, count, depth and byte budget that the PDF reader takes from a document.
//!
//! PDF reader bounds: every offset, length, count, depth and byte budget the PDF text reader
//! (`src/pdf/`) takes from a document. A PDF arrives in a request, so every number in it is
//! client data.
//!
//! The caller reads the bytes and the PDF syntax (a format defined by an outside
//! specification); every decision about whether a number read from the file may be used to
//! index, slice, allocate or recurse goes through a function here:
//!   - a span of bytes lies inside a buffer (a stream's data from its /Length, the decoded
//!     data of an object stream from its /First);
//!   - an offset points inside a buffer (an xref offset, the startxref position);
//!   - n entries of e bytes fit in the bytes left (xref table subsections, xref stream rows,
//!     the offset pairs of an object stream), compared against a quotient so nothing overflows;
//!   - the byte offset of row k of an xref stream;
//!   - the place of an object inside an object stream (/First plus its offset);
//!   - the field widths of an xref stream (/W);
//!   - the budgets of a document (the room one more decode may use, whether a charge fits, the
//!     spend after a charge, counted or refused, and what a lexer spent since it started): the
//!     bytes its streams decode to (filtered or not), the memory its parsed objects, CMaps and
//!     width tables take, the text it yields, the form XObjects it draws, and the steps of work
//!     the reader takes over its structure (every node, object, read, stage, element, entry and
//!     operator it reaches, each time it reaches it), so that a zip bomb, overlapping objects, a
//!     form drawing itself or structure shared many times over stop at a cap;
//!   - the rows a PNG predictor walks, and whether that work fits the budget;
//!   - depth and count limits (nesting of arrays and dictionaries, chains of references, the
//!     page tree, form XObjects, pages) and the document size limit.
//! The limits themselves (bytes, pages, decompressed bytes, depths) are configuration and Rust
//! constants, pinned by Rust tests.

/// `len` bytes starting at `off` lie inside a buffer of `size` bytes.
#[inline]
pub fn pdf_span_ok(off: u64, len: u64, size: u64) -> bool {
    ((((off) <= (size))) && (((len) <= ((size).saturating_sub(off)))))
}

/// `n` entries of `elem` bytes each fit in `avail` bytes (a zero entry size is refused).
/// Compared against a quotient, so a huge count read from a file cannot overflow.
#[inline]
pub fn pdf_count_fits(n: u64, elem: u64, avail: u64) -> bool {
    ((((elem) > (0_u64))) && (((n) <= ({ let __a = avail; let __b = elem; if __b == 0_u64 { 0_u64 } else { __a / __b } }))))
}

/// Byte offset of row `k` of rows of `w` bytes (callers first check that all rows fit, so this
/// never overflows for a row inside them).
#[inline]
pub fn pdf_row_offset(k: u64, w: u64) -> u64 {
    (k).checked_mul(w).expect("a number past 64 bits")
}

/// An object at offset `off` after the header (`first` bytes) of an object stream whose decoded
/// data is `dlen` bytes long starts inside that data.
#[inline]
pub fn pdf_objstm_ok(first: u64, off: u64, dlen: u64) -> bool {
    ((((first) <= (dlen))) && (((off) < ((dlen).saturating_sub(first)))))
}

/// Where that object starts in the decoded data.
#[inline]
pub fn pdf_objstm_pos(first: u64, off: u64) -> u64 {
    (first).checked_add(off).expect("a number past 64 bits")
}

/// The three field widths of an xref stream (/W) are each at most `max` bytes.
#[inline]
pub fn pdf_widths_ok(a: u64, b: u64, c: u64, max: u64) -> bool {
    ((((((a) <= (max))) && (((b) <= (max))))) && (((c) <= (max))))
}

/// The rows a PNG predictor walks over `len` bytes of data, in rows of a tag byte and `row`
/// bytes (the last row may be short).
#[inline]
pub fn pdf_predict_rows(len: u64, row: u64) -> u64 {
    { let __a = (len).checked_add(row).expect("a number past 64 bits"); let __b = (1_u64).checked_add(row).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// The predictor's work over `len` bytes (its rows times `row` bytes each) fits in `room`.
/// Checked before any work, so the work a stream asks for is tied to the budget, not to the
/// row width it declares.
#[inline]
pub fn pdf_predict_fits(len: u64, row: u64, room: u64) -> bool {
    pdf_count_fits(pdf_predict_rows(len, row), row, room)
}

/// The bytes one more decode may produce when `used` of `max` are spent.
#[inline]
pub fn pdf_budget_room(used: u64, max: u64) -> u64 {
    (max).saturating_sub(used)
}

/// A decode of `n` bytes fits when `used` of `max` are spent.
#[inline]
pub fn pdf_budget_fits(used: u64, n: u64, max: u64) -> bool {
    pdf_span_ok(used, n, max)
}

/// The bytes spent after a decode of `n` bytes.
#[inline]
pub(crate) fn pdf_budget_take(used: u64, n: u64) -> u64 {
    (used).checked_add(n).expect("a number past 64 bits")
}

/// The spend after a charge of `n` that fits (`fits`) or is refused.
#[inline]
pub(crate) fn pdf_budget_settle(fits: bool, used: u64, n: u64) -> u64 {
    match fits {
        true => pdf_budget_take(used, n),
        false => used,
    }
}

/// What a budget has spent after a charge of `n` when `used` of `max` are spent: the charge is
/// counted when it fits, and refused (the spend stays) when it does not. Every budget of a
/// document is charged through this: its decoded bytes, its object memory, its text, its forms
/// and its work (the steps the reader takes over the file's structure).
#[inline]
pub fn pdf_budget_charge(used: u64, n: u64, max: u64) -> u64 {
    pdf_budget_settle(pdf_budget_fits(used, n, max), used, n)
}

/// What a budget has spent between two of its spends, `from` (when a lexer started) and `used`.
#[inline]
pub fn pdf_budget_spent(from: u64, used: u64) -> u64 {
    (used).saturating_sub(from)
}

/// A depth or a count `x` may grow by one more level or entry under the limit `max`
/// (nesting, reference chains, the page tree, form XObjects, pages, an offset into a buffer).
#[inline]
pub fn pdf_below(x: u64, max: u64) -> bool {
    ((x) < (max))
}

/// A size `x` is within the limit `max` (the document's bytes, the heap its read holds).
#[inline]
pub fn pdf_within(x: u64, max: u64) -> bool {
    ((x) <= (max))
}
