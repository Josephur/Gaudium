//! The store of past responses: what is kept, added and dropped.
//!
//! The in-memory store of past responses (`POST /v1/responses` with `store`, read back with
//! `GET /v1/responses/{id}`, chained with `previous_response_id`).
//!
//! The store holds at most `max_n` entries and at most `max_bytes` bytes of them (both set on the
//! command line). The caller keeps the entries oldest first with the size it measured for each; this
//! file holds the account of what the store holds (entries and bytes) and the decision for a new
//! entry: take it now, evict the oldest entry and ask again, or refuse it. What an entry holds, how
//! its size is measured and which entry is the oldest are the caller's; the rules below are what
//! every store keeps: an entry is taken only when it leaves the store within both bounds, an
//! eviction is asked for only while an entry is held, an entry that fits beside what is held is
//! taken without evicting anything, an entry that can never fit is refused without evicting
//! anything, and taking and then removing an entry leaves the account as it was.

/// Entries and bytes the store holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RsAcct {
    RsAcct(u64, u64),
}

/// What becomes of a new entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RsPut {
    RsPutStore,
    RsPutEvict,
    RsPutRefuse,
}

/// The empty store.
#[inline]
pub fn rs_empty() -> RsAcct {
    RsAcct::RsAcct(0_u64, 0_u64)
}

#[inline]
pub fn rs_count(a: RsAcct) -> u64 {
    match a {
        RsAcct::RsAcct(n, b) => n,
    }
}

#[inline]
pub fn rs_bytes(a: RsAcct) -> u64 {
    match a {
        RsAcct::RsAcct(n, b) => b,
    }
}

/// The account once the store took an entry of `size` bytes.
#[inline]
pub fn rs_add(a: RsAcct, size: u64) -> RsAcct {
    match a {
        RsAcct::RsAcct(n, b) => RsAcct::RsAcct((1_u64).checked_add(n).expect("a number past 64 bits"), (b).checked_add(size).expect("a number past 64 bits")),
    }
}

#[inline]
pub fn rs_remove_pick(ok: bool, n: u64, b: u64, size: u64) -> RsAcct {
    match ok {
        true => RsAcct::RsAcct((n).saturating_sub(1_u64), (b).saturating_sub(size)),
        false => RsAcct::RsAcct(n, b),
    }
}

/// The account once an entry of `size` bytes left the store. An entry the account cannot hold (no
/// entry held, or more bytes than held) changes nothing.
#[inline]
pub fn rs_remove(a: RsAcct, size: u64) -> RsAcct {
    match a {
        RsAcct::RsAcct(n, b) => rs_remove_pick(((((0_u64) < (n))) && (((size) <= (b)))), n, b, size),
    }
}

/// Does an entry of `size` bytes fit beside what `a` holds? (The byte check subtracts, so it
/// cannot overflow on a size a client chose.)
#[inline]
pub fn rs_fits(a: RsAcct, max_n: u64, max_bytes: u64, size: u64) -> bool {
    match a {
        RsAcct::RsAcct(n, b) => ((((n) < (max_n))) && (((((b) <= (max_bytes))) && (((size) <= ((max_bytes).saturating_sub(b))))))),
    }
}

#[inline]
pub fn rs_put_pick(possible: bool, fits: bool, any: bool) -> RsPut {
    match possible {
        false => RsPut::RsPutRefuse,
        true => match fits {
        true => RsPut::RsPutStore,
        false => match any {
        true => RsPut::RsPutEvict,
        false => RsPut::RsPutRefuse,
    },
    },
    }
}

/// What becomes of a new entry of `size` bytes in a store holding `a`, with bounds of `max_n`
/// entries and `max_bytes` bytes: an entry that fits is taken; one that could fit an empty store
/// waits for the oldest entry to leave; one that never fits (the store is off, or the entry alone
/// is larger than the byte bound) is refused.
#[inline]
pub fn rs_put(a: RsAcct, max_n: u64, max_bytes: u64, size: u64) -> RsPut {
    rs_put_pick(((((0_u64) < (max_n))) && (((size) <= (max_bytes)))), rs_fits(a, max_n, max_bytes, size), ((0_u64) < (rs_count(a))))
}

#[inline]
pub fn rs_put_stores(p: RsPut) -> bool {
    match p {
        RsPut::RsPutStore => true,
        RsPut::RsPutEvict => false,
        RsPut::RsPutRefuse => false,
    }
}

#[inline]
pub fn rs_put_refuses(p: RsPut) -> bool {
    match p {
        RsPut::RsPutStore => false,
        RsPut::RsPutEvict => false,
        RsPut::RsPutRefuse => true,
    }
}

#[inline]
pub fn rs_put_evicts(p: RsPut) -> bool {
    match p {
        RsPut::RsPutStore => false,
        RsPut::RsPutEvict => true,
        RsPut::RsPutRefuse => false,
    }
}

/// Is a response that has just ended offered to the store? `want`: its request asked for it to be
/// kept (`store`); `deleted`: a `DELETE /v1/responses/{id}` reached it while it was being
/// generated. A response asked not to be kept, or deleted while it ran, is never offered.
#[inline]
pub fn rs_keep(want: bool, deleted: bool) -> bool {
    ((want) && ((!(deleted))))
}

/// The request contexts of the responses being generated are held in an account of their own
/// (`RsAcct`, changed with `rs_add` / `rs_remove`); none of them can be evicted. Is a new one of
/// `size` bytes admitted beside what `a` holds, within `max_bytes`? (The check subtracts, so it
/// cannot overflow on a size a client chose.)
#[inline]
pub fn rs_admit(a: RsAcct, max_bytes: u64, size: u64) -> bool {
    match a {
        RsAcct::RsAcct(n, b) => ((((b) <= (max_bytes))) && (((size) <= ((max_bytes).saturating_sub(b))))),
    }
}
