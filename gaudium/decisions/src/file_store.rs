//! The bytes and ids of the server's file store: quota, uploads, holds and deletes.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsLedger {
    FsLedger(u64, u64, u64),
}

/// One stored file as the ledger sees it: its size, and whether it is still counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsEntry {
    FsEntry(u64, bool),
}

/// What an upload of `size` bytes comes to: stored under `id` (and the ledger after it), or
/// refused because it is larger than the per-file cap, or than the `free` bytes of the quota.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsUpload {
    FsStored(u64, FsLedger),
    FsTooLarge,
    FsOverQuota(u64),
    FsNoIds,
}

/// An empty store of `quota` bytes whose next id is `next`.
#[inline]
pub fn fs_open(quota: u64, next: u64) -> FsLedger {
    FsLedger::FsLedger(0_u64, quota, next)
}

#[inline]
pub fn fs_used(l: FsLedger) -> u64 {
    match l {
        FsLedger::FsLedger(u, _, _) => u,
    }
}

#[inline]
pub fn fs_free(l: FsLedger) -> u64 {
    match l {
        FsLedger::FsLedger(_, f, _) => f,
    }
}

#[inline]
pub fn fs_next(l: FsLedger) -> u64 {
    match l {
        FsLedger::FsLedger(_, _, n) => n,
    }
}

/// The quota the ledger accounts for: used + free.
#[inline]
pub fn fs_quota(l: FsLedger) -> u64 {
    match l {
        FsLedger::FsLedger(u, f, _) => (u).checked_add(f).expect("a number past 64 bits"),
    }
}

#[inline]
pub fn fs_store_if(u: u64, f: u64, n: u64, size: u64, fits: bool) -> FsUpload {
    match fits {
        true => FsUpload::FsStored(n, FsLedger::FsLedger((u).checked_add(size).expect("a number past 64 bits"), (f).saturating_sub(size), (1_u64).checked_add(n).expect("a number past 64 bits"))),
        false => FsUpload::FsOverQuota(f),
    }
}

#[inline]
pub fn fs_upload_go(u: u64, f: u64, n: u64, size: u64, in_cap: bool) -> FsUpload {
    match in_cap {
        true => fs_store_if(u, f, n, size, ((size) <= (f))),
        false => FsUpload::FsTooLarge,
    }
}

/// An upload of `size` bytes against the per-file cap `cap` and the free bytes.
#[inline]
pub fn fs_upload(l: FsLedger, cap: u64, size: u64) -> FsUpload {
    match l {
        FsLedger::FsLedger(u, f, n) => fs_upload_go(u, f, n, size, ((size) <= (cap))),
    }
}

/// The ledger after an upload decided against `l`: the stored ledger, or `l` itself.
#[inline]
pub fn fs_upload_ledger(l: FsLedger, r: FsUpload) -> FsLedger {
    match r {
        FsUpload::FsStored(_, a) => a,
        FsUpload::FsTooLarge => l,
        FsUpload::FsOverQuota(_) => l,
        FsUpload::FsNoIds => l,
    }
}

/// Whether an upload was stored.
#[inline]
pub fn fs_is_stored(r: FsUpload) -> bool {
    match r {
        FsUpload::FsStored(_, _) => true,
        FsUpload::FsTooLarge => false,
        FsUpload::FsOverQuota(_) => false,
        FsUpload::FsNoIds => false,
    }
}

/// A stored id is at or above the counter `n` it was decided against, and below `m` (the counter of
/// the ledger after it).
#[inline]
pub fn fs_id_fresh(n: u64, r: FsUpload, m: u64) -> bool {
    match r {
        FsUpload::FsStored(id, _) => ((((n) <= (id))) && (((id) < (m)))),
        FsUpload::FsTooLarge => true,
        FsUpload::FsOverQuota(_) => true,
        FsUpload::FsNoIds => true,
    }
}

/// The bytes an upload of `size` bytes takes: its size when stored, none when refused.
#[inline]
pub fn fs_taken(r: FsUpload, size: u64) -> u64 {
    match r {
        FsUpload::FsStored(_, _) => size,
        FsUpload::FsTooLarge => 0_u64,
        FsUpload::FsOverQuota(_) => 0_u64,
        FsUpload::FsNoIds => 0_u64,
    }
}

#[inline]
pub fn fs_refused_rightly(size: u64, cap: u64, room: u64, r: FsUpload) -> bool {
    match r {
        FsUpload::FsStored(_, _) => true,
        FsUpload::FsTooLarge => (!(((size) <= (cap)))),
        FsUpload::FsOverQuota(_) => (!(((size) <= (room)))),
        FsUpload::FsNoIds => true,
    }
}

/// Whether an upload's id decision is true against the counter `n` and the id limit `lim`: a stored
/// id is below the limit, and the ids run out only once the counter has reached it.
#[inline]
pub fn fs_ids_rightly(n: u64, lim: u64, r: FsUpload) -> bool {
    match r {
        FsUpload::FsStored(id, _) => ((id) < (lim)),
        FsUpload::FsTooLarge => true,
        FsUpload::FsOverQuota(_) => true,
        FsUpload::FsNoIds => (!(((n) < (lim)))),
    }
}

/// `u` when `r` stores the upload, `r` itself when it refuses it.
#[inline]
pub fn fs_when_stored(r: FsUpload, u: FsUpload) -> FsUpload {
    match r {
        FsUpload::FsStored(_, _) => u,
        FsUpload::FsTooLarge => FsUpload::FsTooLarge,
        FsUpload::FsOverQuota(x) => FsUpload::FsOverQuota(x),
        FsUpload::FsNoIds => FsUpload::FsNoIds,
    }
}

/// `a` when `r` stores the upload, `l` when it refuses it (whatever the refusal).
#[inline]
pub fn fs_kept_if_refused(r: FsUpload, a: FsLedger, l: FsLedger) -> FsLedger {
    match r {
        FsUpload::FsStored(_, _) => a,
        FsUpload::FsTooLarge => l,
        FsUpload::FsOverQuota(_) => l,
        FsUpload::FsNoIds => l,
    }
}

#[inline]
pub fn fs_release_if(u: u64, f: u64, n: u64, size: u64, counted: bool) -> FsLedger {
    match counted {
        true => FsLedger::FsLedger((u).saturating_sub(size), (f).checked_add(size).expect("a number past 64 bits"), n),
        false => FsLedger::FsLedger(u, f, n),
    }
}

#[inline]
pub fn fs_release(l: FsLedger, size: u64) -> FsLedger {
    match l {
        FsLedger::FsLedger(u, f, n) => fs_release_if(u, f, n, size, ((size) <= (u))),
    }
}

#[inline]
pub fn fs_delete_go(l: FsLedger, size: u64, live: bool) -> FsLedger {
    match live {
        true => fs_release(l, size),
        false => l,
    }
}

/// Deleting a file: a live entry gives its bytes back (when the ledger counts them); an entry
/// already deleted changes nothing.
#[inline]
pub fn fs_delete(l: FsLedger, e: FsEntry) -> FsLedger {
    match e {
        FsEntry::FsEntry(size, live) => fs_delete_go(l, size, live),
    }
}

/// Whether the ledger still counts the entry's bytes (a deleted file is not served).
#[inline]
pub fn fs_live(e: FsEntry) -> bool {
    match e {
        FsEntry::FsEntry(_, l) => l,
    }
}

/// The entry after its delete: no longer counted.
#[inline]
pub fn fs_kill(e: FsEntry) -> FsEntry {
    match e {
        FsEntry::FsEntry(size, _) => FsEntry::FsEntry(size, false),
    }
}

#[inline]
pub fn fs_size(e: FsEntry) -> u64 {
    match e {
        FsEntry::FsEntry(s, _) => s,
    }
}

/// Whether a stored file is shown to a caller: it is live, the caller is its owner (`same_owner`:
/// the caller's key digest is the one that stored it, or neither has a key), and the caller named it
/// (`same_id`; a list names every file).
#[inline]
pub fn fs_visible(e: FsEntry, same_owner: bool, same_id: bool) -> bool {
    ((fs_live(e)) && (((same_owner) && (same_id))))
}

/// Counting a file found on disk at start (`id`, `size` bytes): its bytes are used whether or not
/// they fit a quota lowered since, and the counter moves past its id.
#[inline]
pub fn fs_restore(l: FsLedger, id: u64, size: u64) -> FsLedger {
    match l {
        FsLedger::FsLedger(u, f, n) => FsLedger::FsLedger((u).checked_add(size).expect("a number past 64 bits"), (f).saturating_sub(size), (n).max((1_u64).checked_add(id).expect("a number past 64 bits"))),
    }
}

/// What a start comes to, once the files on disk are counted: the ledger to serve with, or a refusal
/// because the files already hold more than the configured quota.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsStart {
    FsReady(FsLedger),
    FsOverfull,
}

#[inline]
pub fn fs_start_go(u: u64, n: u64, quota: u64, fits: bool) -> FsStart {
    match fits {
        true => FsStart::FsReady(FsLedger::FsLedger(u, (quota).saturating_sub(u), n)),
        false => FsStart::FsOverfull,
    }
}

/// Starting the store against the configured `quota`, from the ledger `l` that counted the files
/// found on disk: ready with every byte the files do not use free, or refused when they use more
/// than the quota (a quota lowered since they were stored).
#[inline]
pub fn fs_start(l: FsLedger, quota: u64) -> FsStart {
    match l {
        FsLedger::FsLedger(u, _, n) => fs_start_go(u, n, quota, ((u) <= (quota))),
    }
}

#[inline]
pub fn fs_is_ready(r: FsStart) -> bool {
    match r {
        FsStart::FsReady(_) => true,
        FsStart::FsOverfull => false,
    }
}

/// The ledger a ready start serves with (an empty ledger for a refused one).
#[inline]
pub fn fs_start_ledger(r: FsStart) -> FsLedger {
    match r {
        FsStart::FsReady(l) => l,
        FsStart::FsOverfull => FsLedger::FsLedger(0_u64, 0_u64, 0_u64),
    }
}

/// A reservation: the ticket (its bytes, live until given back) and the ledger that counts it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsHold {
    FsHeld(FsEntry, FsLedger),
}

#[inline]
pub fn fs_hold_go(u: u64, f: u64, n: u64, g: u64) -> FsHold {
    FsHold::FsHeld(FsEntry::FsEntry(g, true), FsLedger::FsLedger((u).checked_add(g).expect("a number past 64 bits"), (f).saturating_sub(g), n))
}

/// Reserving room for an upload before its bytes are read: `want` bytes (its declared size, or the
/// cap when it has none), at most the per-file cap and the free bytes. The reserved bytes count as
/// used until the ticket is given back (`fs_delete`), once, when the upload is committed or dropped.
#[inline]
pub fn fs_hold(l: FsLedger, cap: u64, want: u64) -> FsHold {
    match l {
        FsLedger::FsLedger(u, f, n) => fs_hold_go(u, f, n, ((want).min(cap)).min(f)),
    }
}

#[inline]
pub fn fs_hold_ticket(h: FsHold) -> FsEntry {
    match h {
        FsHold::FsHeld(t, _) => t,
    }
}

#[inline]
pub fn fs_hold_ledger(h: FsHold) -> FsLedger {
    match h {
        FsHold::FsHeld(_, a) => a,
    }
}

#[inline]
pub fn fs_commit_ids(l: FsLedger, cap: u64, size: u64, ids_left: bool) -> FsUpload {
    match ids_left {
        true => fs_upload(l, cap, size),
        false => FsUpload::FsNoIds,
    }
}

/// An upload that ran past its reservation (`held` bytes): its bytes were not all read.
#[inline]
pub fn fs_commit_past(held: u64, cap: u64, size: u64, in_cap: bool) -> FsUpload {
    match in_cap {
        true => FsUpload::FsOverQuota(held),
        false => FsUpload::FsTooLarge,
    }
}

#[inline]
pub fn fs_commit_go(l: FsLedger, cap: u64, lim: u64, held: u64, size: u64, in_held: bool) -> FsUpload {
    match in_held {
        true => fs_commit_ids(l, cap, size, ((fs_next(l)) < (lim))),
        false => fs_commit_past(held, cap, size, ((size) <= (cap))),
    }
}

/// The decision on a staged upload of `size` bytes whose reservation is the ticket `t`, against the
/// ledger `l` the ticket was already given back to, the per-file cap and the id limit `lim` (no id
/// at or past it is handed out): refused when the upload is larger than its reservation (it was not
/// read in full) or the ids have run out, else as `fs_upload` decides.
#[inline]
pub fn fs_commit(l: FsLedger, cap: u64, lim: u64, t: FsEntry, size: u64) -> FsUpload {
    match t {
        FsEntry::FsEntry(held, _) => fs_commit_go(l, cap, lim, held, size, ((size) <= (held))),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsCount {
    FsCount(u64, u64),
}

/// What taking a slot comes to: the count after it, or a refusal because the store is full (the
/// count `live` and the bound `max` it was decided against).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsTake {
    FsTaken(FsCount),
    FsTooMany(u64, u64),
}

/// An empty count with the bound `max`.
#[inline]
pub fn fs_count_open(max: u64) -> FsCount {
    FsCount::FsCount(0_u64, max)
}

#[inline]
pub fn fs_count_live(c: FsCount) -> u64 {
    match c {
        FsCount::FsCount(n, _) => n,
    }
}

#[inline]
pub fn fs_count_max(c: FsCount) -> u64 {
    match c {
        FsCount::FsCount(_, m) => m,
    }
}

#[inline]
pub fn fs_take_go(n: u64, m: u64, room: bool) -> FsTake {
    match room {
        true => FsTake::FsTaken(FsCount::FsCount((1_u64).checked_add(n).expect("a number past 64 bits"), m)),
        false => FsTake::FsTooMany(n, m),
    }
}

/// Taking a slot for an upload: given while the store holds fewer files than its bound.
#[inline]
pub fn fs_count_take(c: FsCount) -> FsTake {
    match c {
        FsCount::FsCount(n, m) => fs_take_go(n, m, ((n) < (m))),
    }
}

/// The count after a take decided against `c`: the count after it, or `c` itself.
#[inline]
pub fn fs_take_count(c: FsCount, t: FsTake) -> FsCount {
    match t {
        FsTake::FsTaken(a) => a,
        FsTake::FsTooMany(_, _) => c,
    }
}

/// Whether a take gave the upload its slot.
#[inline]
pub fn fs_take_ok(t: FsTake) -> bool {
    match t {
        FsTake::FsTaken(_) => true,
        FsTake::FsTooMany(_, _) => false,
    }
}

/// Whether a take kept the count within `m`, the bound it was decided against: a given slot leaves
/// at most `m` files, and the bound unchanged.
#[inline]
pub fn fs_take_within(m: u64, t: FsTake) -> bool {
    match t {
        FsTake::FsTaken(a) => ((((fs_count_live(a)) <= (m))) && (((fs_count_max(a)) == (m)))),
        FsTake::FsTooMany(_, _) => true,
    }
}

/// Whether a take that gave its slot counted it: the count after it is above `n`, the count before.
#[inline]
pub fn fs_take_raises(n: u64, t: FsTake) -> bool {
    match t {
        FsTake::FsTaken(a) => ((n) < (fs_count_live(a))),
        FsTake::FsTooMany(_, _) => true,
    }
}

/// Whether `a`, the count the store keeps after a take decided against `c`, counts a given slot:
/// more files than `c`, at most `c`'s bound, and that bound unchanged.
#[inline]
pub fn fs_take_counted(c: FsCount, t: FsTake, a: FsCount) -> bool {
    match t {
        FsTake::FsTaken(_) => ((((fs_count_live(c)) < (fs_count_live(a)))) && (((((fs_count_live(a)) <= (fs_count_max(c)))) && (((fs_count_max(a)) == (fs_count_max(c))))))),
        FsTake::FsTooMany(_, _) => true,
    }
}

/// `a` when the take gave the slot, `c` when it refused it.
#[inline]
pub fn fs_take_kept(t: FsTake, a: FsCount, c: FsCount) -> FsCount {
    match t {
        FsTake::FsTaken(_) => a,
        FsTake::FsTooMany(_, _) => c,
    }
}

#[inline]
pub fn fs_count_give_go(n: u64, m: u64, held: bool) -> FsCount {
    match held {
        true => FsCount::FsCount((n).saturating_sub(1_u64), m),
        false => FsCount::FsCount(n, m),
    }
}

/// Giving a slot back (`held`: the caller still holds it): one file fewer. A slot already given
/// back (or never taken) changes nothing.
#[inline]
pub fn fs_count_give(c: FsCount, held: bool) -> FsCount {
    match c {
        FsCount::FsCount(n, m) => fs_count_give_go(n, m, held),
    }
}

/// Counting a file found at start: it holds a slot whether or not it fits a bound lowered since.
#[inline]
pub fn fs_count_restore(c: FsCount) -> FsCount {
    match c {
        FsCount::FsCount(n, m) => FsCount::FsCount((1_u64).checked_add(n).expect("a number past 64 bits"), m),
    }
}

/// Whether the store starts with the files it counted: no more than its bound.
#[inline]
pub fn fs_count_fits(c: FsCount) -> bool {
    match c {
        FsCount::FsCount(n, m) => ((n) <= (m)),
    }
}
