//! Which entries of the recipe cache on disk are removed.
//!
//! Trimming the on-disk compiled-recipe cache.
//!
//! An entry of the cache is one compiled recipe: its `.recipe` file and its `.sha256` sidecar,
//! removed together. The caller scans the directory, measures each entry (bytes on disk, the last
//! time it was used, whether this process holds it) and walks the entries in the order
//! `rt_evict_before` gives, asking `rt_should_evict` for each one and keeping its count of the
//! bytes still held with `rt_after`. Which files form an entry, how a time is read from the
//! filesystem and how a budget is given on the command line are the caller's; the rules below are
//! what every trim keeps: an entry this process holds, or one used within the keep window, is
//! never removed, nothing is removed while the cache is within its target, and the byte count only
//! goes down by what was removed.
//!
//! Times are whole seconds on one clock (the caller's: seconds since the Unix epoch).

/// The last time an entry was used: the later of its two files' times (a missing file counts 0).
#[inline]
pub fn rt_last_used(recipe_time: u64, meta_time: u64) -> u64 {
    (recipe_time).max(meta_time)
}

/// Is an entry last used at `used` kept whatever the budget? When this process holds it, or when
/// it was used less than `keep` seconds before `now`. A time ahead of `now` (another clock, a copied
/// file) counts as just used.
#[inline]
pub fn rt_protected(used: u64, now: u64, keep: u64, in_use: bool) -> bool {
    ((in_use) || ((((now).saturating_sub(used)) < (keep))))
}

/// Does an entry last used at `a_used` leave before one last used at `b_used`? The one used less
/// recently.
#[inline]
pub fn rt_evict_before(a_used: u64, b_used: u64) -> bool {
    ((a_used) < (b_used))
}

/// With `held` bytes of entries still on disk and a target of `target` bytes, is the next entry in
/// eviction order removed? Only when it is not protected and the cache is over the target.
#[inline]
pub fn rt_should_evict(held: u64, target: u64, protected: bool) -> bool {
    (((!(protected))) && (((target) < (held))))
}

/// Bytes of an entry: its recipe file and its sidecar (a missing file counts 0); `None` past 64
/// bits.
#[inline]
pub fn rt_entry_bytes(recipe_bytes: u64, meta_bytes: u64) -> Option<u64> {
    Some((recipe_bytes).checked_add(meta_bytes)?)
}

/// The count of held bytes (or of freed bytes) with one more entry of `bytes` bytes. `None` when
/// the count would not fit 64 bits: the caller then refuses to trim rather than guess.
#[inline]
pub fn rt_count_add(held: u64, bytes: u64) -> Option<u64> {
    Some((held).checked_add(bytes)?)
}

/// Bytes of one file of an entry that is gone from the disk: all of them when it is gone, none when
/// it is still there.
#[inline]
pub fn rt_if_gone(bytes: u64, gone: bool) -> u64 {
    match gone {
        true => bytes,
        false => 0_u64,
    }
}

#[inline]
fn rt_if_gone_or_none(bytes: u64, gone: bool) -> Option<u64> {
    Some(match gone {
        true => bytes,
        false => 0_u64,
    })
}

/// Bytes an entry's removal takes off the count of held bytes: those of each of its files that is
/// gone afterwards (removed now, or already removed by someone else). `None` past 64 bits.
#[inline]
pub fn rt_gone_bytes(recipe_bytes: u64, recipe_gone: bool, meta_bytes: u64, meta_gone: bool) -> Option<u64> {
    Some((rt_if_gone_or_none(recipe_bytes, recipe_gone)?).checked_add(rt_if_gone_or_none(meta_bytes, meta_gone)?)?)
}

/// The sidecar of an entry is removed first. May its recipe file go next? Only when the entry has
/// no sidecar on disk, or the sidecar is gone: a sidecar never stays behind without the check
/// reading it, and a recipe is never left without being an entry anyone can still trim.
#[inline]
pub fn rt_may_remove_recipe(meta_present: bool, meta_gone: bool) -> bool {
    (((!(meta_present))) || (meta_gone))
}

/// Bytes, as counted at the scan, of an entry's files that the second look no longer finds on disk
/// (`recipe_on_disk`, `meta_on_disk`: what that look found). The walk takes them off the count of
/// held bytes when it keeps the entry or finds it gone, and before a dry run's removal; a real
/// removal counts the same files as gone through `rt_gone_after`. `None` past 64 bits.
#[inline]
pub fn rt_off_disk_bytes(recipe_bytes: u64, recipe_on_disk: bool, meta_bytes: u64, meta_on_disk: bool) -> Option<u64> {
    Some(rt_gone_bytes(recipe_bytes, (!(recipe_on_disk)), meta_bytes, (!(meta_on_disk)))?)
}

/// Bytes, as counted at the scan, of an entry's files that the second look still finds on disk:
/// what removing the entry would free (the figure a dry run reports). `None` past 64 bits.
#[inline]
pub fn rt_on_disk_bytes(recipe_bytes: u64, recipe_on_disk: bool, meta_bytes: u64, meta_on_disk: bool) -> Option<u64> {
    Some(rt_gone_bytes(recipe_bytes, recipe_on_disk, meta_bytes, meta_on_disk)?)
}

/// Is one file of an entry gone once the walk has tried to remove the entry? When the second look
/// did not find it on disk (`on_disk` false), whatever the removal did or did not try, or when the
/// removal found it gone (`gone`: removed now, or already gone when it tried).
#[inline]
pub fn rt_gone_after(on_disk: bool, gone: bool) -> bool {
    (((!(on_disk))) || (gone))
}

/// Bytes still held after `bytes` bytes of entries left the disk.
#[inline]
pub fn rt_after(held: u64, bytes: u64) -> u64 {
    (held).saturating_sub(bytes)
}

/// What the walk makes of an entry once it has read the entry's files again, just before it would
/// remove them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtRecheck {
    RtRecheckGone,
    RtRecheckKeep,
    RtRecheckRemove,
}

#[inline]
pub fn rt_recheck_pick(on_disk: bool, evict: bool) -> RtRecheck {
    match on_disk {
        false => RtRecheck::RtRecheckGone,
        true => match evict {
        true => RtRecheck::RtRecheckRemove,
        false => RtRecheck::RtRecheckKeep,
    },
    }
}

/// With `held` bytes still counted and a target of `target` bytes, what becomes of an entry whose
/// recipe file is (`recipe_on_disk`) or is not on disk, and whose sidecar is (`meta_on_disk`) or is
/// not, as the second look found them; `protected` is `rt_protected` of the times that look read.
#[inline]
pub fn rt_recheck(held: u64, target: u64, recipe_on_disk: bool, meta_on_disk: bool, protected: bool) -> RtRecheck {
    rt_recheck_pick(((recipe_on_disk) || (meta_on_disk)), rt_should_evict(held, target, protected))
}

/// Is the entry removed now?
#[inline]
pub fn rt_recheck_removes(c: RtRecheck) -> bool {
    match c {
        RtRecheck::RtRecheckGone => false,
        RtRecheck::RtRecheckKeep => false,
        RtRecheck::RtRecheckRemove => true,
    }
}

/// Is the entry counted as gone from the disk (its bytes off the count, freed by someone else)?
#[inline]
pub fn rt_recheck_gone(c: RtRecheck) -> bool {
    match c {
        RtRecheck::RtRecheckGone => true,
        RtRecheck::RtRecheckKeep => false,
        RtRecheck::RtRecheckRemove => false,
    }
}
