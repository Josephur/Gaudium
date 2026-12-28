//! Trimming the on-disk compiled-recipe cache to a byte budget.
//!
//! An entry is one compiled recipe: `<name>-<hash>.recipe` and its `<name>-<hash>.sha256`
//! sidecar (`<hash>` = the 16 lower-case hex digits `RecipeCache` names files with). They are
//! removed together, sidecar first, so an entry stops being a cache hit the moment its first file
//! goes. Any other file in the directory (FP8 tables, temporary files, files of other programs,
//! links, directories) is never touched and does not count against the budget.
//!
//! Recency: every cache hit sets the sidecar's modification time to now
//! (`RecipeCache::lookup_verified`), so recency does not depend on access times, which a
//! `noatime` or `relatime` mount does not keep. An entry's last use is the later of its two
//! files' modification times.
//!
//! The decisions are the verified core's (`verified/recipe_trim.bend`): what is protected (an
//! entry this process holds, one used within the keep window, one dated ahead of the clock), the
//! eviction order (least recently used first), when the walk removes the next entry (only while
//! the cache is over its budget), what the second look at an entry's files makes of it (gone,
//! kept or removed) and the count of the bytes still held. This file scans, reads
//! times and removes files.
//!
//! Running beside a server on the same directory is safe: a trim that removes an entry a load is
//! reading makes that load a cache miss. The load reads the sidecar, then the recipe, and hashes
//! the bytes it read: a file that is gone fails the read, and a file that was read whole matches
//! its hash (a removed file's bytes stay readable to whoever has it open; nothing truncates them).

use std::path::Path;

use crate::synapse::recipe_cache::{RECIPE_EXT, SHA256_EXT};

mod walk;
#[cfg(test)]
mod tests;

pub use walk::{spawn_server_trim, trim, trim_at, ServerTrim};

/// Default keep window of `--cache-keep-days`, in days.
pub const DEFAULT_KEEP_DAYS: f64 = 1.0;
/// Default period of the server's trim (`--cache-trim-every`), in minutes.
pub const DEFAULT_TRIM_EVERY_MIN: u64 = 60;

/// What a trim aims for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrimOptions {
    /// The budget: bytes of cache entries the directory may hold afterwards.
    pub target_bytes: u64,
    /// Entries used less than this many seconds ago are kept whatever the budget.
    pub keep_secs: u64,
    /// Report what would be removed, remove nothing.
    pub dry_run: bool,
}

impl TrimOptions {
    /// From the command-line units: GiB (decimals allowed) and days (decimals allowed).
    pub fn from_gib_days(max_gib: f64, keep_days: f64, dry_run: bool) -> Result<Self, String> {
        if !max_gib.is_finite() || max_gib < 0.0 {
            return Err(format!(
                "invalid cache budget {max_gib} GiB (a number >= 0)"
            ));
        }
        if !keep_days.is_finite() || keep_days < 0.0 {
            return Err(format!(
                "invalid keep window {keep_days} days (a number >= 0)"
            ));
        }
        Ok(Self {
            target_bytes: (max_gib * (1u64 << 30) as f64) as u64,
            keep_secs: (keep_days * 86_400.0) as u64,
            dry_run,
        })
    }
}

/// What a trim found and did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrimReport {
    pub entries: u64,
    pub bytes_before: u64,
    /// Entries removed (in a dry run: that would be removed).
    pub evicted: u64,
    pub freed_bytes: u64,
    /// Bytes of cache entries left afterwards.
    pub bytes_after: u64,
    /// Entries kept although the cache was over budget when the walk reached them, because this
    /// process holds them or they were used within the keep window.
    pub protected_over_budget: u64,
    /// Entries over budget that another process removed while this trim ran: their bytes are
    /// gone, but not freed by this trim.
    pub gone_meanwhile: u64,
    /// Files and directories that are not cache entries, left alone.
    pub unknown_files: u64,
    pub unknown_bytes: u64,
    /// Removals that failed (the entry stays and its bytes stay counted).
    pub errors: Vec<String>,
    pub dry_run: bool,
}

/// Bytes in the largest binary unit that keeps the number at 1 or more.
pub(super) fn size(b: u64) -> String {
    const UNITS: [(&str, u32); 3] = [("GiB", 30), ("MiB", 20), ("KiB", 10)];
    for (unit, shift) in UNITS {
        if b >= 1u64 << shift {
            return format!("{:.2} {unit}", b as f64 / (1u64 << shift) as f64);
        }
    }
    format!("{b} B")
}

impl TrimReport {
    /// One line for a log or a terminal.
    pub fn summary(&self, dir: &Path, opts: &TrimOptions) -> String {
        let verb = if self.dry_run { "would free" } else { "freed" };
        let mut s = format!(
            "recipe cache {}: {} entries, {}; {verb} {} in {} entries, {} left \
             (budget {}, keep {:.2} days)",
            dir.display(),
            self.entries,
            size(self.bytes_before),
            size(self.freed_bytes),
            self.evicted,
            size(self.bytes_after),
            size(opts.target_bytes),
            opts.keep_secs as f64 / 86_400.0,
        );
        if self.protected_over_budget > 0 {
            s.push_str(&format!(
                "; {} recent or in-use entries kept over budget",
                self.protected_over_budget
            ));
        }
        if self.gone_meanwhile > 0 {
            s.push_str(&format!(
                "; {} entries were removed by someone else meanwhile",
                self.gone_meanwhile
            ));
        }
        if self.unknown_files > 0 {
            s.push_str(&format!(
                "; {} other files ({}) untouched",
                self.unknown_files,
                size(self.unknown_bytes)
            ));
        }
        if !self.errors.is_empty() {
            s.push_str(&format!("; {} removals failed", self.errors.len()));
        }
        s
    }
}

/// Which file of an entry a name is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryFile {
    Recipe,
    Sidecar,
}

/// `<name>-<16 lower-case hex>.recipe` or `.sha256` -> (`<name>-<hex>`, which file). Anything
/// else is not a cache entry.
pub fn parse_entry_file(file_name: &str) -> Option<(&str, EntryFile)> {
    let (stem, kind) = if let Some(s) = file_name.strip_suffix(RECIPE_EXT) {
        (s, EntryFile::Recipe)
    } else if let Some(s) = file_name.strip_suffix(SHA256_EXT) {
        (s, EntryFile::Sidecar)
    } else {
        return None;
    };
    let (name, hash) = stem.rsplit_once('-')?;
    let hex = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
    (!name.is_empty() && hash.len() == 16 && hash.bytes().all(hex)).then_some((stem, kind))
}
