use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::synapse::recipe_cache::{in_use_registry, refresh_recency, RECIPE_EXT, SHA256_EXT};
use crate::verified::{
    rt_after, rt_count_add, rt_entry_bytes, rt_evict_before, rt_gone_after, rt_gone_bytes,
    rt_last_used, rt_may_remove_recipe, rt_off_disk_bytes, rt_on_disk_bytes, rt_protected,
    rt_recheck, rt_recheck_gone, rt_recheck_removes, rt_should_evict,
};

use super::*;

/// Size and modification time (seconds since the epoch) of one file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FileStat {
    pub(super) bytes: u64,
    pub(super) mtime: u64,
}

#[derive(Debug, Clone, Default)]
pub(super) struct Entry {
    pub(super) recipe: Option<FileStat>,
    pub(super) sidecar: Option<FileStat>,
}

impl Entry {
    fn last_used(&self) -> u64 {
        rt_last_used(
            self.recipe.map_or(0, |f| f.mtime),
            self.sidecar.map_or(0, |f| f.mtime),
        )
    }
}

fn secs_since_epoch(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// A regular file's size and time; `None` for anything else (gone, a link, a directory).
fn stat_file(path: &Path) -> Option<FileStat> {
    let m = fs::symlink_metadata(path).ok()?;
    m.file_type().is_file().then(|| FileStat {
        bytes: m.len(),
        mtime: m.modified().map_or(0, secs_since_epoch),
    })
}

pub(super) struct Scan {
    pub(super) entries: BTreeMap<String, Entry>,
    pub(super) unknown_files: u64,
    unknown_bytes: u64,
}

pub(super) fn scan(dir: &Path) -> io::Result<Scan> {
    let mut out = Scan {
        entries: BTreeMap::new(),
        unknown_files: 0,
        unknown_bytes: 0,
    };
    for item in fs::read_dir(dir)? {
        let item = item?;
        let name = item.file_name();
        let parsed = name.to_str().and_then(parse_entry_file);
        let stat = stat_file(&item.path());
        match (parsed, stat) {
            (Some((stem, kind)), Some(st)) => {
                let e = out.entries.entry(stem.to_owned()).or_default();
                match kind {
                    EntryFile::Recipe => e.recipe = Some(st),
                    EntryFile::Sidecar => e.sidecar = Some(st),
                }
            }
            (_, st) => {
                // gone since the listing, a link, a directory, or a name that is not an entry's
                if fs::symlink_metadata(item.path()).is_ok() {
                    out.unknown_files += 1;
                    out.unknown_bytes = rt_count_add(out.unknown_bytes, st.map_or(0, |s| s.bytes))
                        .ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "sizes overflow 64 bits")
                        })?;
                }
            }
        }
    }
    Ok(out)
}

/// What became of one file of an entry.
#[derive(Debug)]
pub(super) enum Removal {
    /// This trim removed it.
    Removed,
    /// It was not there (another process removed it, or the entry never had it).
    Absent,
    /// It is still there.
    Failed(io::Error),
    /// Not tried: the rules keep it.
    Kept,
}

impl Removal {
    pub(super) fn gone(&self) -> bool {
        matches!(self, Removal::Removed | Removal::Absent)
    }
    pub(super) fn removed(&self) -> bool {
        matches!(self, Removal::Removed)
    }
}

/// Removes the file at `path` when it is a regular file (`regular`: as stated just before, under
/// the registry lock). Anything else there (nothing, a link, a directory) is never touched.
pub(super) fn remove_file(path: &Path, regular: bool) -> Removal {
    if !regular {
        return Removal::Absent;
    }
    match fs::remove_file(path) {
        Ok(()) => Removal::Removed,
        Err(e) if e.kind() == io::ErrorKind::NotFound => Removal::Absent,
        Err(e) => Removal::Failed(e),
    }
}

/// Trims `dir` to `opts`, honouring the entries this process holds.
pub fn trim(dir: &Path, opts: &TrimOptions) -> io::Result<TrimReport> {
    trim_at(dir, opts, secs_since_epoch(SystemTime::now()), true)
}

/// [`trim`] at the clock time `now`; `honour_in_use = false` trims as another process would
/// (one that holds none of this process's entries).
pub fn trim_at(
    dir: &Path,
    opts: &TrimOptions,
    now: u64,
    honour_in_use: bool,
) -> io::Result<TrimReport> {
    walk(dir, opts, now, honour_in_use, scan(dir)?)
}

/// The walk of [`trim_at`] over the entries a scan of `dir` found (the files may have changed
/// since: each entry is read again just before it would be removed).
pub(super) fn walk(
    dir: &Path,
    opts: &TrimOptions,
    now: u64,
    honour_in_use: bool,
    scan: Scan,
) -> io::Result<TrimReport> {
    let mut rep = TrimReport {
        entries: scan.entries.len() as u64,
        unknown_files: scan.unknown_files,
        unknown_bytes: scan.unknown_bytes,
        dry_run: opts.dry_run,
        ..TrimReport::default()
    };
    let mut order: Vec<(&String, &Entry, u64)> = scan
        .entries
        .iter()
        .map(|(stem, e)| (stem, e, e.last_used()))
        .collect();
    // least recently used first; the name only makes the order of equal times repeatable
    order.sort_by(|a, b| {
        if rt_evict_before(a.2, b.2) {
            std::cmp::Ordering::Less
        } else if rt_evict_before(b.2, a.2) {
            std::cmp::Ordering::Greater
        } else {
            a.0.cmp(b.0)
        }
    });
    let overflow = || io::Error::new(io::ErrorKind::InvalidData, "cache sizes overflow 64 bits");
    let add = |count: u64, bytes: u64| rt_count_add(count, bytes).ok_or_else(overflow);
    let size = |e: &Entry| {
        rt_entry_bytes(
            e.recipe.map_or(0, |f| f.bytes),
            e.sidecar.map_or(0, |f| f.bytes),
        )
        .ok_or_else(overflow)
    };
    let mut held = 0u64;
    for e in scan.entries.values() {
        held = add(held, size(e)?)?;
    }
    rep.bytes_before = held;

    let registry = in_use_registry();
    for (stem, seen, _) in order {
        if !rt_should_evict(held, opts.target_bytes, false) {
            break; // within budget: nothing after this entry goes either
        }
        let recipe_path = dir.join(format!("{stem}{RECIPE_EXT}"));
        let sidecar_path = dir.join(format!("{stem}{SHA256_EXT}"));
        // Held across the check and the removal, so a load in this process that marks the entry
        // first keeps it, and one that marks it after finds it gone (a miss).
        let held_set = registry.lock().unwrap_or_else(|p| p.into_inner());
        let in_use = honour_in_use && held_set.contains(stem.as_str());
        // the times again: a hit since the scan refreshed the sidecar
        let fresh = Entry {
            recipe: stat_file(&recipe_path),
            sidecar: stat_file(&sidecar_path),
        };
        // bytes of each file as counted at the scan; a file written since counts 0
        let (r_bytes, m_bytes) = (
            seen.recipe.map_or(0, |f| f.bytes),
            seen.sidecar.map_or(0, |f| f.bytes),
        );
        // the times as they are now decide, not the scan's
        let protected = rt_protected(fresh.last_used(), now, opts.keep_secs, in_use);
        let (recipe_on_disk, meta_on_disk) = (fresh.recipe.is_some(), fresh.sidecar.is_some());
        let recheck = rt_recheck(
            held,
            opts.target_bytes,
            recipe_on_disk,
            meta_on_disk,
            protected,
        );
        // the files someone else removed since the scan: not held (a removal counts them through
        // `rt_gone_after`)
        let off_disk = rt_off_disk_bytes(r_bytes, recipe_on_disk, m_bytes, meta_on_disk)
            .ok_or_else(overflow)?;
        if rt_recheck_gone(recheck) {
            // another process removed it since the scan: its bytes are gone, not freed here
            drop(held_set);
            held = rt_after(held, off_disk);
            rep.gone_meanwhile += 1;
            continue;
        }
        if !rt_recheck_removes(recheck) {
            drop(held_set);
            held = rt_after(held, off_disk);
            rep.protected_over_budget += 1;
            continue;
        }
        if opts.dry_run {
            // what the removal would free: the files still on disk, not those already gone
            let on_disk = rt_on_disk_bytes(r_bytes, recipe_on_disk, m_bytes, meta_on_disk)
                .ok_or_else(overflow)?;
            held = rt_after(rt_after(held, off_disk), on_disk);
            rep.evicted += 1;
            rep.freed_bytes = add(rep.freed_bytes, on_disk)?;
            continue;
        }
        // Sidecar first: from here on the entry is not a hit for anyone. The files are the ones
        // on disk now, so a sidecar written since the scan goes too.
        let side = remove_file(&sidecar_path, fresh.sidecar.is_some());
        let recipe = if rt_may_remove_recipe(fresh.sidecar.is_some(), side.gone()) {
            remove_file(&recipe_path, fresh.recipe.is_some())
        } else {
            Removal::Kept
        };
        drop(held_set);
        // gone afterwards: removed now, found gone, or not on disk at the second look (a recipe
        // that was not tried because its sidecar stayed is still gone if someone else removed it)
        let off = rt_gone_bytes(
            r_bytes,
            rt_gone_after(recipe_on_disk, recipe.gone()),
            m_bytes,
            rt_gone_after(meta_on_disk, side.gone()),
        )
        .ok_or_else(overflow)?;
        held = rt_after(held, off);
        let freed = rt_gone_bytes(r_bytes, recipe.removed(), m_bytes, side.removed())
            .ok_or_else(overflow)?;
        rep.freed_bytes = add(rep.freed_bytes, freed)?;
        let mut failed = false;
        for (r, path) in [(&side, &sidecar_path), (&recipe, &recipe_path)] {
            if let Removal::Failed(e) = r {
                rep.errors.push(format!("remove {}: {e}", path.display()));
                failed = true;
            }
        }
        if failed {
            continue;
        }
        if side.removed() || recipe.removed() {
            rep.evicted += 1;
        } else {
            rep.gone_meanwhile += 1;
        }
    }
    rep.bytes_after = held;
    Ok(rep)
}

/// The server's trim settings (`--cache-max-gb` with `--serve`).
#[derive(Debug, Clone, PartialEq)]
pub struct ServerTrim {
    pub dir: PathBuf,
    pub opts: TrimOptions,
    pub every: Duration,
}

/// Trims in a thread of its own: once when `start` fires (or its sender is dropped), then every
/// `every`. Before each trim it refreshes the recency of the entries this process holds, so they
/// still count as recent after a restart. Request handling never waits for it.
pub fn spawn_server_trim(
    cfg: ServerTrim,
    start: std::sync::mpsc::Receiver<()>,
) -> io::Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name("gaudium-cache-trim".into())
        .spawn(move || {
            let _ = start.recv();
            let mut first = true;
            loop {
                if crate::signals::term_requested() {
                    break;
                }
                refresh_recency(&cfg.dir);
                match trim(&cfg.dir, &cfg.opts) {
                    // the first trim always says what it found, later ones only when they act
                    Ok(rep) if first || rep.evicted > 0 || !rep.errors.is_empty() => {
                        eprintln!("[server] {}", rep.summary(&cfg.dir, &cfg.opts))
                    }
                    Ok(_) => {}
                    Err(e) => eprintln!(
                        "[server] recipe cache trim of {} failed: {e}",
                        cfg.dir.display()
                    ),
                }
                first = false;
                // sleep in short steps so a stop request is not held up
                let until = std::time::Instant::now() + cfg.every;
                while std::time::Instant::now() < until {
                    if crate::signals::term_requested() {
                        return;
                    }
                    std::thread::sleep(Duration::from_secs(1).min(cfg.every));
                }
            }
        })
}
