//! The memory control groups of a process, read from the kernel's files.

use super::Group;

/// Which control group hierarchy holds the memory controller of a process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryHierarchy {
    /// The unified hierarchy (version 2): `memory.max`, `memory.high`, `memory.current`.
    Unified,
    /// A version 1 hierarchy with the memory controller: `memory.limit_in_bytes`,
    /// `memory.usage_in_bytes`, `memory.use_hierarchy`. Also the case on a hybrid host, where
    /// the unified hierarchy exists beside it and controls no memory.
    V1,
}

/// A version 1 limit at or above this is no limit (the kernel shows the largest page count it
/// can hold, in bytes).
const V1_NO_LIMIT: u64 = 1 << 62;

/// The memory control group of a process from its `/proc/<pid>/cgroup` text: the hierarchy
/// that holds the memory controller and the group's path in it. A version 1 line that names
/// `memory` wins (a controller is in one hierarchy only, so on a hybrid host the unified line
/// then controls no memory); else the unified line `0::`. `None`: neither is there.
pub fn memory_group(cgroup: &str) -> Option<(MemoryHierarchy, String)> {
    let line = |l: &str| -> Option<(String, String, String)> {
        let mut it = l.splitn(3, ':');
        Some((
            it.next()?.to_owned(),
            it.next()?.to_owned(),
            it.next()?.trim().to_owned(),
        ))
    };
    let lines: Vec<_> = cgroup.lines().filter_map(line).collect();
    lines
        .iter()
        .find(|(_, ctl, _)| ctl.split(',').any(|c| c == "memory"))
        .map(|(_, _, path)| (MemoryHierarchy::V1, path.clone()))
        .or_else(|| {
            lines
                .iter()
                .find(|(id, ctl, _)| id == "0" && ctl.is_empty())
                .map(|(_, _, path)| (MemoryHierarchy::Unified, path.clone()))
        })
}

/// Where `hierarchy` is mounted, from a `/proc/<pid>/mountinfo` text: `(mount point, the path
/// inside the hierarchy that is mounted there)` of every such mount.
pub fn memory_mounts(mountinfo: &str, hierarchy: MemoryHierarchy) -> Vec<(String, String)> {
    // "36 25 0:31 / /sys/fs/cgroup/memory rw,nosuid - cgroup cgroup rw,memory": the fields
    // before " - " are id, parent, device, root, mount point, options, ...; after it the file
    // system type, the source and the options of the file system itself.
    let unescape = |s: &str| {
        s.replace("\\040", " ")
            .replace("\\011", "\t")
            .replace("\\012", "\n")
            .replace("\\134", "\\")
    };
    mountinfo
        .lines()
        .filter_map(|l| {
            let (left, right) = l.split_once(" - ")?;
            let mut r = right.split_whitespace();
            let (fstype, _source, options) = (r.next()?, r.next()?, r.next().unwrap_or(""));
            let ours = match hierarchy {
                MemoryHierarchy::Unified => fstype == "cgroup2",
                MemoryHierarchy::V1 => {
                    fstype == "cgroup" && options.split(',').any(|o| o == "memory")
                }
            };
            let mut f = left.split_whitespace();
            let (root, point) = (f.nth(3)?, f.next()?);
            ours.then(|| (unescape(point), unescape(root)))
        })
        .collect()
}

/// The directories of the group `path` of `hierarchy` and of every group above it, the
/// process's own first and the top of the mounted hierarchy last, looked up below `root`;
/// and whether that last one is the root group of the hierarchy (a mount can show a part of
/// a hierarchy, and its top is then a group like any other). An error says why they cannot be
/// found (the hierarchy is mounted nowhere this process can read, or the mount does not show
/// the group).
pub fn group_dirs(
    root: &std::path::Path,
    hierarchy: MemoryHierarchy,
    path: &str,
    mountinfo: &str,
) -> Result<(Vec<std::path::PathBuf>, bool), String> {
    use std::path::{Path, PathBuf};
    let below = |abs: &str| root.join(abs.trim_start_matches('/'));
    let group = Path::new(path);
    // the mount that shows the group: the one whose mounted part is the longest prefix of it
    let mut mounts = memory_mounts(mountinfo, hierarchy);
    mounts.sort_by_key(|(_, shown)| std::cmp::Reverse(shown.len()));
    let outside = || {
        format!(
            "the memory control group of this process ({path}) is not inside what its control group mount shows"
        )
    };
    let (top, rel, root_last): (PathBuf, PathBuf, bool) =
        match mounts.iter().find_map(|(point, shown)| {
            let rel = group.strip_prefix(shown).ok()?.to_owned();
            Some((below(point), rel, shown == "/"))
        }) {
            Some(found) => found,
            None if mounts.is_empty() => {
                // no mount table (or none for this hierarchy): the usual places
                let usual = match hierarchy {
                    MemoryHierarchy::Unified => "/sys/fs/cgroup",
                    MemoryHierarchy::V1 => "/sys/fs/cgroup/memory",
                };
                (
                    below(usual),
                    group.strip_prefix("/").unwrap_or(group).to_owned(),
                    true,
                )
            }
            None => return Err(outside()),
        };
    // a group above what the process can see (a path that climbs out of its own view)
    if rel
        .components()
        .any(|c| !matches!(c, std::path::Component::Normal(_)))
    {
        return Err(outside());
    }
    if !top.is_dir() {
        return Err(format!(
            "the control group hierarchy that limits the memory of this process is not mounted where it can be read ({})",
            top.strip_prefix(root).map_or_else(|_| top.display().to_string(), |p| format!("/{}", p.display()))
        ));
    }
    Ok((rel.ancestors().map(|up| top.join(up)).collect(), root_last))
}

/// Reads the groups of a chain of directories ([`group_dirs`]): the groups, and why the
/// limits are not established when one of a memory-controlled group could not be read (the
/// groups that could be read are returned all the same).
///
/// `root_last`: the last directory is the root group of the hierarchy, which has no limit
/// and, in the unified hierarchy, no limit file. Any other group whose limit file is missing
/// has no limit only when its memory is not controlled at that level (a version 2 group lists
/// its controllers); every other missing or unreadable file leaves the limit unknown.
pub fn read_chain(
    hierarchy: MemoryHierarchy,
    dirs: &[std::path::PathBuf],
    root_last: bool,
) -> (Vec<Group>, Option<String>) {
    use std::io::ErrorKind::NotFound;
    let mut groups = Vec::new();
    let mut unread: Option<String> = None;
    let mut note = |why: String| {
        if unread.is_none() {
            unread = Some(why);
        }
    };
    for (i, dir) in dirs.iter().enumerate() {
        let is_root = root_last && i + 1 == dirs.len();
        let place = match i {
            0 => "its own group".to_string(),
            1 => "the group above".to_string(),
            n => format!("{n} groups above"),
        };
        let read = |name: &str| std::fs::read_to_string(dir.join(name));
        let number = |name: &str| read(name).ok().and_then(|t| t.trim().parse::<u64>().ok());
        // the bounds of the group first; what it has in use is read only for a group that has
        // one (its `memory.stat` is the costly file, and most groups of a chain have no bound)
        let (limit, high) = match hierarchy {
            MemoryHierarchy::Unified => {
                // `Some(limit)`: read (`None` inside: "max"); `None`: not established
                let bound = |name: &str| -> Option<Option<u64>> {
                    match read(name) {
                        Ok(t) if t.trim() == "max" => Some(None),
                        Ok(t) => t.trim().parse::<u64>().ok().map(Some),
                        Err(_) => None,
                    }
                };
                let limit = match read("memory.max") {
                    Ok(_) => {
                        let read = bound("memory.max");
                        if read.is_none() {
                            note(format!("memory.max of {place} is not a number"));
                        }
                        read
                    }
                    Err(e) if e.kind() == NotFound && is_root => Some(None),
                    Err(e) if e.kind() == NotFound => match read("cgroup.controllers") {
                        // memory is not controlled at this level: the groups above bound it
                        Ok(c) if !c.split_whitespace().any(|w| w == "memory") => Some(None),
                        Ok(_) => {
                            note(format!("{place} controls memory and has no memory.max"));
                            None
                        }
                        Err(e) => {
                            note(format!("the directory of {place} cannot be read ({e})"));
                            None
                        }
                    },
                    Err(e) => {
                        note(format!("memory.max of {place} cannot be read ({e})"));
                        None
                    }
                };
                // a missing `memory.high` is one that is not set
                (limit.flatten(), bound("memory.high").flatten())
            }
            MemoryHierarchy::V1 => {
                let limit = match read("memory.limit_in_bytes") {
                    Ok(t) => match t.trim().parse::<u64>() {
                        Ok(l) => (l < V1_NO_LIMIT).then_some(l),
                        Err(_) => {
                            note(format!("memory.limit_in_bytes of {place} is not a number"));
                            None
                        }
                    },
                    Err(e) if e.kind() == NotFound && is_root => None,
                    Err(e) => {
                        note(format!(
                            "memory.limit_in_bytes of {place} cannot be read ({e})"
                        ));
                        None
                    }
                };
                (limit, None)
            }
        };
        let bounded = limit.is_some() || high.is_some();
        let in_use = match hierarchy {
            _ if !bounded => None,
            MemoryHierarchy::Unified => {
                let stat = read("memory.stat").unwrap_or_default();
                parse_cgroup("", &read("memory.current").unwrap_or_default(), &stat).1
            }
            MemoryHierarchy::V1 => {
                let stat = read("memory.stat").unwrap_or_default();
                number("memory.usage_in_bytes").map(|used| used.saturating_sub(v1_droppable(&stat)))
            }
        };
        let group = Group {
            limit,
            high,
            in_use,
        };
        // a bound without the bytes in use says nothing about what is left
        if bounded && group.in_use.is_none() {
            note(format!("the memory in use of {place} cannot be read"));
        }
        groups.push(group);
        // Version 1: the group above accounts for this one only when it is hierarchical. A
        // file that cannot be read is taken as hierarchical (every kernel since 5.11 is).
        if hierarchy == MemoryHierarchy::V1 {
            if let Some(above) = dirs.get(i + 1) {
                let flat = std::fs::read_to_string(above.join("memory.use_hierarchy"))
                    .is_ok_and(|t| t.trim() == "0");
                if flat {
                    break;
                }
            }
        }
    }
    (groups, unread)
}

/// File pages of a version 1 group and of the groups below it (`total_...` of its
/// `memory.stat`; a group that is not hierarchical has only its own).
fn v1_droppable(stat: &str) -> u64 {
    let field = |name: &str| -> Option<u64> {
        stat.lines().find_map(|l| {
            let mut it = l.split_whitespace();
            (it.next() == Some(name)).then(|| it.next()?.parse::<u64>().ok())?
        })
    };
    let pages = |kind: &str| {
        field(&format!("total_{kind}"))
            .or_else(|| field(kind))
            .unwrap_or(0)
    };
    pages("inactive_file").saturating_add(pages("active_file"))
}

/// `MemAvailable` of a `/proc/meminfo` text, in bytes.
pub fn parse_meminfo_available(text: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb.saturating_mul(1024))
}

/// `(limit, in use)` of a control group from its `memory.max`, `memory.current` and
/// `memory.stat` texts. File pages count as free: the kernel drops them before it refuses an
/// allocation (a mapped checkpoint is such pages).
pub fn parse_cgroup(max: &str, current: &str, stat: &str) -> (Option<u64>, Option<u64>) {
    let limit = max.trim().parse::<u64>().ok();
    let cur = current.trim().parse::<u64>().ok();
    let field = |name: &str| -> u64 {
        stat.lines()
            .find_map(|l| {
                let mut it = l.split_whitespace();
                (it.next() == Some(name)).then(|| it.next()?.parse::<u64>().ok())?
            })
            .unwrap_or(0)
    };
    let droppable = field("inactive_file").saturating_add(field("active_file"));
    (limit, cur.map(|c| c.saturating_sub(droppable)))
}
