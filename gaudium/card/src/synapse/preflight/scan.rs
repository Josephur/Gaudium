//! What the preflight reads of the host: the kernel release, the IOMMU domain, the holders of the device, uverbs, the PCS counters and the free blocks of memory.
use super::*;

pub(super) fn read_kernel_release(proc_root: &Path) -> Option<String> {
    if let Ok(s) = fs::read_to_string(proc_root.join("sys/kernel/osrelease")) {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    if let Ok(s) = fs::read_to_string(proc_root.join("version")) {
        // Format: "Linux version 6.8.0-45-generic ..."
        let mut parts = s.split_whitespace();
        if parts.next() == Some("Linux") && parts.next() == Some("version") {
            if let Some(ver) = parts.next() {
                return Some(ver.to_string());
            }
        }
    }
    None
}

/// Parses the leading `<major>.<minor>` numeric components of a Linux kernel release string
/// (e.g., `"6.8.0-45-generic"` -> `Some((6, 8))`, `"7.0.14-28-pve"` -> `Some((7, 0))`).
pub fn parse_kernel_release(release: &str) -> Option<(u64, u64)> {
    let s = release.trim();
    let mut parts = s.split('.');
    let major_str = parts.next()?;
    let minor_raw = parts.next()?;
    let major_digits: String = major_str
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    let minor_digits: String = minor_raw
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if major_digits.is_empty() || minor_digits.is_empty() {
        return None;
    }
    Some((major_digits.parse().ok()?, minor_digits.parse().ok()?))
}

/// Returns whether `/proc/cmdline` enables IOMMU passthrough (`iommu=pt` or `iommu.passthrough=1`).
/// When multiple conflicting parameters appear on the command line, the last one wins, matching
/// Linux kernel parameter parsing.
pub fn cmdline_has_iommu_pt(cmdline: &str) -> bool {
    let mut enabled = false;
    for token in cmdline.split_whitespace() {
        if let Some(val) = token.strip_prefix("iommu=") {
            for item in val.split(',') {
                match item {
                    "pt" => enabled = true,
                    "nopt" | "force" => enabled = false,
                    _ => {}
                }
            }
        } else if let Some(val) = token.strip_prefix("iommu.passthrough=") {
            match val.to_ascii_lowercase().as_str() {
                "1" | "y" | "yes" | "on" | "true" => enabled = true,
                "0" | "n" | "no" | "off" | "false" => enabled = false,
                _ => {}
            }
        }
    }
    enabled
}

/// Inspects sysfs IOMMU group types, preferring `/sys/class/accel/accel<N>/device/iommu_group/type`
/// and falling back to `/sys/kernel/iommu_groups/*/type`.
pub fn inspect_iommu_domain(sys_root: &Path) -> (HpIommuDomain, Vec<String>) {
    let mut type_files: Vec<(String, PathBuf)> = Vec::new();

    // 1. Prefer the actual Gaudi compute accel device IOMMU group(s) when present.
    let accel_class = sys_root.join("class/accel");
    if let Ok(entries) = fs::read_dir(&accel_class) {
        let mut names: Vec<String> = entries
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|name| is_compute_accel_name(name))
            .collect();
        names.sort();
        for name in names {
            let p = accel_class.join(&name).join("device/iommu_group/type");
            if p.exists() {
                type_files.push((name, p));
            }
        }
    }

    // 2. Fallback to all `/sys/kernel/iommu_groups/*/type` entries.
    if type_files.is_empty() {
        let groups_dir = sys_root.join("kernel/iommu_groups");
        if let Ok(entries) = fs::read_dir(&groups_dir) {
            let mut groups: Vec<(u64, String, PathBuf)> = entries
                .flatten()
                .filter_map(|e| {
                    let name = e.file_name().into_string().ok()?;
                    let idx = name.parse::<u64>().ok()?;
                    let p = e.path().join("type");
                    p.exists().then_some((idx, format!("group{name}"), p))
                })
                .collect();
            groups.sort_by_key(|(idx, _, _)| *idx);
            for (_, label, path) in groups {
                type_files.push((label, path));
            }
        }
    }

    let mut saw_identity = false;
    let mut saw_translated = false;
    let mut checked = Vec::new();
    for (label, path) in type_files {
        if let Ok(raw) = fs::read_to_string(&path) {
            let kind = raw.trim();
            if kind.is_empty() {
                continue;
            }
            checked.push(format!("{label}={kind}"));
            let lower = kind.to_ascii_lowercase();
            if lower.starts_with("dma") {
                saw_translated = true;
            } else if lower == "identity" {
                saw_identity = true;
            }
        }
    }

    let domain = if saw_translated {
        HpIommuDomain::HpDomTranslated
    } else if saw_identity {
        HpIommuDomain::HpDomIdentity
    } else {
        HpIommuDomain::HpDomUnknown
    };
    (domain, checked)
}

/// True for compute accel device names (`accel0`, `accel1`, ...), false for control nodes
/// (`accel_controlD0`).
pub fn is_compute_accel_name(name: &str) -> bool {
    name.strip_prefix("accel")
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

/// Returns the canonical compute accel path if a `/proc/<pid>/fd/*` symlink target refers to
/// `/dev/accel/accel<N>` (ignoring control nodes like `accel_controlD0`).
pub fn compute_accel_fd_target(target: &Path) -> Option<String> {
    let raw = target.to_string_lossy();
    let trimmed = raw.strip_suffix(" (deleted)").unwrap_or(&raw);
    let rest = trimmed.strip_prefix("/dev/accel/")?;
    is_compute_accel_name(rest).then(|| trimmed.to_string())
}

/// Parses `(comm, state)` from a Linux `/proc/<pid>/stat` line.
/// Uses the last `')'` per `proc(5)` so process names containing spaces or parentheses parse cleanly.
pub fn parse_proc_stat(stat: &str) -> Option<(String, char)> {
    let open = stat.find('(')?;
    let close = stat.rfind(')')?;
    if close <= open {
        return None;
    }
    let comm = stat[open + 1..close].to_string();
    let after = stat[close + 1..].trim_start();
    let state = after.chars().next()?;
    Some((comm, state))
}

/// Scans `<proc_root>/<pid>/fd/*` for other processes holding an open compute `/dev/accel/accel<N>`
/// file descriptor and reads their `/proc/<pid>/stat` state.
pub fn scan_accel_holders(proc_root: &Path, self_pid: u32) -> Vec<AccelHolder> {
    let Ok(entries) = fs::read_dir(proc_root) else {
        return Vec::new();
    };
    let mut holders = Vec::new();
    for entry in entries.flatten() {
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        let Ok(pid) = name.parse::<u32>() else {
            continue;
        };
        if pid == self_pid {
            continue;
        }
        let fd_dir = entry.path().join("fd");
        let Ok(fds) = fs::read_dir(&fd_dir) else {
            continue;
        };
        let mut devices = BTreeSet::new();
        for fd_entry in fds.flatten() {
            if let Ok(target) = fs::read_link(fd_entry.path()) {
                if let Some(dev) = compute_accel_fd_target(&target) {
                    devices.insert(dev);
                }
            }
        }
        if devices.is_empty() {
            continue;
        }
        let stat_text = fs::read_to_string(entry.path().join("stat")).unwrap_or_default();
        let (comm, state) = parse_proc_stat(&stat_text).unwrap_or_else(|| ("unknown".into(), '?'));
        holders.push(AccelHolder {
            pid,
            comm,
            state,
            devices: devices.into_iter().collect(),
        });
    }
    holders.sort_by_key(|h| h.pid);
    holders
}

pub(super) fn is_uverbs_name(name: &str) -> bool {
    name.strip_prefix("uverbs")
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

pub(super) fn check_rw_accessible(path: &Path) -> bool {
    #[cfg(unix)]
    {
        let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
            return false;
        };
        // SAFETY: Valid NUL-terminated path passed to POSIX `access(2)` (never opens the device).
        if unsafe { access(c_path.as_ptr(), R_OK | W_OK) } != 0 {
            return false;
        }
        // When running as root (e.g. inside a CI container), `access(2)` succeeds even on mode
        // 0000 regular fixture files; enforce owner rw bits for non-device regular files so
        // permission-denied tests remain deterministic under root.
        if unsafe { geteuid() } == 0 {
            if let Ok(meta) = fs::metadata(path) {
                if meta.file_type().is_file() && (meta.mode() & 0o600) != 0o600 {
                    return false;
                }
            }
        }
        true
    }
    #[cfg(not(unix))]
    {
        fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .is_ok()
    }
}

/// Scans `<dev_root>/infiniband/uverbs*` for presence and read/write accessibility without
/// opening the RDMA character device.
pub fn scan_uverbs(dev_root: &Path) -> UverbsScan {
    let ib_dir = dev_root.join("infiniband");
    let Ok(entries) = fs::read_dir(&ib_dir) else {
        return UverbsScan {
            devices: Vec::new(),
            accessible: Vec::new(),
            inaccessible: Vec::new(),
        };
    };
    let mut names: Vec<(u64, String, PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            if !is_uverbs_name(&name) {
                return None;
            }
            let idx = name.strip_prefix("uverbs")?.parse::<u64>().ok()?;
            Some((idx, name, e.path()))
        })
        .collect();
    names.sort_by_key(|(idx, _, _)| *idx);

    let mut devices = Vec::with_capacity(names.len());
    let mut accessible = Vec::new();
    let mut inaccessible = Vec::new();
    for (_, name, path) in names {
        let display = format!("/dev/infiniband/{name}");
        if check_rw_accessible(&path) {
            accessible.push(display.clone());
        } else {
            inaccessible.push(display.clone());
        }
        devices.push(display);
    }
    UverbsScan {
        devices,
        accessible,
        inaccessible,
    }
}

/// Reads `<sys_root>/class/infiniband/hbl_*/ports/*/hw_counters/pcs_link_toggles`.
pub fn scan_pcs_toggles(sys_root: &Path) -> Vec<PcsPortCounter> {
    let ib_class = sys_root.join("class/infiniband");
    let Ok(devs) = fs::read_dir(&ib_class) else {
        return Vec::new();
    };
    let mut dev_names: Vec<String> = devs
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with("hbl_"))
        .collect();
    dev_names.sort();

    let mut out = Vec::new();
    for dev in dev_names {
        let ports_dir = ib_class.join(&dev).join("ports");
        let Ok(ports) = fs::read_dir(&ports_dir) else {
            continue;
        };
        let mut port_list: Vec<(u64, String, PathBuf)> = ports
            .flatten()
            .filter_map(|e| {
                let pname = e.file_name().into_string().ok()?;
                let pnum = pname.parse::<u64>().ok()?;
                let counter_path = e.path().join("hw_counters/pcs_link_toggles");
                counter_path.exists().then_some((pnum, pname, counter_path))
            })
            .collect();
        port_list.sort_by_key(|(pnum, _, _)| *pnum);

        for (_, pname, cpath) in port_list {
            if let Ok(raw) = fs::read_to_string(&cpath) {
                if let Ok(toggles) = raw.trim().parse::<u64>() {
                    out.push(PcsPortCounter {
                        device: dev.clone(),
                        port: pname,
                        toggles,
                    });
                }
            }
        }
    }
    out
}

/// Whether `node` is in a kernel list like `0-1,3`. None if the text is no such list.
fn in_list(list: &str, node: u32) -> Option<bool> {
    let mut found = false;
    for part in list.trim().split(',') {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        found |= (first.parse::<u32>().ok()?..=last.parse::<u32>().ok()?).contains(&node);
    }
    Some(found)
}

/// Counts the free blocks an open of the card can use, from `<proc_root>/buddyinfo`, on the memory nodes this process
/// may use.
///
/// Only zone Normal counts. The driver's allocation prefers it, and the kernel keeps a reserve of the lower zones back:
/// in a failed open DMA32 still listed 153 blocks of 2 MiB or more, and DMA always lists some.
pub fn scan_free_blocks(proc_root: &Path, page_bytes: u64) -> Result<FreeBlocks, String> {
    let order = hp_open_block_order(page_bytes).ok_or_else(|| format!("a page size of {page_bytes} bytes"))?;
    let read = |name: &str| fs::read_to_string(proc_root.join(name)).map_err(|e| format!("/proc/{name}: {e}"));
    let status = read("self/status")?;
    // A kernel without cpusets writes no such line and allows every node.
    let allowed = status.lines().find_map(|l| l.strip_prefix("Mems_allowed_list:"));
    let mut nodes = Vec::new();
    for line in read("buddyinfo")?.lines() {
        let bad = || format!("/proc/buddyinfo has the line {line:?}");
        // Node 0, zone   Normal  255871 173213 ...: the free blocks of each order from 0
        let (node, zone) = line.strip_prefix("Node ").and_then(|l| l.split_once(", zone ")).ok_or_else(bad)?;
        let node = node.trim().parse::<u32>().map_err(|_| bad())?;
        let mut words = zone.split_whitespace();
        if words.next() != Some("Normal") {
            continue;
        }
        if let Some(list) = allowed {
            if !in_list(list, node).ok_or_else(|| format!("/proc/self/status allows the memory nodes {list:?}"))? {
                continue;
            }
        }
        let counts = words.map(str::parse::<u64>).collect::<Result<Vec<_>, _>>().map_err(|_| bad())?;
        let large = counts.get(order as usize..).filter(|c| !c.is_empty()).ok_or_else(bad)?;
        nodes.push((node, large.iter().fold(0, |sum: u64, n| sum.saturating_add(*n))));
    }
    if nodes.is_empty() {
        return Err("no zone Normal on the memory nodes this process may use".into());
    }
    Ok(FreeBlocks { page_bytes, order, nodes })
}
