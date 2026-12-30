//! What the host and the control groups of this process can still give.

use super::{group_dirs, memory_group, parse_meminfo_available, peak, read_chain, Admitted, Stage};

/// One control group of this process's chain: its own group, or a group above it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Group {
    /// Limit of the group (`None`: it has none).
    pub limit: Option<u64>,
    /// The size above which the kernel slows the group down and reclaims from it (`memory.high`
    /// of a version 2 group; `None`: not set). A cache of anonymous memory cannot be reclaimed,
    /// so a process that grows past it is throttled at every page it takes: for a server that
    /// is a limit too.
    pub high: Option<u64>,
    /// Memory the group has in use that it cannot give back by dropping file pages (its own
    /// and that of every group below it).
    pub in_use: Option<u64>,
}

/// What the host can still give this process, in bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostMemory {
    /// `MemAvailable` of the host (or of the container's view of it).
    pub host_available: u64,
    /// The memory-controlled groups this process is in, its own first, then each group above
    /// it up to the top of what it can see. A limit on any of them bounds the process.
    pub groups: Vec<Group>,
    /// Why the limits of this process are not established, when they are not: what the host
    /// has available could not be read, or the process is in a memory-controlled group whose
    /// limit could not be. `available()` is then only what could be read.
    pub unread: Option<String>,
}

impl HostMemory {
    /// Reads what the host has available and the memory control groups of this process.
    pub fn read() -> Self {
        Self::read_at(std::path::Path::new("/"))
    }

    /// [`Self::read`] with every file looked up below `root` instead of `/` (tests give a
    /// made-up tree): `proc/meminfo`, `proc/self/cgroup`, `proc/self/mountinfo` and the mount
    /// points the last one names.
    pub fn read_at(root: &std::path::Path) -> Self {
        let text = |rel: &str| std::fs::read_to_string(root.join(rel));
        let (host_available, mut unread) = match text("proc/meminfo")
            .ok()
            .as_deref()
            .and_then(parse_meminfo_available)
        {
            Some(b) => (b, None),
            None => (
                u64::MAX,
                Some("what the host has available cannot be read from /proc/meminfo".to_owned()),
            ),
        };
        let mut groups = Vec::new();
        // A kernel without control groups has no such file: nothing bounds the process there.
        if let Ok(cgroup) = text("proc/self/cgroup") {
            if let Some((hierarchy, path)) = memory_group(&cgroup) {
                let mountinfo = text("proc/self/mountinfo").unwrap_or_default();
                match group_dirs(root, hierarchy, &path, &mountinfo) {
                    Ok((dirs, root_last)) => {
                        let (read, why) = read_chain(hierarchy, &dirs, root_last);
                        groups = read;
                        unread = unread.or(why);
                    }
                    Err(why) => unread = unread.or(Some(why)),
                }
            }
        }
        Self {
            host_available,
            groups,
            unread,
        }
    }

    /// A host with no control group limit (tests, and messages about a plain host).
    pub fn of_host(host_available: u64) -> Self {
        Self {
            host_available,
            groups: Vec::new(),
            unread: None,
        }
    }

    /// Are the limits of this process established: what the host has available was read, and
    /// so was the limit of every memory-controlled group the process is in?
    pub fn limits_known(&self) -> bool {
        self.unread.is_none()
    }

    /// Bytes this process can still take: what the host has available, and no more than any
    /// group of its chain has left before its limit or before the kernel slows it down. Each
    /// bound is taken into account by the verified `hc_chain_step`; the walk over the chain is
    /// all that happens here.
    pub fn available(&self) -> u64 {
        self.groups.iter().fold(self.host_available, |left, g| {
            [g.limit, g.high].into_iter().fold(left, |left, bound| {
                crate::decisions::hc_chain_step(
                    left,
                    bound.is_some(),
                    bound.unwrap_or(0),
                    g.in_use.unwrap_or(0),
                )
            })
        })
    }

    /// Leave to take `need` bytes for `what` now, against this reading ([`Admitted::ask`]). An
    /// error says what was asked for and what there is.
    pub fn admit(&self, what: &str, need: u64) -> Result<Admitted, String> {
        let available = self.available();
        Admitted::ask(need, available).ok_or_else(|| {
            let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
            format!(
                "{what} needs {:.2} GiB of host memory, and {:.2} GiB are available now ({})",
                gib(need),
                gib(available),
                self.describe()
            )
        })
    }

    /// [`check_load`] against this reading.
    pub fn admit_load(&self, stages: &[Stage]) -> Result<(), String> {
        let (need, what) = peak(stages);
        self.admit(&format!("this load ({what})"), need).map(|_| ()).map_err(|e| {
            let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
            let steps: Vec<_> = stages
                .iter()
                .map(|s| format!("{} keeps {:.1} MiB and takes {:.1} MiB while it runs", s.what, mib(s.keeps), mib(s.scratch)))
                .collect();
            format!("{e}. Its steps: {}", steps.join("; "))
        })
    }

    /// The numbers behind [`Self::available`], for a message: every group that has a limit,
    /// with how far above the process's own group it is, and what could not be read.
    pub fn describe(&self) -> String {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let limits: Vec<String> = self
            .groups
            .iter()
            .enumerate()
            .flat_map(|(up, g)| {
                let place = match up {
                    0 => "its own group".to_string(),
                    1 => "the group above".to_string(),
                    n => format!("{n} groups above"),
                };
                let in_use = gib(g.in_use.unwrap_or(0));
                [
                    g.limit
                        .map(|l| format!("{:.2} GiB with {in_use:.2} GiB in use ({place})", gib(l))),
                    g.high.map(|h| {
                        format!(
                            "{:.2} GiB before the kernel slows the group down, with {in_use:.2} GiB in use ({place})",
                            gib(h)
                        )
                    }),
                ]
            })
            .flatten()
            .collect();
        let host = if self.host_available == u64::MAX {
            "host available unknown".to_owned()
        } else {
            format!("host available {:.2} GiB", gib(self.host_available))
        };
        let groups = if limits.is_empty() {
            "no control group limit".to_owned()
        } else {
            format!("control group limit {}", limits.join(", "))
        };
        match &self.unread {
            Some(why) => format!("{host}; {groups}; not established: {why}"),
            None => format!("{host}; {groups}"),
        }
    }
}
