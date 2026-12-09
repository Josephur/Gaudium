//! Host readiness and pre-open Gaudi 2 preflight diagnostics.
//!
//! All admission, warning, and severity decisions live in `gaudium/verified/host_preflight.bend`
//! and are called through `crate::verified::hp_*`. This Rust shell performs only procfs/sysfs/dev
//! I/O, text parsing, and operator-facing formatting (`AGENTS.md` §3a).

use std::collections::BTreeSet;
use std::ffi::{c_char, c_int, CString};
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use crate::synapse::comm_layer;
use crate::verified::{
    hp_accel_admit, hp_accel_blocks, hp_accel_warns, hp_iommu_check, hp_iommu_warns, hp_overall,
    hp_overall_blocks, hp_overall_passes, hp_pcs_check, hp_pcs_warns, hp_uverbs_check,
    hp_uverbs_needs_attention, HpAccelVerdict, HpIommuDomain, HpIommuVerdict, HpOverall,
    HpPcsVerdict, HpUverbsVerdict,
};

/// Minimum Linux kernel `(major, minor)` where `iommu=pt` / an `identity` IOMMU domain is
/// required for Gaudi 2 host-resident PMMU page tables (`hl_mmu_hr_init`).
pub const MIN_IOMMU_PT_KERNEL: (u64, u64) = (6, 8);

/// Default `pcs_link_toggles` warning threshold on inspected `hbl_*` ports.
/// The driver (`hbl_cn_get_port_toggle_cnt`) excludes the initial link-up, so any count > 0
/// indicates link flapping after bring-up.
pub const DEFAULT_PCS_TOGGLE_WARN_THRESHOLD: u64 = 0;

const R_OK: c_int = 4;
const W_OK: c_int = 2;

#[cfg(target_os = "linux")]
const RLIMIT_MEMLOCK: c_int = 8;

#[cfg(target_os = "linux")]
#[repr(C)]
struct RLimit {
    rlim_cur: u64,
    rlim_max: u64,
}

#[cfg(unix)]
unsafe extern "C" {
    fn access(pathname: *const c_char, mode: c_int) -> c_int;
    fn geteuid() -> u32;
    #[cfg(target_os = "linux")]
    fn getrlimit(resource: c_int, rlim: *mut RLimit) -> c_int;
}

/// Injectable filesystem roots for live inspection and deterministic off-card tests.
#[derive(Debug, Clone)]
pub struct PreflightPaths {
    pub proc_root: PathBuf,
    pub sys_root: PathBuf,
    pub dev_root: PathBuf,
    pub self_pid: u32,
}

impl PreflightPaths {
    pub fn live() -> Self {
        Self {
            proc_root: PathBuf::from("/proc"),
            sys_root: PathBuf::from("/sys"),
            dev_root: PathBuf::from("/dev"),
            self_pid: std::process::id(),
        }
    }
}

/// Controls which checks run and which caller-configured thresholds are passed to the verified
/// core.
#[derive(Debug, Clone, Copy)]
pub struct PreflightOptions {
    pub comm_layer_off: bool,
    pub include_pcs: bool,
    pub pcs_warn_threshold: u64,
    pub min_iommu_kernel: (u64, u64),
}

impl PreflightOptions {
    /// Fast startup preflight run before `synDeviceAcquire`: skips `pcs_link_toggles` firmware
    /// queries so normal startup and `--no-comm-layer` serving add negligible overhead.
    pub fn startup() -> Self {
        Self {
            comm_layer_off: comm_layer::is_off(),
            include_pcs: false,
            pcs_warn_threshold: DEFAULT_PCS_TOGGLE_WARN_THRESHOLD,
            min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
        }
    }

    /// Full diagnostic inspection for `gaudium --doctor` (never opens `/dev/accel/accel*`).
    pub fn doctor() -> Self {
        Self {
            comm_layer_off: comm_layer::is_off(),
            include_pcs: true,
            pcs_warn_threshold: DEFAULT_PCS_TOGGLE_WARN_THRESHOLD,
            min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
        }
    }

    /// Post-failure diagnostic inspection run only after `synDeviceAcquireByDeviceType` fails.
    pub fn acquire_failure() -> Self {
        let off = comm_layer::is_off();
        Self {
            comm_layer_off: off,
            include_pcs: !off,
            pcs_warn_threshold: DEFAULT_PCS_TOGGLE_WARN_THRESHOLD,
            min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
        }
    }
}

/// Another process currently holding at least one compute `/dev/accel/accel<N>` file descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccelHolder {
    pub pid: u32,
    pub comm: String,
    pub state: char,
    pub devices: Vec<String>,
}

/// Observed `/dev/infiniband/uverbs*` inventory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UverbsScan {
    pub devices: Vec<String>,
    pub accessible: Vec<String>,
    pub inaccessible: Vec<String>,
}

/// Observed `pcs_link_toggles` counter on one `hbl_*` InfiniBand port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcsPortCounter {
    pub device: String,
    pub port: String,
    pub toggles: u64,
}

/// Full structured preflight report combining raw host observations with verified verdicts.
#[derive(Debug, Clone)]
pub struct PreflightReport {
    pub kernel_release: Option<String>,
    pub kernel_version: Option<(u64, u64)>,
    pub min_iommu_kernel: (u64, u64),
    pub cmdline_iommu_pt: bool,
    pub iommu_domain: HpIommuDomain,
    pub iommu_groups_checked: Vec<String>,
    pub iommu_verdict: HpIommuVerdict,

    pub accel_holders: Vec<AccelHolder>,
    pub d_state_holders: u64,
    pub active_holders: u64,
    pub accel_verdict: HpAccelVerdict,

    pub comm_layer_off: bool,
    pub uverbs: UverbsScan,
    pub uverbs_verdict: HpUverbsVerdict,

    pub pcs_inspected: bool,
    pub pcs_warn_threshold: u64,
    pub pcs_ports: Vec<PcsPortCounter>,
    pub pcs_max_toggles: u64,
    pub pcs_verdict: HpPcsVerdict,

    pub overall: HpOverall,
}

/// Informational host OS tuning telemetry reported by `gaudium --doctor` (decides nothing;
/// stays in Rust per `AGENTS.md` §3a).
#[derive(Debug, Clone, Default)]
pub struct HostTuningSnapshot {
    pub swappiness: Option<String>,
    pub nr_hugepages: Option<String>,
    pub nr_overcommit_hugepages: Option<String>,
    pub max_map_count: Option<String>,
    pub thp_enabled: Option<String>,
    pub thp_defrag: Option<String>,
    pub tcp_congestion: Option<String>,
    pub default_qdisc: Option<String>,
    pub memlock_limit: Option<String>,
}

impl HostTuningSnapshot {
    pub fn read(paths: &PreflightPaths) -> Self {
        let read_trim = |p: PathBuf| -> Option<String> {
            fs::read_to_string(p).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
        };
        Self {
            swappiness: read_trim(paths.proc_root.join("sys/vm/swappiness")),
            nr_hugepages: read_trim(paths.proc_root.join("sys/vm/nr_hugepages")),
            nr_overcommit_hugepages: read_trim(
                paths.proc_root.join("sys/vm/nr_overcommit_hugepages"),
            ),
            max_map_count: read_trim(paths.proc_root.join("sys/vm/max_map_count")),
            thp_enabled: read_trim(paths.sys_root.join("kernel/mm/transparent_hugepage/enabled")),
            thp_defrag: read_trim(paths.sys_root.join("kernel/mm/transparent_hugepage/defrag")),
            tcp_congestion: read_trim(
                paths.proc_root.join("sys/net/ipv4/tcp_congestion_control"),
            ),
            default_qdisc: read_trim(paths.proc_root.join("sys/net/core/default_qdisc")),
            memlock_limit: read_memlock_limit(),
        }
    }
}

fn read_memlock_limit() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let mut rl = RLimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: Valid mutable pointer to `RLimit`.
        if unsafe { getrlimit(RLIMIT_MEMLOCK, &mut rl) } == 0 {
            if rl.rlim_cur == u64::MAX {
                return Some("unlimited".into());
            }
            return Some(format!("{} bytes", rl.rlim_cur));
        }
    }
    None
}

/// Runs the fast startup preflight on the live host.
pub fn run_startup_preflight() -> PreflightReport {
    run_preflight(&PreflightPaths::live(), PreflightOptions::startup())
}

/// Runs the post-failure diagnostic preflight on the live host after `synDeviceAcquire` fails.
pub fn run_acquire_failure_preflight() -> PreflightReport {
    run_preflight(&PreflightPaths::live(), PreflightOptions::acquire_failure())
}

/// Runs the full `gaudium --doctor` inspection on the live host without opening `/dev/accel*`.
pub fn run_doctor() -> (PreflightReport, HostTuningSnapshot) {
    let paths = PreflightPaths::live();
    let report = run_preflight(&paths, PreflightOptions::doctor());
    let tuning = HostTuningSnapshot::read(&paths);
    (report, tuning)
}

/// Runs host preflight against injectable `proc`/`sys`/`dev` roots using the verified core.
pub fn run_preflight(paths: &PreflightPaths, opts: PreflightOptions) -> PreflightReport {
    let kernel_release = read_kernel_release(&paths.proc_root);
    let kernel_version = kernel_release.as_deref().and_then(parse_kernel_release);
    let cmdline_text = fs::read_to_string(paths.proc_root.join("cmdline")).unwrap_or_default();
    let cmdline_iommu_pt = cmdline_has_iommu_pt(&cmdline_text);
    let (iommu_domain, iommu_groups_checked) = inspect_iommu_domain(&paths.sys_root);

    let (maj, min) = kernel_version.unwrap_or((0, 0));
    let iommu_verdict = hp_iommu_check(
        maj,
        min,
        opts.min_iommu_kernel.0,
        opts.min_iommu_kernel.1,
        cmdline_iommu_pt,
        iommu_domain,
    );

    let accel_holders = scan_accel_holders(&paths.proc_root, paths.self_pid);
    let d_state_holders = accel_holders.iter().filter(|h| h.state == 'D').count() as u64;
    let active_holders = accel_holders.iter().filter(|h| h.state != 'D').count() as u64;
    let accel_verdict = hp_accel_admit(d_state_holders, active_holders);

    let uverbs = scan_uverbs(&paths.dev_root);
    let uverbs_verdict = hp_uverbs_check(
        opts.comm_layer_off,
        uverbs.devices.len() as u64,
        uverbs.accessible.len() as u64,
    );

    let pcs_ports = if opts.include_pcs && !opts.comm_layer_off {
        scan_pcs_toggles(&paths.sys_root)
    } else {
        Vec::new()
    };
    let pcs_max_toggles = pcs_ports.iter().map(|p| p.toggles).max().unwrap_or(0);
    let pcs_verdict = hp_pcs_check(
        opts.comm_layer_off,
        pcs_ports.len() as u64,
        pcs_max_toggles,
        opts.pcs_warn_threshold,
    );

    let overall = hp_overall(accel_verdict, iommu_verdict, uverbs_verdict, pcs_verdict);

    PreflightReport {
        kernel_release,
        kernel_version,
        min_iommu_kernel: opts.min_iommu_kernel,
        cmdline_iommu_pt,
        iommu_domain,
        iommu_groups_checked,
        iommu_verdict,
        accel_holders,
        d_state_holders,
        active_holders,
        accel_verdict,
        comm_layer_off: opts.comm_layer_off,
        uverbs,
        uverbs_verdict,
        pcs_inspected: opts.include_pcs && !opts.comm_layer_off,
        pcs_warn_threshold: opts.pcs_warn_threshold,
        pcs_ports,
        pcs_max_toggles,
        pcs_verdict,
        overall,
    }
}

impl PreflightReport {
    /// True when opening `/dev/accel/accel*` must be refused immediately (verified `hp_overall_blocks`).
    pub fn blocks_open(&self) -> bool {
        hp_overall_blocks(self.overall)
    }

    /// True when all checks passed with no warnings or blocks (verified `hp_overall_passes`).
    pub fn is_clean(&self) -> bool {
        hp_overall_passes(self.overall)
    }

    /// Actionable refusal error when `blocks_open()` is true (wedged `D`-state holder).
    pub fn blocking_message(&self) -> String {
        let wedged: Vec<String> = self
            .accel_holders
            .iter()
            .filter(|h| h.state == 'D')
            .map(|h| {
                format!(
                    "PID {} ({}, state {}) holding {}",
                    h.pid,
                    h.comm,
                    h.state,
                    h.devices.join(", ")
                )
            })
            .collect();
        let detail = if wedged.is_empty() {
            format!("{} D-state holder(s)", self.d_state_holders)
        } else {
            wedged.join("; ")
        };
        format!(
            "refusing to open Gaudi 2 device: wedged uninterruptible D-state process(es) hold \
             /dev/accel/accel*: {detail}. Opening the card concurrently hangs or crashes both \
             processes. Wait for habanalabs kernel teardown to finish or reboot the host if the \
             process remains wedged (avoid SIGKILL / kill -9 / docker rm -f on active card holders; \
             stop with SIGTERM instead)"
        )
    }

    /// Non-blocking warning lines for startup stderr or acquire-failure diagnostics.
    pub fn warning_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if hp_accel_warns(self.accel_verdict) {
            let live: Vec<String> = self
                .accel_holders
                .iter()
                .filter(|h| h.state != 'D')
                .map(|h| {
                    format!(
                        "PID {} ({}, state {}) holding {}",
                        h.pid,
                        h.comm,
                        h.state,
                        h.devices.join(", ")
                    )
                })
                .collect();
            lines.push(format!(
                "another process currently holds the Gaudi 2 compute device: {} \
                 (only one process may own /dev/accel/accel* at a time; waiting for release)",
                live.join("; ")
            ));
        }
        if hp_iommu_warns(self.iommu_verdict) {
            let kver = self
                .kernel_release
                .as_deref()
                .unwrap_or("unknown");
            let reason = match self.iommu_verdict {
                HpIommuVerdict::HpIommuWarnTranslated => format!(
                    "active IOMMU domain is translated (DMA/DMA-FQ) on kernel {kver} \
                     (groups: {})",
                    self.iommu_groups_checked.join(", ")
                ),
                HpIommuVerdict::HpIommuWarnMissingPt => format!(
                    "iommu=pt is absent from /proc/cmdline and no identity IOMMU domain was \
                     observed on kernel {kver}"
                ),
                HpIommuVerdict::HpIommuOk => unreachable!(),
            };
            lines.push(format!(
                "IOMMU passthrough check: {reason}. On Linux kernel >= {}.{}, Gaudi 2 \
                 host-resident PMMU page tables (hl_mmu_hr_init) require passthrough/identity \
                 IOMMU mode to prevent page-table corruption, acquire failures, or H2D DMA \
                 degradation; add `iommu=pt` (with `intel_iommu=on` or `amd_iommu=on`) to GRUB \
                 and reboot (see docs/host-tuning.md)",
                self.min_iommu_kernel.0, self.min_iommu_kernel.1
            ));
        }
        if hp_uverbs_needs_attention(self.uverbs_verdict) {
            let detail = match self.uverbs_verdict {
                HpUverbsVerdict::HpUverbsMissing => {
                    "no /dev/infiniband/uverbs* devices found while communication layer is enabled"
                        .to_string()
                }
                HpUverbsVerdict::HpUverbsInaccessible => format!(
                    "/dev/infiniband/uverbs* devices exist ({}) but none are readable+writable by \
                     this process while communication layer is enabled",
                    self.uverbs.inaccessible.join(", ")
                ),
                HpUverbsVerdict::HpUverbsOk | HpUverbsVerdict::HpUverbsNotNeeded => unreachable!(),
            };
            lines.push(format!(
                "RDMA uverbs check: {detail}. SynapseAI initializes HCCL/IBV at synDeviceAcquire \
                 by default; expose /dev/infiniband with read/write access (or load habanalabs_ib \
                 + ib_uverbs), or pass --no-comm-layer for single-card inference"
            ));
        }
        if hp_pcs_warns(self.pcs_verdict) {
            let flapping: Vec<String> = self
                .pcs_ports
                .iter()
                .filter(|p| p.toggles > self.pcs_warn_threshold)
                .map(|p| format!("{}/port{}={}", p.device, p.port, p.toggles))
                .collect();
            lines.push(format!(
                "NIC PCS link stability check: pcs_link_toggles exceeded threshold {} \
                 (max={}, ports: {}). Inspect cabling/transceivers or pass --no-comm-layer for \
                 single-card inference",
                self.pcs_warn_threshold,
                self.pcs_max_toggles,
                flapping.join(", ")
            ));
        }
        lines
    }

    /// Formats a concise diagnostic suffix when `synDeviceAcquire` fails.
    pub fn acquire_failure_hint(&self) -> Option<String> {
        if self.blocks_open() {
            return Some(self.blocking_message());
        }
        let warns = self.warning_lines();
        if warns.is_empty() {
            None
        } else {
            Some(warns.join(" | "))
        }
    }

    /// Formats the full human-readable report for `gaudium --doctor`.
    pub fn format_doctor(&self, tuning: &HostTuningSnapshot) -> String {
        let mut out = String::new();
        let overall_tag = match self.overall {
            HpOverall::HpPass => "PASS",
            HpOverall::HpWarn => "WARN",
            HpOverall::HpBlock => "BLOCK",
        };
        out.push_str(&format!(
            "Gaudium Host Preflight (--doctor): {overall_tag}\n"
        ));

        // 1. Accel D-state & active holder check
        let accel_tag = if hp_accel_blocks(self.accel_verdict) {
            "BLOCK"
        } else if hp_accel_warns(self.accel_verdict) {
            "WARN"
        } else {
            "PASS"
        };
        let accel_detail = if self.accel_holders.is_empty() {
            "no other process holds /dev/accel/accel*".to_string()
        } else {
            self.accel_holders
                .iter()
                .map(|h| {
                    format!(
                        "PID {} ({}, state {}) -> {}",
                        h.pid,
                        h.comm,
                        h.state,
                        h.devices.join(",")
                    )
                })
                .collect::<Vec<_>>()
                .join("; ")
        };
        out.push_str(&format!(
            "  [{accel_tag}] /dev/accel/accel* holders: {accel_detail}\n"
        ));

        // 2. Kernel >= 6.8 IOMMU passthrough check
        let iommu_tag = if hp_iommu_warns(self.iommu_verdict) {
            "WARN"
        } else {
            "PASS"
        };
        let kver_str = self.kernel_release.as_deref().unwrap_or("unknown");
        let dom_str = match self.iommu_domain {
            HpIommuDomain::HpDomIdentity => "identity",
            HpIommuDomain::HpDomTranslated => "translated (DMA/DMA-FQ)",
            HpIommuDomain::HpDomUnknown => "unknown",
        };
        out.push_str(&format!(
            "  [{iommu_tag}] kernel & IOMMU: release={kver_str}, cmdline iommu=pt={}, sysfs domain={dom_str}\n",
            if self.cmdline_iommu_pt { "yes" } else { "no" }
        ));

        // 3. uverbs check
        let uverbs_tag = if hp_uverbs_needs_attention(self.uverbs_verdict) {
            "WARN"
        } else {
            "PASS"
        };
        let uverbs_detail = match self.uverbs_verdict {
            HpUverbsVerdict::HpUverbsNotNeeded => format!(
                "skipped (--no-comm-layer active; {} device(s) present)",
                self.uverbs.devices.len()
            ),
            HpUverbsVerdict::HpUverbsOk => format!(
                "{}/{} accessible ({})",
                self.uverbs.accessible.len(),
                self.uverbs.devices.len(),
                self.uverbs.accessible.join(", ")
            ),
            HpUverbsVerdict::HpUverbsMissing => {
                "none found in /dev/infiniband (comm layer enabled)".to_string()
            }
            HpUverbsVerdict::HpUverbsInaccessible => format!(
                "0/{} accessible ({})",
                self.uverbs.devices.len(),
                self.uverbs.inaccessible.join(", ")
            ),
        };
        out.push_str(&format!(
            "  [{uverbs_tag}] /dev/infiniband/uverbs*: {uverbs_detail}\n"
        ));

        // 4. PCS link toggles
        let pcs_tag = if hp_pcs_warns(self.pcs_verdict) {
            "WARN"
        } else {
            "PASS"
        };
        let pcs_detail = match self.pcs_verdict {
            HpPcsVerdict::HpPcsSkipped => "skipped (--no-comm-layer active)".to_string(),
            HpPcsVerdict::HpPcsNoPorts => {
                "no /sys/class/infiniband/hbl_*/ports/*/hw_counters/pcs_link_toggles found"
                    .to_string()
            }
            HpPcsVerdict::HpPcsStable => format!(
                "{} port(s) inspected, max pcs_link_toggles={} (threshold {})",
                self.pcs_ports.len(),
                self.pcs_max_toggles,
                self.pcs_warn_threshold
            ),
            HpPcsVerdict::HpPcsFlapping => {
                let flapping: Vec<String> = self
                    .pcs_ports
                    .iter()
                    .filter(|p| p.toggles > self.pcs_warn_threshold)
                    .map(|p| format!("{}/port{}={}", p.device, p.port, p.toggles))
                    .collect();
                format!(
                    "{} port(s) inspected, max pcs_link_toggles={} > {} ({})",
                    self.pcs_ports.len(),
                    self.pcs_max_toggles,
                    self.pcs_warn_threshold,
                    flapping.join(", ")
                )
            }
        };
        out.push_str(&format!(
            "  [{pcs_tag}] NIC pcs_link_toggles: {pcs_detail}\n"
        ));

        // Remediation details
        if self.blocks_open() {
            out.push_str(&format!("  ACTION REQUIRED: {}\n", self.blocking_message()));
        }
        for w in self.warning_lines() {
            out.push_str(&format!("  WARNING: {w}\n"));
        }

        // Informational host tuning telemetry
        fn show(v: &Option<String>) -> &str {
            v.as_deref().unwrap_or("?")
        }
        out.push_str("Host OS tuning (informational; see docs/host-tuning.md):\n");
        out.push_str(&format!(
            "  [INFO] RLIMIT_MEMLOCK={} | vm.swappiness={} | vm.max_map_count={}\n",
            show(&tuning.memlock_limit),
            show(&tuning.swappiness),
            show(&tuning.max_map_count)
        ));
        out.push_str(&format!(
            "  [INFO] vm.nr_hugepages={} | vm.nr_overcommit_hugepages={}\n",
            show(&tuning.nr_hugepages),
            show(&tuning.nr_overcommit_hugepages)
        ));
        out.push_str(&format!(
            "  [INFO] THP enabled={} | THP defrag={}\n",
            show(&tuning.thp_enabled),
            show(&tuning.thp_defrag)
        ));
        out.push_str(&format!(
            "  [INFO] net.ipv4.tcp_congestion_control={} | net.core.default_qdisc={}\n",
            show(&tuning.tcp_congestion),
            show(&tuning.default_qdisc)
        ));
        out
    }
}

fn read_kernel_release(proc_root: &Path) -> Option<String> {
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

fn is_uverbs_name(name: &str) -> bool {
    name.strip_prefix("uverbs")
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

fn check_rw_accessible(path: &Path) -> bool {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{symlink, PermissionsExt};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    struct Fixture {
        root: PathBuf,
        paths: PreflightPaths,
    }

    impl Fixture {
        fn new(name: &str) -> Self {
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "gaudium_preflight_{name}_{}_{}",
                std::process::id(),
                id
            ));
            let _ = fs::remove_dir_all(&root);
            let proc_root = root.join("proc");
            let sys_root = root.join("sys");
            let dev_root = root.join("dev");
            fs::create_dir_all(proc_root.join("sys/kernel")).unwrap();
            fs::create_dir_all(&sys_root).unwrap();
            fs::create_dir_all(&dev_root).unwrap();
            Self {
                root,
                paths: PreflightPaths {
                    proc_root,
                    sys_root,
                    dev_root,
                    self_pid: 99999,
                },
            }
        }

        fn set_kernel(&self, release: &str) {
            fs::write(self.paths.proc_root.join("sys/kernel/osrelease"), release).unwrap();
        }

        fn set_cmdline(&self, cmdline: &str) {
            fs::write(self.paths.proc_root.join("cmdline"), cmdline).unwrap();
        }

        fn set_accel_iommu_type(&self, accel: &str, kind: &str) {
            let dir = self
                .paths
                .sys_root
                .join(format!("class/accel/{accel}/device/iommu_group"));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("type"), format!("{kind}\n")).unwrap();
        }

        fn set_global_iommu_group(&self, group: u32, kind: &str) {
            let dir = self
                .paths
                .sys_root
                .join(format!("kernel/iommu_groups/{group}"));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("type"), format!("{kind}\n")).unwrap();
        }

        fn add_proc(&self, pid: u32, comm: &str, state: char, fd_targets: &[&str]) {
            let pdir = self.paths.proc_root.join(pid.to_string());
            let fddir = pdir.join("fd");
            fs::create_dir_all(&fddir).unwrap();
            fs::write(
                pdir.join("stat"),
                format!("{pid} ({comm}) {state} 1 1 1 0 -1 4194304 0 0\n"),
            )
            .unwrap();
            for (idx, target) in fd_targets.iter().enumerate() {
                symlink(target, fddir.join((idx + 3).to_string())).unwrap();
            }
        }

        fn add_uverbs(&self, name: &str, mode: u32) {
            let dir = self.paths.dev_root.join("infiniband");
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join(name);
            fs::write(&path, "").unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
        }

        fn add_pcs_port(&self, dev: &str, port: u32, toggles: u64) {
            let dir = self
                .paths
                .sys_root
                .join(format!("class/infiniband/{dev}/ports/{port}/hw_counters"));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("pcs_link_toggles"), format!("{toggles}\n")).unwrap();
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn parses_kernel_releases_and_proc_stat_edge_cases() {
        assert_eq!(parse_kernel_release("6.8.0-45-generic"), Some((6, 8)));
        assert_eq!(parse_kernel_release("7.0.14-28-pve\n"), Some((7, 0)));
        assert_eq!(parse_kernel_release("6.6.32-lts"), Some((6, 6)));
        assert_eq!(parse_kernel_release("6.11-rc1"), Some((6, 11)));
        assert_eq!(parse_kernel_release("invalid"), None);

        // Process comm with spaces and parentheses must use the last ')' per proc(5).
        assert_eq!(
            parse_proc_stat("4219 (worker (gaudi 2)) D 1 4219 4219 0 -1"),
            Some(("worker (gaudi 2)".to_string(), 'D'))
        );
        assert_eq!(
            parse_proc_stat("100 (gaudium) S 1 100 100"),
            Some(("gaudium".to_string(), 'S'))
        );
        assert_eq!(parse_proc_stat("broken"), None);
    }

    #[test]
    fn cmdline_iommu_pt_parsing_respects_last_override() {
        assert!(cmdline_has_iommu_pt("BOOT_IMAGE=/vmlinuz intel_iommu=on iommu=pt quiet"));
        assert!(cmdline_has_iommu_pt("amd_iommu=on iommu.passthrough=1"));
        assert!(cmdline_has_iommu_pt("iommu=soft,pt"));
        assert!(!cmdline_has_iommu_pt("BOOT_IMAGE=/vmlinuz intel_iommu=on quiet"));
        assert!(!cmdline_has_iommu_pt("iommu=pt iommu=nopt"));
        assert!(!cmdline_has_iommu_pt("iommu=pt iommu.passthrough=0"));
        assert!(cmdline_has_iommu_pt("iommu=nopt iommu.passthrough=true"));
    }

    #[test]
    fn compute_accel_filter_ignores_control_nodes() {
        assert_eq!(
            compute_accel_fd_target(Path::new("/dev/accel/accel0")),
            Some("/dev/accel/accel0".to_string())
        );
        assert_eq!(
            compute_accel_fd_target(Path::new("/dev/accel/accel3 (deleted)")),
            Some("/dev/accel/accel3".to_string())
        );
        assert_eq!(
            compute_accel_fd_target(Path::new("/dev/accel/accel_controlD0")),
            None
        );
        assert_eq!(compute_accel_fd_target(Path::new("/dev/null")), None);
    }

    #[test]
    fn clean_host_kernel_7_identity_uverbs_ok_and_pcs_stable_passes() {
        let fx = Fixture::new("clean_host");
        fx.set_kernel("7.0.14-28-pve");
        fx.set_cmdline("BOOT_IMAGE=/vmlinuz intel_iommu=on iommu=pt");
        fx.set_accel_iommu_type("accel0", "identity");
        fx.add_uverbs("uverbs0", 0o660);
        fx.add_pcs_port("hbl_0", 1, 0);
        fx.add_pcs_port("hbl_0", 2, 0);
        // Self PID holding accel0 and another process holding only controlD0 must be ignored.
        fx.add_proc(fx.paths.self_pid, "gaudium", 'R', &["/dev/accel/accel0"]);
        fx.add_proc(1234, "hl-smi", 'S', &["/dev/accel/accel_controlD0"]);

        let report = run_preflight(
            &fx.paths,
            PreflightOptions {
                comm_layer_off: false,
                include_pcs: true,
                pcs_warn_threshold: 0,
                min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
            },
        );
        assert!(report.is_clean());
        assert!(!report.blocks_open());
        assert_eq!(report.iommu_verdict, HpIommuVerdict::HpIommuOk);
        assert_eq!(report.accel_verdict, HpAccelVerdict::HpAccelClear);
        assert_eq!(report.uverbs_verdict, HpUverbsVerdict::HpUverbsOk);
        assert_eq!(report.pcs_verdict, HpPcsVerdict::HpPcsStable);
        assert!(report.warning_lines().is_empty());
    }

    #[test]
    fn kernel_6_8_missing_iommu_pt_and_translated_domain_warn() {
        let fx = Fixture::new("iommu_missing_pt");
        fx.set_kernel("6.8.0-45-generic");
        fx.set_cmdline("BOOT_IMAGE=/vmlinuz intel_iommu=on quiet");
        fx.add_uverbs("uverbs0", 0o660);

        let r1 = run_preflight(
            &fx.paths,
            PreflightOptions {
                comm_layer_off: false,
                include_pcs: false,
                pcs_warn_threshold: 0,
                min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
            },
        );
        assert_eq!(r1.iommu_verdict, HpIommuVerdict::HpIommuWarnMissingPt);
        assert_eq!(r1.overall, HpOverall::HpWarn);
        assert!(!r1.blocks_open());
        assert!(r1.warning_lines().iter().any(|l| l.contains("iommu=pt")));

        // Even with iommu=pt on cmdline, an observed DMA-FQ translated group must still warn.
        fx.set_cmdline("intel_iommu=on iommu=pt");
        fx.set_global_iommu_group(37, "DMA-FQ");
        let r2 = run_preflight(
            &fx.paths,
            PreflightOptions {
                comm_layer_off: false,
                include_pcs: false,
                pcs_warn_threshold: 0,
                min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
            },
        );
        assert_eq!(r2.iommu_verdict, HpIommuVerdict::HpIommuWarnTranslated);
        assert_eq!(r2.overall, HpOverall::HpWarn);
        assert!(r2.warning_lines().iter().any(|l| l.contains("DMA/DMA-FQ")));

        // Kernel 7.0 with translated domain must also warn (higher major, lower minor 0 < 8).
        fx.set_kernel("7.0.1-generic");
        let r3 = run_preflight(
            &fx.paths,
            PreflightOptions {
                comm_layer_off: false,
                include_pcs: false,
                pcs_warn_threshold: 0,
                min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
            },
        );
        assert_eq!(r3.iommu_verdict, HpIommuVerdict::HpIommuWarnTranslated);

        // Older kernel 6.6 does not trigger the kernel 6.8+ warning.
        fx.set_kernel("6.6.30-lts");
        let r4 = run_preflight(
            &fx.paths,
            PreflightOptions {
                comm_layer_off: false,
                include_pcs: false,
                pcs_warn_threshold: 0,
                min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
            },
        );
        assert_eq!(r4.iommu_verdict, HpIommuVerdict::HpIommuOk);
        assert!(r4.is_clean());
    }

    #[test]
    fn wedged_d_state_holder_blocks_and_names_pid_and_state() {
        let fx = Fixture::new("dstate_block");
        fx.set_kernel("6.8.0-generic");
        fx.set_cmdline("iommu=pt");
        fx.set_accel_iommu_type("accel0", "identity");
        fx.add_uverbs("uverbs0", 0o660);
        fx.add_proc(4242, "stale-worker", 'D', &["/dev/accel/accel0"]);

        let report = run_preflight(
            &fx.paths,
            PreflightOptions {
                comm_layer_off: false,
                include_pcs: false,
                pcs_warn_threshold: 0,
                min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
            },
        );
        assert!(report.blocks_open());
        assert_eq!(report.accel_verdict, HpAccelVerdict::HpAccelWedgedDState);
        assert_eq!(report.d_state_holders, 1);
        let msg = report.blocking_message();
        assert!(msg.contains("PID 4242"), "msg={msg}");
        assert!(msg.contains("stale-worker"), "msg={msg}");
        assert!(msg.contains("state D"), "msg={msg}");
        assert!(msg.contains("/dev/accel/accel0"), "msg={msg}");
    }

    #[test]
    fn live_non_d_holder_warns_busy_without_hard_blocking() {
        let fx = Fixture::new("live_busy");
        fx.set_kernel("6.8.0-generic");
        fx.set_cmdline("iommu=pt");
        fx.set_accel_iommu_type("accel0", "identity");
        fx.add_uverbs("uverbs0", 0o660);
        fx.add_proc(5150, "gaudium-server", 'S', &["/dev/accel/accel0"]);

        let report = run_preflight(
            &fx.paths,
            PreflightOptions {
                comm_layer_off: false,
                include_pcs: false,
                pcs_warn_threshold: 0,
                min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
            },
        );
        assert!(!report.blocks_open());
        assert!(!report.is_clean());
        assert_eq!(report.accel_verdict, HpAccelVerdict::HpAccelBusy);
        assert_eq!(report.overall, HpOverall::HpWarn);
        let warns = report.warning_lines();
        assert!(warns.iter().any(|l| l.contains("PID 5150") && l.contains("state S")));
    }

    #[test]
    fn uverbs_and_pcs_checks_respect_comm_layer_mode() {
        let fx = Fixture::new("uverbs_pcs");
        fx.set_kernel("6.8.0-generic");
        fx.set_cmdline("iommu=pt");
        fx.set_accel_iommu_type("accel0", "identity");
        fx.add_pcs_port("hbl_0", 1, 0);
        fx.add_pcs_port("hbl_0", 9, 4);

        // Comm layer enabled, no /dev/infiniband/uverbs* -> warns uverbs missing AND PCS flapping.
        let r_comm = run_preflight(
            &fx.paths,
            PreflightOptions {
                comm_layer_off: false,
                include_pcs: true,
                pcs_warn_threshold: 0,
                min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
            },
        );
        assert_eq!(r_comm.uverbs_verdict, HpUverbsVerdict::HpUverbsMissing);
        assert_eq!(r_comm.pcs_verdict, HpPcsVerdict::HpPcsFlapping);
        assert_eq!(r_comm.overall, HpOverall::HpWarn);
        let warns = r_comm.warning_lines();
        assert!(warns.iter().any(|l| l.contains("uverbs*")));
        assert!(warns.iter().any(|l| l.contains("hbl_0/port9=4")));

        // Add inaccessible uverbs0 -> HpUverbsInaccessible.
        fx.add_uverbs("uverbs0", 0o000);
        let r_perm = run_preflight(
            &fx.paths,
            PreflightOptions {
                comm_layer_off: false,
                include_pcs: false,
                pcs_warn_threshold: 0,
                min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
            },
        );
        assert_eq!(r_perm.uverbs_verdict, HpUverbsVerdict::HpUverbsInaccessible);
        assert_eq!(r_perm.pcs_verdict, HpPcsVerdict::HpPcsNoPorts);

        // With --no-comm-layer, missing/inaccessible uverbs and flapping PCS ports pass cleanly.
        let r_nocomm = run_preflight(
            &fx.paths,
            PreflightOptions {
                comm_layer_off: true,
                include_pcs: true,
                pcs_warn_threshold: 0,
                min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
            },
        );
        assert_eq!(r_nocomm.uverbs_verdict, HpUverbsVerdict::HpUverbsNotNeeded);
        assert_eq!(r_nocomm.pcs_verdict, HpPcsVerdict::HpPcsSkipped);
        assert!(r_nocomm.is_clean());
    }

    #[test]
    fn doctor_formatting_includes_verdicts_and_tuning_snapshot() {
        let fx = Fixture::new("doctor_fmt");
        fx.set_kernel("6.8.1-generic");
        fx.set_cmdline("intel_iommu=on iommu=pt");
        fx.set_accel_iommu_type("accel0", "identity");
        fx.add_uverbs("uverbs0", 0o660);
        fx.add_pcs_port("hbl_0", 1, 0);
        fs::create_dir_all(fx.paths.proc_root.join("sys/vm")).unwrap();
        fs::write(fx.paths.proc_root.join("sys/vm/swappiness"), "1\n").unwrap();
        fs::write(fx.paths.proc_root.join("sys/vm/max_map_count"), "262144\n").unwrap();

        let report = run_preflight(
            &fx.paths,
            PreflightOptions {
                comm_layer_off: false,
                include_pcs: true,
                pcs_warn_threshold: 0,
                min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
            },
        );
        let tuning = HostTuningSnapshot::read(&fx.paths);
        let text = report.format_doctor(&tuning);
        assert!(text.contains("Gaudium Host Preflight (--doctor): PASS"));
        assert!(text.contains("vm.swappiness=1"));
        assert!(text.contains("vm.max_map_count=262144"));
    }

    #[test]
    fn proc_version_fallback_and_acquire_failure_hint_work() {
        let fx = Fixture::new("proc_ver_fallback");
        // Omit sys/kernel/osrelease and provide /proc/version instead.
        fs::write(
            fx.paths.proc_root.join("version"),
            "Linux version 6.8.12-custom (gcc 13.2) #1 SMP\n",
        )
        .unwrap();
        fx.set_cmdline("quiet");
        // Add an unreadable PID fd dir (mode 0o000) to confirm scan_accel_holders skips it cleanly.
        let pdir = fx.paths.proc_root.join("7777");
        let fddir = pdir.join("fd");
        fs::create_dir_all(&fddir).unwrap();
        fs::set_permissions(&fddir, fs::Permissions::from_mode(0o000)).unwrap();

        let report = run_preflight(
            &fx.paths,
            PreflightOptions {
                comm_layer_off: false,
                include_pcs: true,
                pcs_warn_threshold: 0,
                min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
            },
        );
        // Restore permissions so Drop can remove temp dir cleanly.
        let _ = fs::set_permissions(&fddir, fs::Permissions::from_mode(0o700));

        assert_eq!(report.kernel_version, Some((6, 8)));
        assert_eq!(report.iommu_verdict, HpIommuVerdict::HpIommuWarnMissingPt);
        assert_eq!(report.uverbs_verdict, HpUverbsVerdict::HpUverbsMissing);
        let hint = report.acquire_failure_hint().expect("expected hint");
        assert!(hint.contains("iommu=pt"), "hint={hint}");
        assert!(hint.contains("uverbs*"), "hint={hint}");

        // With iommu=pt on cmdline and no sysfs IOMMU groups (container), IOMMU check passes.
        fx.set_cmdline("intel_iommu=on iommu=pt");
        let r_pt = run_preflight(
            &fx.paths,
            PreflightOptions {
                comm_layer_off: true,
                include_pcs: false,
                pcs_warn_threshold: 0,
                min_iommu_kernel: MIN_IOMMU_PT_KERNEL,
            },
        );
        assert_eq!(r_pt.iommu_domain, HpIommuDomain::HpDomUnknown);
        assert_eq!(r_pt.iommu_verdict, HpIommuVerdict::HpIommuOk);
        assert!(r_pt.is_clean());
        assert!(r_pt.acquire_failure_hint().is_none());
    }
}
