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

mod report;
mod scan;
#[cfg(test)]
mod tests;
pub use self::scan::*;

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
