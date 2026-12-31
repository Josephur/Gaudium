//! Tests of the preflight report on made-up hosts.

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
                page_bytes: 4096,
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
fn proc_version_is_the_fallback_and_an_unreadable_process_is_skipped() {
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
}

/// Two nodes as `/proc/buddyinfo` lists them, the lower zones with large blocks as in a failed open.
fn buddyinfo(node0: &str, node1: &str) -> String {
    format!(
        "Node 0, zone      DMA      1      1      1      1      1      1      1      1      0      1      2 \n\
         Node 0, zone    DMA32   1722   1546    614    495     90     50     25      9     38    131     22 \n\
         Node 0, zone   Normal {node0} \n\
         Node 1, zone   Normal {node1} \n"
    )
}

const NO_LARGE: &str = "46600 43392 29411 28324 18105 12228 6690 3147 380 0 0";

fn free_blocks(name: &str, page_bytes: u64, buddy: Option<&str>, status: Option<&str>) -> (Result<FreeBlocks, String>, Vec<String>, PreflightReport) {
    let mut fx = Fixture::new(name);
    fx.paths.page_bytes = page_bytes;
    fs::create_dir_all(fx.paths.proc_root.join("self")).unwrap();
    for (file, text) in [("buddyinfo", buddy), ("self/status", status)] {
        if let Some(text) = text {
            fs::write(fx.paths.proc_root.join(file), text).unwrap();
        }
    }
    let report = run_preflight(&fx.paths, PreflightOptions::doctor(false));
    (scan_free_blocks(&fx.paths.proc_root, page_bytes), open_notice(&fx.paths), report)
}

#[test]
fn free_blocks_count_from_two_mib_up_on_the_allowed_nodes() {
    let large = "9 9 9 9 9 9 9 9 9 3 4";
    for (name, list, node1, nodes) in [
        ("both", "Mems_allowed_list:\t0-1\n", large, vec![(0, 0), (1, 7)]),
        ("only_4_mib", "Mems_allowed_list:\t0,1\n", "0 0 0 0 0 0 0 0 0 0 1", vec![(0, 0), (1, 1)]),
        ("other_node", "Mems_allowed_list:\t0\n", large, vec![(0, 0)]),
        ("none", "Mems_allowed_list:\t0-1\n", NO_LARGE, vec![(0, 0), (1, 0)]),
        // a kernel without cpusets
        ("every_node", "Name:\tgaudium\n", large, vec![(0, 0), (1, 7)]),
    ] {
        let warns = nodes.iter().all(|(_, n)| *n == 0);
        let (blocks, notice, report) = free_blocks(name, 4096, Some(&buddyinfo(NO_LARGE, node1)), Some(list));
        assert_eq!(blocks, Ok(FreeBlocks { page_bytes: 4096, order: 9, nodes }), "{name}");
        assert_eq!(notice.len(), 1 + usize::from(warns), "{name}: {notice:?}");
        assert!(notice[0].contains("node 0 has 0"), "{name}: {notice:?}");
        // it warns, and never blocks an open
        assert_eq!(report.overall, if warns { HpOverall::HpWarn } else { HpOverall::HpPass }, "{name}");
        assert!(!report.blocks_open());
        assert_eq!(report.warning_lines().len(), usize::from(warns), "{name}");
        let tag = if warns { "[WARN]" } else { "[PASS]" };
        let text = report.format_doctor(&HostTuningSnapshot::default());
        assert!(text.contains(&format!("{tag} free host blocks of 2 MiB or more: node 0 has 0")), "{name}: {text}");
    }
}

#[test]
fn free_blocks_follow_the_page_size() {
    let counts = "1 2 4 8 16 32 64 128 256 512 1024";
    let one_node = format!("Node 0, zone   Normal {counts}\n");
    for (page, order, free) in [(4096, 9, 1536), (16 << 10, 7, 1920), (64 << 10, 5, 2016), (2 << 20, 0, 2047), (4 << 20, 0, 2047)] {
        let (blocks, ..) = free_blocks("page", page, Some(&one_node), Some("Mems_allowed_list:\t0\n"));
        assert_eq!(blocks, Ok(FreeBlocks { page_bytes: page, order, nodes: vec![(0, free)] }));
    }
}

#[test]
fn free_blocks_that_are_not_known_do_not_warn() {
    let (good, all) = (buddyinfo(NO_LARGE, NO_LARGE), "Mems_allowed_list:\t0-1\n");
    let short = buddyinfo(NO_LARGE, "1 2 3 4 5 6 7 8 9");
    let word = buddyinfo(NO_LARGE, "1 2 3 4 5 6 7 8 9 x 1");
    for (name, page, buddy, status) in [
        ("no_buddyinfo", 4096, None, Some(all)),
        ("no_status", 4096, Some(good.as_str()), None),
        ("empty", 4096, Some(""), Some(all)),
        ("no_normal", 4096, Some("Node 0, zone    DMA32 1 1 1 1 1 1 1 1 1 1 1\n"), Some(all)),
        ("no_such_node", 4096, Some(&good), Some("Mems_allowed_list:\t7\n")),
        ("bad_list", 4096, Some(&good), Some("Mems_allowed_list:\t0-\n")),
        ("short", 4096, Some(&short), Some(all)),
        ("word", 4096, Some(&word), Some(all)),
        ("text", 4096, Some("nothing\n"), Some(all)),
        ("page_0", 0, Some(&good), Some(all)),
        ("page_odd", 5000, Some(&good), Some(all)),
    ] {
        let (blocks, notice, report) = free_blocks(name, page, buddy, status);
        assert!(blocks.is_err(), "{name}: {blocks:?}");
        assert!(notice.len() == 1 && notice[0].contains("not known: "), "{name}: {notice:?}");
        assert!(report.is_clean(), "{name}");
        assert!(report.format_doctor(&HostTuningSnapshot::default()).contains("[INFO] free host blocks of 2 MiB or more: not known"));
    }
}
