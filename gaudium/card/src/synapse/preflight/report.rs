//! What a preflight report says: whether it blocks the open, its warnings, and the text of the doctor.
use super::*;

fn blocks_detail(blocks: &Result<HpFreeBlocks, String>, page_bytes: u64) -> String {
    match blocks {
        Ok(b) => format!(
            "{} ({} KiB pages, order {} and up, zone Normal, at this moment)",
            b.nodes.iter().map(|(node, n)| format!("node {node} has {n}")).collect::<Vec<_>>().join(", "),
            page_bytes / 1024,
            b.order
        ),
        Err(why) => format!("not known: {why}"),
    }
}

const NO_BLOCK: &str = "the kernel lists no free 2 MiB block of host memory in zone Normal. The driver takes one each time \
     the card opens, for its command buffer pool, and if it gets none the open fails with \"Cannot allocate memory\" (-12), \
     however much memory is free in smaller pieces. This is a snapshot: the open can still succeed, as the kernel may make \
     a block free or take one from a lower zone, and the engines try an open again a few times. It says nothing of the \
     card's HBM (see docs/host-tuning.md)";

/// What the log says of the free blocks ahead of an open.
pub(super) fn open_notice(paths: &PreflightPaths) -> Vec<String> {
    let blocks = scan_free_blocks(&paths.proc_root, paths.page_bytes);
    let mut lines = vec![format!("free host blocks of 2 MiB or more before the card opens: {}", blocks_detail(&blocks, paths.page_bytes))];
    if hp_blocks_warns(blocks_verdict(&blocks)) {
        lines.push(format!("WARNING: {NO_BLOCK}"));
    }
    lines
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
            "the Gaudi 2 device cannot be opened: wedged uninterruptible D-state process(es) hold \
             /dev/accel/accel*: {detail}. Opening the card concurrently hangs or crashes both \
             processes. Wait for habanalabs kernel teardown to finish or reboot the host if the \
             process remains wedged (avoid SIGKILL / kill -9 / docker rm -f on active card holders; \
             stop with SIGTERM instead)"
        )
    }

    /// Non-blocking warning lines for the report.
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
                    "no /dev/infiniband/uverbs* devices found"
                        .to_string()
                }
                HpUverbsVerdict::HpUverbsInaccessible => format!(
                    "/dev/infiniband/uverbs* devices exist ({}) but none are readable+writable by \
                     this process",
                    self.uverbs.inaccessible.join(", ")
                ),
                HpUverbsVerdict::HpUverbsOk | HpUverbsVerdict::HpUverbsNotNeeded => unreachable!(),
            };
            lines.push(format!(
                "RDMA uverbs check: {detail}. A model on several cards that exchange over their network \
                 links needs them: expose /dev/infiniband with read/write access (or load \
                 habanalabs_ib + ib_uverbs). One card does not: put --no-comm-layer before --doctor \
                 to leave this check out"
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
                 (max={}, ports: {}). Inspect cabling/transceivers. One card does not need the links: \
                 put --no-comm-layer before --doctor to leave this check out",
                self.pcs_warn_threshold,
                self.pcs_max_toggles,
                flapping.join(", ")
            ));
        }
        if hp_blocks_warns(self.blocks_verdict) {
            lines.push(NO_BLOCK.to_string());
        }
        lines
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
                "left out by --no-comm-layer ({} device(s) present)",
                self.uverbs.devices.len()
            ),
            HpUverbsVerdict::HpUverbsOk => format!(
                "{}/{} accessible ({})",
                self.uverbs.accessible.len(),
                self.uverbs.devices.len(),
                self.uverbs.accessible.join(", ")
            ),
            HpUverbsVerdict::HpUverbsMissing => {
                "none found in /dev/infiniband".to_string()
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
            HpPcsVerdict::HpPcsSkipped => "left out by --no-comm-layer".to_string(),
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

        // 5. Contiguous host memory for the open
        let blocks_tag = match self.blocks_verdict {
            HpBlocksVerdict::HpBlocksFree => "PASS",
            HpBlocksVerdict::HpBlocksNone => "WARN",
            HpBlocksVerdict::HpBlocksUnknown => "INFO",
        };
        out.push_str(&format!(
            "  [{blocks_tag}] free host blocks of 2 MiB or more: {}\n",
            blocks_detail(&self.free_blocks, self.page_bytes)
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
