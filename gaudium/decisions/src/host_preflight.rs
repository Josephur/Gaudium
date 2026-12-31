//! Whether the host is ready before the card is opened.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HpIommuDomain {
    HpDomIdentity,
    HpDomTranslated,
    HpDomUnknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HpIommuVerdict {
    HpIommuOk,
    HpIommuWarnTranslated,
    HpIommuWarnMissingPt,
}

/// True when kernel version (major, minor) is at least (req_major, req_minor).
#[inline]
pub(crate) fn hp_version_ge(major: u64, minor: u64, req_major: u64, req_minor: u64) -> bool {
    ((((req_major) < (major))) || (((((major) == (req_major))) && (((req_minor) <= (minor))))))
}

#[inline]
pub(crate) fn hp_iommu_check_if(ge: bool, domain: HpIommuDomain, cmdline_pt: bool) -> HpIommuVerdict {
    match ge {
        false => HpIommuVerdict::HpIommuOk,
        true => match domain {
        HpIommuDomain::HpDomTranslated => HpIommuVerdict::HpIommuWarnTranslated,
        HpIommuDomain::HpDomIdentity => HpIommuVerdict::HpIommuOk,
        HpIommuDomain::HpDomUnknown => match cmdline_pt {
        true => HpIommuVerdict::HpIommuOk,
        false => HpIommuVerdict::HpIommuWarnMissingPt,
    },
    },
    }
}

/// Assess IOMMU passthrough readiness for kernel (major, minor) against required version
/// (req_major, req_minor), whether `/proc/cmdline` enables passthrough (`iommu=pt`), and the
/// observed sysfs IOMMU domain type.
#[inline]
pub fn hp_iommu_check(major: u64, minor: u64, req_major: u64, req_minor: u64, cmdline_pt: bool, domain: HpIommuDomain) -> HpIommuVerdict {
    hp_iommu_check_if(hp_version_ge(major, minor, req_major, req_minor), domain, cmdline_pt)
}

#[inline]
pub fn hp_iommu_warns(v: HpIommuVerdict) -> bool {
    match v {
        HpIommuVerdict::HpIommuOk => false,
        HpIommuVerdict::HpIommuWarnTranslated => true,
        HpIommuVerdict::HpIommuWarnMissingPt => true,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HpAccelVerdict {
    HpAccelClear,
    HpAccelBusy,
    HpAccelWedgedDState,
}

/// Decide whether opening `/dev/accel/accel*` may proceed given the number of other processes
/// currently holding a compute accel fd in uninterruptible D state vs any other live state.
#[inline]
pub fn hp_accel_admit(d_state_holders: u64, active_holders: u64) -> HpAccelVerdict {
    match d_state_holders {
        0_u64 => match active_holders {
        0_u64 => HpAccelVerdict::HpAccelClear,
        1_u64..=u64::MAX => HpAccelVerdict::HpAccelBusy,
    },
        1_u64..=u64::MAX => HpAccelVerdict::HpAccelWedgedDState,
    }
}

#[inline]
pub fn hp_accel_blocks(v: HpAccelVerdict) -> bool {
    match v {
        HpAccelVerdict::HpAccelWedgedDState => true,
        _ => false,
    }
}

#[inline]
pub fn hp_accel_warns(v: HpAccelVerdict) -> bool {
    match v {
        HpAccelVerdict::HpAccelBusy => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HpUverbsVerdict {
    HpUverbsNotNeeded,
    HpUverbsOk,
    HpUverbsMissing,
    HpUverbsInaccessible,
}

/// Assess `/dev/infiniband/uverbs*` availability given whether `--no-comm-layer` is active, how many
/// uverbs device nodes exist, and how many are readable and writable by this process.
#[inline]
pub fn hp_uverbs_check(comm_layer_off: bool, present: u64, accessible: u64) -> HpUverbsVerdict {
    match comm_layer_off {
        true => HpUverbsVerdict::HpUverbsNotNeeded,
        false => match present {
        0_u64 => HpUverbsVerdict::HpUverbsMissing,
        1_u64..=u64::MAX => match accessible {
        0_u64 => HpUverbsVerdict::HpUverbsInaccessible,
        1_u64..=u64::MAX => HpUverbsVerdict::HpUverbsOk,
    },
    },
    }
}

#[inline]
pub fn hp_uverbs_needs_attention(v: HpUverbsVerdict) -> bool {
    match v {
        HpUverbsVerdict::HpUverbsMissing => true,
        HpUverbsVerdict::HpUverbsInaccessible => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HpPcsVerdict {
    HpPcsSkipped,
    HpPcsNoPorts,
    HpPcsStable,
    HpPcsFlapping,
}

#[inline]
pub(crate) fn hp_pcs_threshold(over: bool) -> HpPcsVerdict {
    match over {
        true => HpPcsVerdict::HpPcsFlapping,
        false => HpPcsVerdict::HpPcsStable,
    }
}

/// Assess NIC PCS link stability from the number of inspected `hbl_*` ports, the maximum
/// `pcs_link_toggles` counter observed across them, and the caller's warning threshold.
#[inline]
pub fn hp_pcs_check(comm_layer_off: bool, ports_inspected: u64, max_toggles: u64, warn_threshold: u64) -> HpPcsVerdict {
    match comm_layer_off {
        true => HpPcsVerdict::HpPcsSkipped,
        false => match ports_inspected {
        0_u64 => HpPcsVerdict::HpPcsNoPorts,
        1_u64..=u64::MAX => hp_pcs_threshold(((warn_threshold) < (max_toggles))),
    },
    }
}

#[inline]
pub fn hp_pcs_warns(v: HpPcsVerdict) -> bool {
    match v {
        HpPcsVerdict::HpPcsFlapping => true,
        _ => false,
    }
}

/// What the driver allocates in one piece of host memory each time the card opens: its internal command buffer pool.
pub const HP_OPEN_BLOCK_BYTES: u64 = 2 << 20;

/// The first order of the kernel's free lists whose blocks hold [`HP_OPEN_BLOCK_BYTES`], for pages of `page_bytes`.
/// None if that is no page size.
#[inline]
pub fn hp_open_block_order(page_bytes: u64) -> Option<u32> {
    page_bytes.is_power_of_two().then(|| HP_OPEN_BLOCK_BYTES.div_ceil(page_bytes).trailing_zeros())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HpBlocksVerdict {
    HpBlocksFree,
    HpBlocksNone,
    HpBlocksUnknown,
}

/// Assess the free blocks that are large enough for an open, over all nodes it may take them from. None: not known.
#[inline]
pub fn hp_blocks_check(free: Option<u64>) -> HpBlocksVerdict {
    match free {
        None => HpBlocksVerdict::HpBlocksUnknown,
        Some(0) => HpBlocksVerdict::HpBlocksNone,
        Some(_) => HpBlocksVerdict::HpBlocksFree,
    }
}

/// Only a warning: the kernel may still make a block free when the driver asks for it.
#[inline]
pub fn hp_blocks_warns(v: HpBlocksVerdict) -> bool {
    v == HpBlocksVerdict::HpBlocksNone
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HpOverall {
    HpPass,
    HpWarn,
    HpBlock,
}

#[inline]
pub(crate) fn hp_overall_if(block: bool, warn: bool) -> HpOverall {
    match block {
        true => HpOverall::HpBlock,
        false => match warn {
        true => HpOverall::HpWarn,
        false => HpOverall::HpPass,
    },
    }
}

#[inline]
pub fn hp_overall(accel: HpAccelVerdict, iommu: HpIommuVerdict, uverbs: HpUverbsVerdict, pcs: HpPcsVerdict, blocks: HpBlocksVerdict) -> HpOverall {
    let warn = hp_accel_warns(accel)
        || hp_iommu_warns(iommu)
        || hp_uverbs_needs_attention(uverbs)
        || hp_pcs_warns(pcs)
        || hp_blocks_warns(blocks);
    hp_overall_if(hp_accel_blocks(accel), warn)
}

#[inline]
pub fn hp_overall_blocks(o: HpOverall) -> bool {
    match o {
        HpOverall::HpBlock => true,
        _ => false,
    }
}

#[inline]
pub fn hp_overall_passes(o: HpOverall) -> bool {
    match o {
        HpOverall::HpPass => true,
        _ => false,
    }
}
