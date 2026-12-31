//! Whether the host is ready before the card is opened, and what the kernel lists of its free blocks of memory.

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
    let whole = page_bytes >= HP_OPEN_BLOCK_BYTES || page_bytes.is_power_of_two();
    whole.then(|| HP_OPEN_BLOCK_BYTES.div_ceil(page_bytes).trailing_zeros())
}

/// The free blocks of host memory that are large enough for the driver's part of an open, as the kernel listed them a
/// moment ago. They promise nothing of an open: the kernel can free a block in time, and another process can take one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HpFreeBlocks {
    /// The smallest order counted.
    pub order: u32,
    /// Each memory node the process may use, with its count in zone Normal.
    pub nodes: Vec<(u64, u64)>,
}

/// Why the free blocks are not known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HpBlocksUnknown {
    PageSize,
    Status,
    Lists,
    NoZone,
}

/// Reads the free blocks from the texts of `/proc/self/status` and `/proc/buddyinfo`, for pages of `page_bytes`.
///
/// Only zone Normal counts. The driver's allocation prefers it, and the kernel keeps a reserve of the lower zones back:
/// in a failed open DMA32 still listed 153 blocks of 2 MiB or more, and DMA always lists some. Proved in
/// `gaudium/rattle/rt/src/hostmem/free_blocks.rt`, which also names what is not.
// TODO(proof #1217): every allowed Normal line counts with the sum of its own counts from `order` up.
pub fn hp_free_blocks(status: &[u8], lists: &[u8], page_bytes: u64) -> Result<HpFreeBlocks, HpBlocksUnknown> {
    #[cfg(feature = "rattle")]
    return crate::with_rattle::hp_free_blocks(status, lists, page_bytes);
    #[cfg(not(feature = "rattle"))]
    hp_free_blocks_in_rust(status, lists, page_bytes)
}

/// `hp_free_blocks` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
pub fn hp_free_blocks_in_rust(status: &[u8], lists: &[u8], page_bytes: u64) -> Result<HpFreeBlocks, HpBlocksUnknown> {
    let order = hp_open_block_order(page_bytes).ok_or(HpBlocksUnknown::PageSize)?;
    let allowed = allowed_nodes(status).ok_or(HpBlocksUnknown::Status)?;
    let mut nodes = Vec::new();
    for line in lists.split_inclusive(|&b| b == b'\n') {
        let line = line.strip_suffix(b"\n").unwrap_or(line);
        nodes.extend(normal_line(line, allowed.as_deref(), order).ok_or(HpBlocksUnknown::Lists)?);
    }
    if nodes.is_empty() {
        return Err(HpBlocksUnknown::NoZone);
    }
    Ok(HpFreeBlocks { order, nodes })
}

fn words(text: &[u8]) -> impl Iterator<Item = &[u8]> {
    text.split(|b| matches!(b, b' ' | b'\t')).filter(|w| !w.is_empty())
}

fn number(text: &[u8]) -> Option<u64> {
    std::str::from_utf8(text).ok()?.parse().ok()
}

/// The memory nodes in `/proc/self/status`, like `0-1,3`, as ranges. None: not understood. `Some(None)`: no such line, as
/// a kernel without cpusets writes it, which allows every node.
#[allow(clippy::type_complexity)]
fn allowed_nodes(status: &[u8]) -> Option<Option<Vec<(u64, u64)>>> {
    let Some(list) = status.split(|&b| b == b'\n').find_map(|l| l.strip_prefix(b"Mems_allowed_list:")) else {
        return Some(None);
    };
    let mut names = words(list);
    let list = names.next()?;
    if names.next().is_some() {
        return None;
    }
    let range = |part: &[u8]| match part.iter().position(|&b| b == b'-') {
        Some(dash) => Some((number(&part[..dash])?, number(&part[dash + 1..])?)),
        None => number(part).map(|n| (n, n)),
    };
    list.split(|&b| b == b',').map(range).collect::<Option<Vec<_>>>().map(Some)
}

/// A line like `Node 0, zone   Normal  255871 173213`, with the free blocks of each order from 0. None: not understood.
/// `Some(None)`: it does not count.
#[allow(clippy::type_complexity)]
fn normal_line(line: &[u8], allowed: Option<&[(u64, u64)]>, order: u32) -> Option<Option<(u64, u64)>> {
    let mut rest = words(line);
    if !line.starts_with(b"Node") || rest.next() != Some(b"Node") {
        return None;
    }
    let node = number(rest.next()?.strip_suffix(b",")?)?;
    if rest.next() != Some(b"zone") {
        return None;
    }
    let normal = rest.next()? == b"Normal";
    if !normal || allowed.is_some_and(|a| !a.iter().any(|&(first, last)| first <= node && node <= last)) {
        return Some(None);
    }
    let counts = rest.map(number).collect::<Option<Vec<_>>>()?;
    let large = counts.get(order as usize..).filter(|c| !c.is_empty())?;
    Some(Some((node, large.iter().fold(0, |sum, &n| n.saturating_add(sum)))))
}

impl HpFreeBlocks {
    /// The free blocks of all nodes together.
    pub fn total(&self) -> u64 {
        #[cfg(feature = "rattle")]
        return crate::with_rattle::hp_blocks_total(&self.nodes);
        #[cfg(not(feature = "rattle"))]
        hp_blocks_total_in_rust(&self.nodes)
    }
}

/// [`HpFreeBlocks::total`] in Rust alone.
pub fn hp_blocks_total_in_rust(nodes: &[(u64, u64)]) -> u64 {
    nodes.iter().fold(0, |sum, &(_, n)| n.saturating_add(sum))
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
    #[cfg(feature = "rattle")]
    return crate::with_rattle::hp_blocks_check(free);
    #[cfg(not(feature = "rattle"))]
    hp_blocks_check_in_rust(free)
}

/// `hp_blocks_check` in Rust alone.
#[inline]
pub fn hp_blocks_check_in_rust(free: Option<u64>) -> HpBlocksVerdict {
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

/// The checks together: `block` and `warn` are what the others say. The free blocks can warn, and never block.
#[inline]
pub fn hp_overall_of(block: bool, warn: bool, blocks: HpBlocksVerdict) -> HpOverall {
    #[cfg(feature = "rattle")]
    return crate::with_rattle::hp_overall_of(block, warn, blocks);
    #[cfg(not(feature = "rattle"))]
    hp_overall_of_in_rust(block, warn, blocks)
}

/// `hp_overall_of` in Rust alone.
#[inline]
pub fn hp_overall_of_in_rust(block: bool, warn: bool, blocks: HpBlocksVerdict) -> HpOverall {
    match block {
        true => HpOverall::HpBlock,
        false if warn || hp_blocks_warns(blocks) => HpOverall::HpWarn,
        false => HpOverall::HpPass,
    }
}

#[inline]
pub fn hp_overall(accel: HpAccelVerdict, iommu: HpIommuVerdict, uverbs: HpUverbsVerdict, pcs: HpPcsVerdict, blocks: HpBlocksVerdict) -> HpOverall {
    let warn = hp_accel_warns(accel)
        || hp_iommu_warns(iommu)
        || hp_uverbs_needs_attention(uverbs)
        || hp_pcs_warns(pcs);
    hp_overall_of(hp_accel_blocks(accel), warn, blocks)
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
