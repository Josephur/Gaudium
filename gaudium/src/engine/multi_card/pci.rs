//! PCI-address card selection and read-only sysfs discovery.
//!
//! Cards are ALWAYS selected by PCI BDF address (e.g. `01:00.0` or `<domain>:<bus>:<dev>.<fn>`),
//! never by `/dev/accel/accelN` index, because accel numbering can shift across driver
//! reloads. Discovery reads `/sys/class/accel` only and never opens a compute device node.

use crate::media::probe::{self, DramUsage, HwMediaProbe};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

/// Canonical PCI Bus:Device.Function address (`dddd:bb:dd.f`, lowercase hex).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PciAddr {
    pub domain: u16,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
}

impl PciAddr {
    /// Parses either `bb:dd.f` (domain defaults to `0000`) or `dddd:bb:dd.f`.
    // TODO(rusty-bends-overhaul): accepted PCI addresses always have device < 32 and function < 8.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        let (domain, rest) = match s.split(':').count() {
            2 => (0u16, s),
            3 => {
                let (dom, rest) = s
                    .split_once(':')
                    .ok_or_else(|| format!("invalid PCI address '{raw}'"))?;
                if dom.is_empty() || dom.len() > 4 {
                    return Err(format!("invalid PCI domain in '{raw}'"));
                }
                let d = u16::from_str_radix(dom, 16)
                    .map_err(|_| format!("invalid PCI domain in '{raw}'"))?;
                (d, rest)
            }
            _ => return Err(format!("invalid PCI address '{raw}': expected [dddd:]bb:dd.f")),
        };
        let (bus_str, dev_fn) = rest
            .split_once(':')
            .ok_or_else(|| format!("invalid PCI address '{raw}': missing bus:dev separator"))?;
        let (dev_str, fn_str) = dev_fn
            .split_once('.')
            .ok_or_else(|| format!("invalid PCI address '{raw}': missing dev.fn separator"))?;
        if bus_str.is_empty()
            || bus_str.len() > 2
            || dev_str.is_empty()
            || dev_str.len() > 2
            || fn_str.len() != 1
        {
            return Err(format!("invalid PCI address field width in '{raw}'"));
        }
        let bus =
            u8::from_str_radix(bus_str, 16).map_err(|_| format!("invalid PCI bus in '{raw}'"))?;
        let device = u8::from_str_radix(dev_str, 16)
            .map_err(|_| format!("invalid PCI device in '{raw}'"))?;
        let function = u8::from_str_radix(fn_str, 16)
            .map_err(|_| format!("invalid PCI function in '{raw}'"))?;
        if device >= 32 || function >= 8 {
            return Err(format!(
                "PCI address '{raw}' out of range (device={device:#x} >= 0x20 or fn={function} >= 8)"
            ));
        }
        Ok(Self { domain, bus, device, function })
    }

    /// Canonical `dddd:bb:dd.f` string expected by `hlthunk_open` and Linux sysfs.
    pub fn canonical(&self) -> String {
        format!(
            "{:04x}:{:02x}:{:02x}.{:x}",
            self.domain, self.bus, self.device, self.function
        )
    }

    /// Safe filename-friendly tag (e.g. `0000_19_00.0`) for per-card `GAUDI_LIVE_TAG`.
    pub fn file_tag(&self) -> String {
        format!(
            "{:04x}_{:02x}_{:02x}.{:x}",
            self.domain, self.bus, self.device, self.function
        )
    }
}

impl fmt::Display for PciAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04x}:{:02x}:{:02x}.{:x}",
            self.domain, self.bus, self.device, self.function
        )
    }
}

/// The variable that names the cards of every Direct model without a list of its own.
pub const CARDS_ENV: &str = "GAUDIUM_CARDS";

/// The cards named for a model: its own list, else that of [`CARDS_ENV`] unless it is blank. The one place
/// that says so, for what is loaded and what is checked before. `IG_PCI` is no such list: it tells which
/// cards a job was given, and only NemoChonk, which cannot start without a list, falls back to it.
// TODO(rusty-bends-overhaul): an own list always wins, and no list means the first card a process sees.
pub fn named_cards(own: Option<&str>) -> Option<String> {
    own.map(str::to_owned).or_else(|| std::env::var(CARDS_ENV).ok().filter(|list| !list.trim().is_empty()))
}

/// Parses a comma-separated list of PCI addresses, preserving caller stage order and rejecting
/// empty lists or duplicate cards.
// TODO(rusty-bends-overhaul): every returned PCI address is unique and non-empty.
pub fn parse_pci_list(spec: &str) -> Result<Vec<PciAddr>, String> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for part in spec.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let addr = PciAddr::parse(trimmed)?;
        if !seen.insert(addr.clone()) {
            return Err(format!("duplicate PCI card address '{addr}' in '{spec}'"));
        }
        out.push(addr);
    }
    if out.is_empty() {
        return Err("card PCI address list is empty".into());
    }
    Ok(out)
}

/// Non-exclusively discovered kernel/sysfs mapping for one Gaudi 2 card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardDeviceInfo {
    pub pci: PciAddr,
    /// Current Linux `accel` index (dynamic across driver reloads; never persisted as identity).
    pub accel_index: u32,
    /// HLS2 baseboard module ID (0..7) if reported by sysfs.
    pub module_id: Option<u8>,
    /// Compute device node (`/dev/accel/accelN`).
    pub compute_node: PathBuf,
    /// Non-exclusive control device node (`/dev/accel/accel_controlDN`).
    pub control_node: PathBuf,
}

impl CardDeviceInfo {
    /// Non-exclusive hardware info probe on this card's own control node (`accel_controlDN`).
    pub fn probe_hw(&self) -> Option<HwMediaProbe> {
        probe::probe_hw_media_at(&self.control_node)
    }

    /// Non-exclusive free-HBM probe on this card's own control node (`accel_controlDN`).
    pub fn dram_usage(&self) -> Option<DramUsage> {
        probe::dram_usage_at(&self.control_node)
    }

    /// Usable Direct-SCAL HBM budget for this specific card (total DRAM minus SCAL fixed pools).
    pub fn direct_hbm_limit(&self) -> Result<u64, String> {
        let dram = self
            .probe_hw()
            .map(|p| p.dram_size_bytes)
            .filter(|&b| b > 0)
            .ok_or_else(|| {
                format!(
                    "card {} (accel{}, {}): HBM size unknown (driver did not answer)",
                    self.pci,
                    self.accel_index,
                    self.control_node.display()
                )
            })?;
        Ok(crate::engine::direct_hbm::limit_of(dram))
    }
}

fn read_trimmed(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
}

fn pci_from_accel_entry(entry_path: &Path) -> Option<PciAddr> {
    // Prefer `device/pci_addr` exported by the habanalabs driver; fall back to the resolved
    // `device` symlink's leaf directory name (`<domain>:<bus>:<dev>.<fn>`).
    let dev = entry_path.join("device");
    if let Some(raw) = read_trimmed(&dev.join("pci_addr")) {
        if let Ok(addr) = PciAddr::parse(&raw) {
            return Some(addr);
        }
    }
    let resolved = fs::canonicalize(&dev).ok()?;
    let leaf = resolved.file_name()?.to_str()?;
    PciAddr::parse(leaf).ok()
}

/// Discovers all Gaudi accel devices under `sysfs_accel_root` (normally `/sys/class/accel`)
/// without opening any `/dev/accel/*` compute node.
pub fn discover_accel_cards_in(
    sysfs_accel_root: &Path,
    dev_accel_root: &Path,
) -> Result<BTreeMap<PciAddr, CardDeviceInfo>, String> {
    let entries = fs::read_dir(sysfs_accel_root).map_err(|e| {
        format!(
            "cannot read accel sysfs directory {}: {e}",
            sysfs_accel_root.display()
        )
    })?;
    let mut found = BTreeMap::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("read accel sysfs entry: {e}"))?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else { continue };
        let Some(idx_str) = name_str.strip_prefix("accel") else { continue };
        // Skip `accel_controlDN` entries (their suffix starts with `_controlD`).
        if !idx_str.bytes().all(|b| b.is_ascii_digit()) || idx_str.is_empty() {
            continue;
        }
        let Ok(accel_index) = idx_str.parse::<u32>() else { continue };
        let path = entry.path();
        let Some(pci) = pci_from_accel_entry(&path) else { continue };
        let module_id = read_trimmed(&path.join("device").join("module_id"))
            .and_then(|s| s.parse::<u8>().ok());
        let info = CardDeviceInfo {
            pci: pci.clone(),
            accel_index,
            module_id,
            compute_node: dev_accel_root.join(format!("accel{accel_index}")),
            control_node: dev_accel_root.join(format!("accel_controlD{accel_index}")),
        };
        if found.insert(pci.clone(), info).is_some() {
            return Err(format!("duplicate PCI address {pci} in {}", sysfs_accel_root.display()));
        }
    }
    Ok(found)
}

/// Discovers all visible accel cards on the live host (`/sys/class/accel`).
pub fn discover_accel_cards() -> Result<BTreeMap<PciAddr, CardDeviceInfo>, String> {
    discover_accel_cards_in(Path::new("/sys/class/accel"), Path::new("/dev/accel"))
}

/// Resolves an ordered list of requested PCI addresses against discovered cards, preserving
/// stage order and refusing if any requested PCI address is absent or duplicated.
// TODO(rusty-bends-overhaul): output length equals requested length, with distinct cards in exact requested order.
pub fn resolve_pci_cards_in(
    requested: &[PciAddr],
    discovered: &BTreeMap<PciAddr, CardDeviceInfo>,
) -> Result<Vec<CardDeviceInfo>, String> {
    if requested.is_empty() {
        return Err("at least one card PCI address is required".into());
    }
    let mut seen = BTreeSet::new();
    let mut resolved = Vec::with_capacity(requested.len());
    for addr in requested {
        if !seen.insert(addr) {
            return Err(format!("duplicate requested PCI card address {addr}"));
        }
        let Some(info) = discovered.get(addr) else {
            let avail: Vec<String> = discovered.keys().map(ToString::to_string).collect();
            return Err(format!(
                "requested PCI card {addr} not found (discovered: [{}])",
                avail.join(", ")
            ));
        };
        resolved.push(info.clone());
    }
    Ok(resolved)
}

/// Resolves requested PCI addresses on the live host.
pub fn resolve_pci_cards(requested: &[PciAddr]) -> Result<Vec<CardDeviceInfo>, String> {
    let discovered = discover_accel_cards()?;
    resolve_pci_cards_in(requested, &discovered)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bdf(dom: u16, bus: u8, dev: u8, func: u8) -> String {
        format!("{dom:04x}:{bus:02x}:{dev:02x}.{func}")
    }

    #[test]
    fn pci_parse_normalizes_short_and_full_forms_and_rejects_bad_input() {
        assert_eq!(PciAddr::parse("01:00.0").unwrap().canonical(), bdf(0, 1, 0, 0));
        assert_eq!(
            PciAddr::parse(&bdf(0, 0x1a, 0, 0).to_ascii_uppercase())
                .unwrap()
                .canonical(),
            bdf(0, 0x1a, 0, 0)
        );
        assert_eq!(
            PciAddr::parse(&bdf(0, 2, 0, 0)).unwrap().file_tag(),
            "0000_02_00.0"
        );
        assert_eq!(
            PciAddr::parse(&bdf(1, 0xcd, 0x1f, 7)).unwrap().canonical(),
            bdf(1, 0xcd, 0x1f, 7)
        );
        for bad in ["", "accel0", "01:00", "01:20.0", "01:00.8", "10000:01:00.0", "gg:00.0"] {
            assert!(PciAddr::parse(bad).is_err(), "should reject '{bad}'");
        }
    }

    #[test]
    fn pci_list_preserves_order_and_rejects_duplicates() {
        let list = format!("01:00.0, 02:00.0, {}, 04:00.0", bdf(0, 3, 0, 0));
        let cards = parse_pci_list(&list).unwrap();
        let names: Vec<String> = cards.iter().map(ToString::to_string).collect();
        assert_eq!(
            names,
            vec![bdf(0, 1, 0, 0), bdf(0, 2, 0, 0), bdf(0, 3, 0, 0), bdf(0, 4, 0, 0)]
        );
        let dup = format!("03:00.0,{}", bdf(0, 3, 0, 0));
        assert!(parse_pci_list(&dup).is_err());
        assert!(parse_pci_list(" , ").is_err());
    }

    #[test]
    fn fake_sysfs_discovery_maps_pci_to_dynamic_accel_and_module_id() {
        let root = std::env::temp_dir().join(format!("gaudium-pci-sysfs-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let sys_accel = root.join("sys_accel");
        let dev_accel = root.join("dev_accel");
        fs::create_dir_all(&sys_accel).unwrap();
        fs::create_dir_all(&dev_accel).unwrap();

        let p_a = bdf(0, 1, 0, 0);
        let p_b = bdf(0, 2, 0, 0);
        let p_miss = bdf(0, 9, 0, 0);
        // Simulate shifted accel indices: accel5 -> bus 01 (m2), accel2 -> bus 02 (m0).
        for (idx, pci, module) in [(5, &p_a, "2"), (2, &p_b, "0")] {
            let d = sys_accel.join(format!("accel{idx}")).join("device");
            fs::create_dir_all(&d).unwrap();
            fs::write(d.join("pci_addr"), format!("{pci}\n")).unwrap();
            fs::write(d.join("module_id"), format!("{module}\n")).unwrap();
        }
        // Control nodes must be ignored as compute entries.
        fs::create_dir_all(sys_accel.join("accel_controlD2")).unwrap();

        let map = discover_accel_cards_in(&sys_accel, &dev_accel).unwrap();
        assert_eq!(map.len(), 2);

        let want = parse_pci_list("02:00.0,01:00.0").unwrap();
        let resolved = resolve_pci_cards_in(&want, &map).unwrap();
        assert_eq!(resolved[0].accel_index, 2);
        assert_eq!(resolved[0].module_id, Some(0));
        assert_eq!(resolved[0].control_node, dev_accel.join("accel_controlD2"));
        assert_eq!(resolved[1].accel_index, 5);
        assert_eq!(resolved[1].module_id, Some(2));
        assert_eq!(resolved[1].control_node, dev_accel.join("accel_controlD5"));

        // Missing PCI address is refused with discovered list.
        let missing = parse_pci_list("02:00.0,09:00.0").unwrap();
        let err = resolve_pci_cards_in(&missing, &map).unwrap_err();
        assert!(err.contains(&p_miss) && err.contains(&p_a), "{err}");

        let _ = fs::remove_dir_all(&root);
    }
}
