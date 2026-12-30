//! The activations of a dense or expert block kept in SRAM, where they fit.
//!
//! Transient FFN views. The ordinary scratch layout stays intact for HBM fallback.
use super::weights::SpanSlice;
use super::wide::{V2WidePlan, EXPERT_SRAM_ARENA_BYTES};
use crate::engine::nemochonk::cards::stage_loader::StageFormats;
use g2cf_exec::arena::{Arena, Span, CACHE_LINE, SCAL_BARRIER_BYTES, SRAM_BYTES};
#[cfg(test)]
use g2cf_exec::packets::dag::{Node, Operation};
use std::collections::BTreeMap;

const ENV: &str = "GAUDIUM_NEMO_MOE_SRAM";

// TODO(rusty-bends-overhaul): reject every nonliteral value before opening a card.
pub(crate) fn from_env() -> Result<bool, String> {
    parse(std::env::var_os(ENV).as_deref())
}

/// The setting for a stage with weights in `formats`. Lossless weights unpack into the same SRAM.
// TODO(rusty-bends-overhaul): never give SRAM that lossless weights unpack into to an activation.
pub(crate) fn for_formats(formats: &StageFormats) -> Result<bool, String> {
    let on = from_env()?;
    if on && (formats.lbf16_head || formats.lbf16_trunk) {
        return Err(format!("{ENV}=1 excludes lossless BF16 weights, which unpack into the same SRAM"));
    }
    Ok(on)
}

fn parse(value: Option<&std::ffi::OsStr>) -> Result<bool, String> {
    match value {
        None => Ok(false),
        Some(s) if s == "0" => Ok(false),
        Some(s) if s == "1" => Ok(true),
        _ => Err(format!("{ENV} must be 0 or 1")),
    }
}

// TODO(rusty-bends-overhaul): all activation windows descend from the transient arena below SCAL.
pub(crate) fn arena(enabled: bool, candidate: Option<Span>) -> Result<Option<Span>, String> {
    if !enabled {
        return Ok(None);
    }
    let usable = Arena::sram(SRAM_BYTES - SCAL_BARRIER_BYTES).map_err(|e| e.to_string())?;
    candidate
        .filter(|sp| {
            usable.backing().contains(*sp)
                && sp.address().is_multiple_of(CACHE_LINE)
                && sp.bytes() == EXPERT_SRAM_ARENA_BYTES
        })
        .map(Some)
        .ok_or_else(|| format!("{ENV} requires the aligned transient SRAM arena"))
}

pub(crate) const EXTRA: u64 = SRAM_BYTES - EXPERT_SRAM_ARENA_BYTES;

// TODO(rusty-bends-overhaul): never claim the top two MiB when SCAL owns its barrier or any
// other allocation follows the transient arena.
pub(crate) fn can_extend(capacity: u64, remaining: u64) -> bool {
    capacity == SRAM_BYTES && remaining == EXTRA
}

// The stock panel walk accepts SRAM for A at these heights. B and C stay in HBM.
// TODO(rusty-bends-overhaul): never pass an SRAM operand to a packed long or 768-row product.
pub(crate) fn panel(
    space: Option<Span>,
    rows: u32,
    scratch: Span,
    a: SpanSlice,
) -> Result<Span, String> {
    match space {
        Some(sp) if matches!(rows, 256 | 512 | 1024) => {
            sp.subspan(0, a.bytes).map_err(|e| e.to_string())
        }
        _ => a.bind(scratch),
    }
}

// The DSA suffix is already excluded. Keep every bank rotation possible before placement.
// Each split rewrites a complete equal-size view after its previous MME and combine readers.
// TODO(rusty-bends-overhaul): only unused bank capacity can host disjoint, whole FP8 split views.
pub(crate) fn joined(
    prefix: Span,
    plans: &[V2WidePlan],
    extra: Option<Span>,
) -> Result<(Span, BTreeMap<(usize, u64), Span>), String> {
    let mut used = 0;
    if let Some(tail) = extra {
        let full = Arena::sram(SRAM_BYTES)
            .map_err(|e| e.to_string())?
            .backing();
        if full.subspan(EXPERT_SRAM_ARENA_BYTES, EXTRA).ok() != Some(tail) || prefix.overlaps(tail)
        {
            return Err("invalid extra V2 SRAM span".into());
        }
    }
    let primary = plans
        .iter()
        .map(|p| p.bank_bytes)
        .max()
        .ok_or("missing V2 banks")?
        .next_multiple_of(256);
    let remaining = prefix
        .bytes()
        .checked_sub(primary)
        .ok_or("short primary bank")?;
    let mut second = 256;
    let mut demand = BTreeMap::new();
    for plan in plans {
        let bank = plan.bank_bytes.next_multiple_of(256);
        if bank <= remaining {
            second = second.max(bank);
        }
        for (operand, width) in [plan.d_lat, plan.d_exp_live].into_iter().enumerate() {
            let bytes = 2 * u64::from(plan.m_total()) * u64::from(width);
            *demand.entry((operand, bytes)).or_insert(0u64) += bytes;
        }
    }
    if remaining < second {
        return Err("short secondary bank".into());
    }
    // Prefer the most traffic removed when all distinct extents cannot fit together.
    let mut sizes: Vec<_> = demand.into_iter().collect();
    sizes.sort_unstable_by_key(|&(key, total)| std::cmp::Reverse((total, key)));
    let mut windows = BTreeMap::new();
    let mut banks = prefix;
    for (key @ (_, bytes), _) in sizes {
        let cut = banks.bytes().saturating_sub(bytes) & !255;
        if cut >= primary + second {
            windows.insert(key, banks.subspan(cut, bytes).map_err(|e| e.to_string())?);
            banks = banks.subspan(0, cut).map_err(|e| e.to_string())?;
        } else if let Some(tail) = extra.filter(|sp| bytes <= sp.bytes() - used) {
            windows.insert(key, tail.subspan(used, bytes).map_err(|e| e.to_string())?);
            used += bytes;
        }
    }
    Ok((banks, windows))
}

// Compare ordered launches, all direct edges and matrix activation counts across placements.
#[cfg(test)]
pub(crate) fn topology(
    nodes: &[Node],
) -> Vec<(std::mem::Discriminant<Operation>, Vec<usize>, u32)> {
    nodes
        .iter()
        .map(|node| {
            let tiles = match &node.op {
                Operation::Gemm(g) => g.tile_count(),
                Operation::Fp32(g) => g.tile_count(),
                _ => 0,
            };
            (std::mem::discriminant(&node.op), node.after.clone(), tiles)
        })
        .collect()
}

// Count MME activation accesses only. The TPC consumes/produces the same number of bytes.
// Exclude the rotating expert weights (operand B).
#[cfg(test)]
pub(crate) fn on_chip(nodes: &[Node], arena: Span) -> u64 {
    let addresses = arena.address()..arena.address() + arena.bytes();
    nodes
        .iter()
        .filter_map(|node| {
            let [a, _, c] = match &node.op {
                Operation::Gemm(g) => g.matrix_spans(),
                Operation::Fp32(g) => g.matrix_spans(),
                _ => return None,
            };
            Some(
                [a, c]
                    .into_iter()
                    .filter(|(addr, _)| addresses.contains(addr))
                    .map(|(_, n)| n)
                    .sum::<u64>(),
            )
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_sram_accepts_only_literal_flags() {
        use std::ffi::OsStr;
        assert_eq!(parse(None), Ok(false));
        assert_eq!(parse(Some(OsStr::new("0"))), Ok(false));
        assert_eq!(parse(Some(OsStr::new("1"))), Ok(true));
        for bad in ["", "yes", " 1", "1 ", "01", "off"] {
            assert!(parse(Some(OsStr::new(bad))).is_err());
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            assert!(parse(Some(OsStr::from_bytes(&[255]))).is_err());
        }
    }

    #[test]
    fn joined_respects_each_live_second_bank_and_reuses_only_equal_extents() {
        let full = Arena::sram(SRAM_BYTES - SCAL_BARRIER_BYTES)
            .unwrap()
            .backing();
        let prefix = full.subspan(0, 35 << 20).unwrap();
        let plan = |live| {
            V2WidePlan::derive_with_budget(768, 4096, live, 512, 10, 4, true, 17 << 20).unwrap()
        };
        let (a, b) = (plan(4096), plan(3584));
        let (banks, windows) = joined(prefix, &[a, a, b], None).unwrap();
        assert!(banks.bytes() >= 2 * a.bank_bytes.max(b.bank_bytes));
        assert_eq!(windows.len(), 4);
        let (x, y) = (
            windows.first_key_value().unwrap().1,
            windows.last_key_value().unwrap().1,
        );
        assert!(!x.overlaps(*y) && !x.overlaps(banks) && !y.overlaps(banks));
        let tight = full.subspan(0, 2 * b.bank_bytes).unwrap();
        assert!(joined(tight, &[a, b], None).unwrap().1.is_empty());
        assert!(joined(full.subspan(0, b.bank_bytes).unwrap(), &[b], None).is_err());
    }

    #[test]
    fn moe_sram_uses_only_the_registered_tail_on_full_capacity_sessions() {
        let full = Arena::sram(SRAM_BYTES).unwrap().backing();
        let extra = full.subspan(EXPERT_SRAM_ARENA_BYTES, EXTRA).unwrap();
        assert!(can_extend(SRAM_BYTES, EXTRA));
        assert!(!can_extend(SRAM_BYTES - SCAL_BARRIER_BYTES, EXTRA));
        assert!(!can_extend(SRAM_BYTES, EXTRA - CACHE_LINE));
        let p = V2WidePlan::derive(768, 4096, 4096, 512, 10, 4, true).unwrap();
        let tight = full.subspan(0, 2 * p.bank_bytes).unwrap();
        assert!(joined(tight, &[p], Some(tight)).is_err());
        let (banks, windows) = joined(tight, &[p], Some(extra)).unwrap();
        assert_eq!(banks, tight);
        assert_eq!(windows.len(), 2);
        assert!(windows.values().all(|&v| extra.contains(v)));
        assert!(!windows
            .first_key_value()
            .unwrap()
            .1
            .overlaps(*windows.last_key_value().unwrap().1));
    }

    #[test]
    fn activation_views_are_bounded_and_only_supported_panels_use_sram() {
        let full = Arena::sram(SRAM_BYTES - SCAL_BARRIER_BYTES)
            .unwrap()
            .backing();
        let sp = full.subspan(0, EXPERT_SRAM_ARENA_BYTES).unwrap();
        let hbm = Arena::hbm(0x1001_6000_0000_0000, 96 << 20)
            .unwrap()
            .backing();
        assert_eq!(arena(false, Some(sp)).unwrap(), None);
        assert_eq!(arena(true, Some(sp)).unwrap(), Some(sp));
        for bad in [
            None,
            Some(hbm.subspan(0, sp.bytes()).unwrap()),
            Some(full),
            Some(full.subspan(1, sp.bytes()).unwrap()),
        ] {
            assert!(arena(true, bad).is_err());
        }
        let a = SpanSlice {
            offset: 128,
            bytes: 44 << 20,
        };
        for rows in [1, 4, 64, 128, 256, 512, 768, 1024] {
            assert_eq!(panel(None, rows, hbm, a).unwrap(), a.bind(hbm).unwrap());
            let out = panel(Some(sp), rows, hbm, a).unwrap();
            assert_eq!(sp.contains(out), matches!(rows, 256 | 512 | 1024));
            assert_eq!(out.bytes(), a.bytes);
        }
        assert!(panel(Some(sp.subspan(0, 128).unwrap()), 1024, hbm, a).is_err());
    }
}
