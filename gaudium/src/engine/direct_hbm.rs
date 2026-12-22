//! The HBM one Direct-SCAL session may plan, from the card itself.
//!
//! SCAL's Gaudi 2 configuration gives its `global_hbm` pool "all the HBM that is not used for
//! other pools" and fixes the other HBM pools (`hbm_shared`, `hbm_binary`). A session's data,
//! private storage and command memory all come from those pools, so the plan's limit is the HBM
//! the driver gives a user less the fixed pools. Planning and admission read the stated size,
//! so every process decides the same; the open reads the driver's free count and refuses, with
//! numbers, when something else still holds device memory.

/// HBM SCAL's fixed pools take before `global_hbm` gets the rest: `hbm_shared` (128 MiB) and
/// `hbm_binary` (32 MiB) in the Gaudi 2 configuration; the release override adds no HBM pool.
/// Measured on an HL-225 (evidence A): `global_hbm` totals the driver's free bytes less 160 MiB
/// and one 4 KiB page, and keeps 224 bytes of its own, so two pages more cover both.
pub(crate) const SCAL_POOLS: u64 = (160 << 20) + 2 * 4096;

/// The user HBM of the card host tests plan for (an HL-225's stated size).
#[cfg(test)]
pub(crate) const TEST_CARD_BYTES: u64 = 102_273_908_736;

/// The most a session may plan on a card stating `card` user bytes.
// TODO(rusty-bends-overhaul): limit(card) + SCAL_POOLS == card when card >= SCAL_POOLS, else 0.
pub(crate) fn limit_of(card: u64) -> u64 {
    card.saturating_sub(SCAL_POOLS)
}

/// The most a session may plan on this host's card: 0 without a card, so every plan refuses.
pub(crate) fn limit() -> u64 {
    #[cfg(test)]
    {
        limit_of(TEST_CARD_BYTES)
    }
    #[cfg(not(test))]
    {
        static CARD: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        limit_of(*CARD.get_or_init(|| {
            crate::media::probe::probe_hw_media().map_or(0, |p| p.dram_size_bytes)
        }))
    }
}

/// `limit` as GiB, for refusals.
pub(crate) fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// Refuses a session of `planned` bytes when the driver counts less free HBM than it and SCAL's
/// pools need, which means another process still holds device memory. Call before the open.
pub(crate) fn check_free(planned: u64) -> Result<(), String> {
    check_free_of(planned, crate::media::probe::dram_usage().map(|u| u.free_bytes))
}

// TODO(rusty-bends-overhaul): with a driver count, Ok iff planned + SCAL_POOLS <= free.
fn check_free_of(planned: u64, free: Option<u64>) -> Result<(), String> {
    match free {
        Some(free) if planned.saturating_add(SCAL_POOLS) > free => Err(format!(
            "the card has {free} HBM bytes free ({:.2} GiB) and this load needs {planned} plus {SCAL_POOLS} for SCAL's pools: another process holds device memory",
            gib(free)
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_limit_leaves_scal_its_fixed_pools() {
        assert_eq!(limit_of(TEST_CARD_BYTES) + SCAL_POOLS, TEST_CARD_BYTES);
        assert_eq!(limit_of(SCAL_POOLS - 1), 0);
        assert_eq!(limit(), limit_of(TEST_CARD_BYTES));
    }

    #[test]
    fn the_open_refuses_a_plan_the_drivers_free_count_cannot_hold() {
        let card = TEST_CARD_BYTES;
        assert!(check_free_of(limit_of(card), Some(card)).is_ok());
        assert!(check_free_of(limit_of(card) + 1, Some(card)).is_err());
        assert!(check_free_of(1 << 30, Some(0)).unwrap_err().contains("another process"));
        assert!(check_free_of(u64::MAX, None).is_ok());
    }
}
