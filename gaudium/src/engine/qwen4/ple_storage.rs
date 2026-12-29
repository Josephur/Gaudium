//! Host memory budgeting and minimum device-memory checks for Qwen4 PLE tables.
use super::*;
use crate::hostmem::HostMemory;

const ROW: usize = 256;

fn aligned(n: u64) -> u64 {
    n.div_ceil(IO_ALIGN as u64) * IO_ALIGN as u64
}

/// Unused host prompt-cache budget passed from parent to Direct workers (bytes).
pub(crate) const DIRECT_CACHE_RAM_ENV: &str = crate::engine::direct_host::BUDGET;

// TODO(rusty-bends-overhaul): check both host and cgroup bounds before charging PLE and reserve the unused prefix budget.
#[cfg(test)]
pub(crate) fn ram_available(memory: &HostMemory, prefix: Option<u64>) -> u64 {
    if !memory.limits_known() {
        return 0;
    }
    let available = memory.available();
    let reserve = prefix.unwrap_or_else(|| crate::verified::hc_default_budget(available));
    available.saturating_sub(reserve).saturating_sub(2 << 30)
}

/// Host memory available for Direct Qwen4 PLE: the table comes first while keeping at least
/// `hostmem::ROOM` (16 GiB) free for model loads and OS work, plus any prompt-cache budget
/// (`prefix`, set by `direct_host::tell` via `GAUDIUM_DIRECT_CACHE_RAM`).
// TODO(rusty-bends-overhaul): Direct PLE checks host and cgroup bounds, keeps hostmem::ROOM free, and honors the shared prompt-cache reservation.
pub(crate) fn direct_ram_available(memory: &HostMemory, prefix: Option<u64>) -> u64 {
    if !memory.limits_known() {
        return 0;
    }
    let available = memory.available();
    available
        .saturating_sub(prefix.unwrap_or(0))
        .saturating_sub(crate::hostmem::ROOM)
}

/// Prompt-cache reservation (bytes) for Direct PLE budgeting.
///
/// Honors `GAUDIUM_DIRECT_CACHE_RAM` when set by `direct_host::tell` in the parent,
/// else the parent's explicit reservation (`ple_prefix_reserve`), else `prefix_ram_reservation`,
/// else `Some(0)`.
pub(crate) fn direct_prefix_reserve(cfg: &EngineConfig) -> Option<u64> {
    if let Ok(raw) = std::env::var(DIRECT_CACHE_RAM_ENV) {
        if let Ok(bytes) = raw.trim().parse::<u64>() {
            return Some(bytes);
        }
    }
    cfg.ple_prefix_reserve
        .or_else(|| {
            cfg.cache_ram_asked.then(|| {
                cfg.host_cache.as_ref().map_or(0, |c| {
                    let s = c.stats();
                    s.budget_bytes.saturating_sub(s.held_bytes)
                })
            })
        })
        .or(cfg.prefix_ram_reservation)
        .or(Some(0))
}

/// Total host memory reserved beside Direct PLE (prompt cache + `hostmem::ROOM`).
pub(crate) fn direct_reserved_bytes(memory: &HostMemory, prefix: Option<u64>) -> u64 {
    if !memory.limits_known() {
        return 0;
    }
    prefix
        .unwrap_or(0)
        .saturating_add(crate::hostmem::ROOM)
}

impl HostPle {
    fn table_and_gather_bytes(&self, max_rows: u64) -> Result<(u64, u64), String> {
        let total = self
            .tables
            .iter()
            .try_fold(0u64, |acc, (_, t)| {
                acc.checked_add(t.rows().checked_mul(t.row_width() as u64)?)
            })
            .ok_or("PLE table size overflow")?;
        let all_scratch: u64 = self
            .tables
            .iter()
            .map(|(_, table)| {
                let n = max_rows * table.config().ngram_heads();
                aligned(n * 4) + aligned(n * ROW as u64)
            })
            .sum();
        Ok((total, all_scratch))
    }

    pub(super) fn minimum_device_bytes(
        &self,
        cfg: &EngineConfig,
        max_rows: u64,
    ) -> Result<u64, String> {
        let (total, scratch) = self.table_and_gather_bytes(max_rows)?;
        let required = cfg.ple_tier.unwrap_or_default().minimum_hbm(total);
        if required > 0 && required == total {
            required
                .checked_add(scratch)
                .ok_or_else(|| "PLE gather allocation overflows".into())
        } else {
            Ok(required)
        }
    }
}
