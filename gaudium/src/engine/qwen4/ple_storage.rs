//! The device table and its gather recipes are shared by prefill, decode and lanes.
//! Resolve their capacity after compiling the model so the actual workspace is reserved.
use super::*;
use crate::hostmem::HostMemory;

/// Unused host prompt-cache budget passed from parent to Direct workers (bytes).
pub(crate) const DIRECT_CACHE_RAM_ENV: &str = crate::engine::direct_host::BUDGET;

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

