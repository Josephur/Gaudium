//! Host client for Gaudi 2 MME Engine ARC firmware (ABI 1 with optional V2 buckets).
//!
//! Maps the 32 KiB DCCM of both MME compute cores (`ARC31` / `DCORE0_MME_0` and `ARC32` /
//! `DCORE2_MME_0`) via the shared `synapse::hw_block` helper, verifies the `G2M1` control block,
//! negotiates supported modes before publishing an indirect configuration, and
//! guarantees atomic passthrough restoration + admission closure during `HpuDevice::drop` before
//! HBM allocations are freed.

use std::ffi::c_int;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use g2cf_proto::mme_indirect::{
    validate_compact_pair, validate_ctrl_config, validate_v2_pair, G2cfMmeCtrlV1,
    CTRL_FLAG_COMPACT_BUCKETS,
};

use super::layout::{self as fw, ctrl};
use crate::synapse::hw_block::{map_hw_block, unmap_hw_block};
use crate::verified as v;

mod link;
mod pair;
#[cfg(test)]
mod tests;
pub use self::{link::*, pair::*};

/// Configuration payload for `MODE_INDEXED`, `MODE_ROUTED` or `MODE_BUCKET_V2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndirectConfig {
    pub mode: u32,
    pub flags: u32,
    pub table_hbm_addr: u64,
    pub table_entries: u32,
    /// Byte offset inside the same 256 MiB window as `table_hbm_addr` (must be 0 if `MODE_INDEXED`).
    pub router_hbm_off: u32,
    /// Number of V1 `u16` router entries or V2 slots (must be 0 if `MODE_INDEXED`).
    pub router_entries: u32,
    pub wd_seq_start: u32,
    /// Exclusive upper bound (`0` = unbounded).
    pub wd_seq_end: u32,
    /// Optional DCORE Sync Manager SOB LBU address (must be 0 when `FLAG_ROUTER_SYNC_SOB` is unset).
    pub sync_sob_lbu_addr: u32,
}

impl IndirectConfig {
    /// Check the control payload before publication. The caller must still validate the
    /// backing allocations and the contents of each table, router and slot.
    pub fn validate(&self) -> Result<(), String> {
        if self.mode == fw::MODE_BUCKET_V2 {
            // TODO(rusty-bends-overhaul): Disjoint 64-byte tables and 4- or 32-byte slots fit one window.
            let ctrl = G2cfMmeCtrlV1 {
                mode: self.mode,
                flags: self.flags,
                table_hbm_addr_lo: self.table_hbm_addr as u32,
                table_hbm_addr_hi: (self.table_hbm_addr >> 32) as u32,
                table_entries: self.table_entries,
                router_hbm_off: self.router_hbm_off,
                router_entries: self.router_entries,
                wd_seq_start: self.wd_seq_start,
                wd_seq_end: self.wd_seq_end,
                sync_sob_lbu_addr: self.sync_sob_lbu_addr,
                ..Default::default()
            };
            validate_ctrl_config(&ctrl)
                .map_err(|code| format!("invalid V2 control block ({})", fw::fault_name(code)))?;
            if self.flags & fw::FLAG_ROUTER_SYNC_SOB == 0 && self.sync_sob_lbu_addr != 0 {
                return Err("V2 sync_sob_lbu_addr must be 0 without FLAG_ROUTER_SYNC_SOB".into());
            }
            return Ok(());
        }
        if self.mode != fw::MODE_INDEXED && self.mode != fw::MODE_ROUTED {
            return Err(format!("unsupported indirect mode {}", self.mode));
        }
        if (self.flags & !fw::FLAG_ALL_KNOWN) != 0 {
            return Err(format!(
                "unknown indirect control flags {:#x} (known mask {:#x})",
                self.flags,
                fw::FLAG_ALL_KNOWN
            ));
        }
        if !fw::hbm_prefix_ok(self.table_hbm_addr) {
            return Err(format!(
                "table HBM VA {:#x} lacks Gaudi 2 user HBM prefix {:#x}",
                self.table_hbm_addr,
                fw::HBM_HI_PREFIX
            ));
        }
        let table_off = self.table_hbm_addr % fw::HBM_WIN_SIZE;
        if !v::mme_region_in_window(
            table_off,
            u64::from(self.table_entries),
            fw::ENTRY_BYTES,
            fw::TABLE_ALIGN,
            fw::MAX_TABLE_ENTRIES,
            fw::HBM_WIN_SIZE,
        ) {
            return Err(format!(
                "table (off {table_off:#x}, {} entries) violates 256 MiB window/alignment/cap",
                self.table_entries
            ));
        }
        if self.mode == fw::MODE_INDEXED {
            if self.router_hbm_off != 0 || self.router_entries != 0 {
                return Err(format!(
                    "MODE_INDEXED requires router_hbm_off=0 and router_entries=0 (got off={:#x}, entries={})",
                    self.router_hbm_off, self.router_entries
                ));
            }
        } else {
            let r_off = u64::from(self.router_hbm_off);
            if !v::mme_region_in_window(
                r_off,
                u64::from(self.router_entries),
                fw::ROUTER_ELEM_BYTES,
                fw::ROUTER_ALIGN,
                fw::MAX_ROUTER_ENTRIES,
                fw::HBM_WIN_SIZE,
            ) {
                return Err(format!(
                    "router (off {r_off:#x}, {} entries) violates 256 MiB window/alignment/cap",
                    self.router_entries
                ));
            }
            let table_len = u64::from(self.table_entries) * fw::ENTRY_BYTES;
            let router_len = u64::from(self.router_entries) * fw::ROUTER_ELEM_BYTES;
            if !v::mme_no_overlap(table_off, table_len, r_off, router_len) {
                return Err(format!(
                    "table [{table_off:#x}, {:#x}) overlaps router [{r_off:#x}, {:#x})",
                    table_off + table_len,
                    r_off + router_len
                ));
            }
        }
        if !v::mme_wd_window_ok(u64::from(self.wd_seq_start), u64::from(self.wd_seq_end)) {
            return Err(format!(
                "invalid activation range [{}, {})",
                self.wd_seq_start, self.wd_seq_end
            ));
        }
        if (self.flags & fw::FLAG_ROUTER_SYNC_SOB) != 0 {
            let sob = u64::from(self.sync_sob_lbu_addr);
            let ok = fw::SM_SOB_LBU_BASES
                .iter()
                .any(|&base| v::mme_sob_in_range(sob, base, fw::SM_SOB_LBU_SPAN));
            if !ok {
                return Err(format!(
                    "sync SOB LBU address {sob:#x} is outside DCORE0..3 Sync Manager windows or unaligned"
                ));
            }
        } else if self.sync_sob_lbu_addr != 0 {
            return Err(format!(
                "sync_sob_lbu_addr ({:#x}) must be 0 when FLAG_ROUTER_SYNC_SOB is unset",
                self.sync_sob_lbu_addr
            ));
        }
        if (self.flags & fw::FLAG_WAIT_VIRT_TPC_SOB) != 0 && self.mode != fw::MODE_ROUTED {
            return Err("FLAG_WAIT_VIRT_TPC_SOB requires MODE_ROUTED".into());
        }
        Ok(())
    }
}

/// Live telemetry snapshot read from one MME Engine ARC's `g2cf_mme_ctrl_v1`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CoreTelemetry {
    pub arc_num: u32,
    pub engine_index: u32,
    pub caps: u32,
    pub state: u32,
    pub fault_code: u32,
    pub mode: u32,
    pub heartbeat: u32,
    pub wd_seq: u32,
    pub patched_count: u32,
    pub skipped_count: u32,
    pub passthrough_count: u32,
}
