//! Frozen V1 control layout and the optional V2 bucket protocol.

use g2cf_proto::mme_indirect as abi;

/// Control block byte offset inside each MME Engine ARC's 32 KiB DCCM (`0x8000_2400`).
pub const CTRL_OFF: u64 = abi::G2CF_MME_CTRL_DCCM_OFF as u64;
/// 32 KiB DCCM size per MME Engine ARC.
pub const DCCM_BYTES: u64 = 0x8000;

/// `"G2M1"` (`0x314D3247`), published last by firmware after initialization.
pub const MAGIC: u32 = abi::G2CF_MME_MAGIC;
/// ARCv2 middle-endian 32-bit LIMM encoding of [`MAGIC`] in the HBM instruction stream (`"M1G2"`).
pub const MAGIC_ARC_LIMM: u32 = 0x3247_314D;
/// Frozen ABI version spoken by this host client.
pub const ABI_VERSION: u32 = abi::G2CF_MME_ABI_VERSION;

/// Accepted Gaudi 2 MME Compute Engine ARC IDs.
pub const ARC_DCORE0: u32 = 31; // DCORE0_MME_0, engine_index = 0
pub const ARC_DCORE2: u32 = 32; // DCORE2_MME_0, engine_index = 1

/// Hardware DCCM physical block addresses exposed by `hlthunk_get_hw_block`.
pub const DCCM_BLOCK_DCORE0: u64 = 0x1000_007F_FC0C_0000; // ARC31
pub const DCCM_BLOCK_DCORE2: u64 = 0x1000_007F_FC4C_0000; // ARC32

/// User HBM VA validation and 256 MiB `ARC_REGION6_HBM2` window constants.
pub const HBM_HI_MASK: u32 = 0xFFFF_FF00;
pub const HBM_HI_PREFIX: u32 = 0x1001_6000;
pub const HBM_WIN_SIZE: u64 = 0x1000_0000; // 256 MiB
pub const TABLE_ALIGN: u64 = 32;
pub const ROUTER_ALIGN: u64 = 2;
pub const ENTRY_BYTES: u64 = 32;
pub const ROUTER_ELEM_BYTES: u64 = 2;
pub const MAX_TABLE_ENTRIES: u64 = 65536;
pub const MAX_ROUTER_ENTRIES: u64 = 65536;
pub const ROUTER_SKIP_SENTINEL: u16 = 0xFFFF;

/// Valid DCORE0..3 Sync Manager SOB LBU base addresses and window span (`0x8000` = 8192 × 4 B).
pub const SM_SOB_LBU_BASES: [u64; 4] = [0xF410_0000, 0xF430_0000, 0xF450_0000, 0xF470_0000];
pub const SM_SOB_LBU_SPAN: u64 = 0x8000;

/// Capability bitmask (`ctrl.caps`).
pub use abi::{
    CAP_COND_SKIP, CAP_FP8_BIAS, CAP_INDIRECT_V1, CAP_INDIRECT_V2, CAP_PASSTHROUGH, CAP_ROUTER_IDX,
    CAP_ROUTER_SYNC, CAP_WAIT_VIRT_TPC_SOB,
};
pub const CAP_REQUIRED: u32 = CAP_PASSTHROUGH | CAP_INDIRECT_V1 | CAP_COND_SKIP | CAP_ROUTER_IDX;

/// Operating modes (`ctrl.mode`).
pub use abi::{MODE_BUCKET_V2, MODE_INDEXED, MODE_PASSTHROUGH, MODE_ROUTED};

/// Control flags (`ctrl.flags`).
pub const FLAG_RESET_ON_ALLOC_BARRIER: u32 = 1 << 0;
pub const FLAG_RESET_ON_DISPATCH_ECB: u32 = 1 << 1;
pub const FLAG_INV_DCACHE_PER_ENTRY: u32 = 1 << 2;
pub const FLAG_ROUTER_SYNC_SOB: u32 = 1 << 3;
pub const FLAG_WAIT_VIRT_TPC_SOB: u32 = 1 << 4;
pub const FLAG_ALL_KNOWN: u32 = FLAG_RESET_ON_ALLOC_BARRIER
    | FLAG_RESET_ON_DISPATCH_ECB
    | FLAG_INV_DCACHE_PER_ENTRY
    | FLAG_ROUTER_SYNC_SOB
    | FLAG_WAIT_VIRT_TPC_SOB;

/// Firmware lifecycle states (`ctrl.state`).
pub const STATE_BOOT: u32 = 0;
pub const STATE_RUN: u32 = 1;
pub const STATE_FAULT: u32 = 0xFA17;

/// Fault / acknowledgement status codes (`ctrl.fault_code`, `ctrl.ack_status`).
pub const FAULT_NONE: u32 = 0;
pub const FAULT_BAD_ARC_NUM: u32 = 1;
pub const FAULT_BAD_HS_ADDR: u32 = 2;
pub const FAULT_BAD_HBM_PREFIX: u32 = 3;
pub const FAULT_TABLE_OOB: u32 = 4;
pub const FAULT_WIN_MISMATCH: u32 = 5;
pub const FAULT_BAD_MODE: u32 = 6;
pub const FAULT_BAD_ENTRY_ADDR: u32 = 7;
pub const FAULT_BAD_SYNC_ADDR: u32 = 8;
pub const FAULT_EXCEPTION: u32 = 0xFA17;

/// Per-entry flags (`MmeEntryV1::flags`).
pub const ENTRY_PASSTHROUGH: u32 = 0;
pub const ENTRY_PATCH_ADDR: u32 = 1 << 0;
pub const ENTRY_PATCH_FP8_BIAS: u32 = 1 << 1;
pub const ENTRY_SKIP_NULL_DESC: u32 = 1 << 2;
pub const ENTRY_PER_ENGINE_ADDR: u32 = 1 << 3;
pub const ENTRY_WAIT_ROUTER_SOB: u32 = 1 << 4;

/// Operand selectors (`MmeEntryV1::operand_sel`).
pub const OPERAND_A: u32 = 0; // ARCH_BASE_ADDR_A_LOW/HIGH
pub const OPERAND_B: u32 = 1; // ARCH_BASE_ADDR_B_LOW/HIGH
pub const OPERAND_COUT0: u32 = 2; // ARCH_BASE_ADDR_COUT0_LOW/HIGH

/// Byte offsets inside `struct g2cf_mme_ctrl_v1` (relative to [`CTRL_OFF`]).
pub mod ctrl {
    pub const MAGIC: u64 = 0x00;
    pub const ABI_VERSION: u64 = 0x04;
    pub const CAPS: u64 = 0x08;
    pub const STATE: u64 = 0x0C;
    pub const HEARTBEAT: u64 = 0x10;
    pub const ARC_NUM: u64 = 0x14;
    pub const ENGINE_INDEX: u64 = 0x18;
    pub const FAULT_CODE: u64 = 0x1C;
    pub const CFG_SEQ: u64 = 0x20;
    pub const MODE: u64 = 0x24;
    pub const FLAGS: u64 = 0x28;
    pub const TABLE_LO: u64 = 0x2C;
    pub const TABLE_HI: u64 = 0x30;
    pub const TABLE_ENTRIES: u64 = 0x34;
    pub const ROUTER_OFF: u64 = 0x38;
    pub const ROUTER_ENTRIES: u64 = 0x3C;
    pub const WD_SEQ_START: u64 = 0x40;
    pub const WD_SEQ_END: u64 = 0x44;
    pub const ACK_SEQ: u64 = 0x48;
    pub const ACK_STATUS: u64 = 0x4C;
    pub const WD_SEQ: u64 = 0x50;
    pub const PATCHED_COUNT: u64 = 0x54;
    pub const SKIPPED_COUNT: u64 = 0x58;
    pub const PASSTHROUGH_COUNT: u64 = 0x5C;
    pub const WIN_MSB: u64 = 0x60;
    pub const WIN_LSB: u64 = 0x64;
    pub const WIN_OFS: u64 = 0x68;
    pub const SYNC_SOB_LBU_ADDR: u64 = 0x6C;
    pub const F_ECR: u64 = 0x70;
    pub const F_ERET: u64 = 0x74;
    pub const F_EFA: u64 = 0x78;
    pub const F_ERSTATUS: u64 = 0x7C;
}

/// 32-byte HBM indirection table entry (`struct g2cf_mme_entry_v1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MmeEntryV1 {
    pub flags: u32,
    pub operand_sel: u32,
    pub base_addr_lo: u32,
    pub base_addr_hi: u32,
    pub alt_addr_lo: u32,
    pub alt_addr_hi: u32,
    pub fp8_bias_word: u32,
    pub wait_sob_target: u32,
}

const _: () = assert!(std::mem::size_of::<MmeEntryV1>() == ENTRY_BYTES as usize);

impl MmeEntryV1 {
    /// No-op passthrough entry (`flags = 0`).
    pub const fn passthrough() -> Self {
        Self {
            flags: ENTRY_PASSTHROUGH,
            operand_sel: 0,
            base_addr_lo: 0,
            base_addr_hi: 0,
            alt_addr_lo: 0,
            alt_addr_hi: 0,
            fp8_bias_word: 0,
            wait_sob_target: 0,
        }
    }

    /// Patches the selected operand's base address to `hbm_addr` on both MME engines.
    pub const fn patch_addr(operand_sel: u32, hbm_addr: u64) -> Self {
        Self {
            flags: ENTRY_PATCH_ADDR,
            operand_sel,
            base_addr_lo: hbm_addr as u32,
            base_addr_hi: (hbm_addr >> 32) as u32,
            alt_addr_lo: 0,
            alt_addr_hi: 0,
            fp8_bias_word: 0,
            wait_sob_target: 0,
        }
    }

    /// Patches the selected operand's base address AND hardware `MME_REG_FP8_BIAS`.
    pub const fn patch_addr_fp8_bias(operand_sel: u32, hbm_addr: u64, fp8_bias_word: u32) -> Self {
        Self {
            flags: ENTRY_PATCH_ADDR | ENTRY_PATCH_FP8_BIAS,
            operand_sel,
            base_addr_lo: hbm_addr as u32,
            base_addr_hi: (hbm_addr >> 32) as u32,
            alt_addr_lo: 0,
            alt_addr_hi: 0,
            fp8_bias_word,
            wait_sob_target: 0,
        }
    }

    /// Converts the MME activation into a hardware `NULL_DESC` skip (preserving sync-scheme SOBs).
    pub const fn skip_null_desc() -> Self {
        Self {
            flags: ENTRY_SKIP_NULL_DESC,
            operand_sel: 0,
            base_addr_lo: 0,
            base_addr_hi: 0,
            alt_addr_lo: 0,
            alt_addr_hi: 0,
            fp8_bias_word: 0,
            wait_sob_target: 0,
        }
    }

    /// Serializes this 32-byte descriptor in little-endian wire order.
    pub fn to_le_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        let words = [
            self.flags,
            self.operand_sel,
            self.base_addr_lo,
            self.base_addr_hi,
            self.alt_addr_lo,
            self.alt_addr_hi,
            self.fp8_bias_word,
            self.wait_sob_target,
        ];
        for (i, w) in words.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Engine firmware container format: 11-word header (`ENG_FW_UUID`), 32 KiB DCCM, 256 KiB HBM.
pub const IMAGE_HEADER: [u32; 11] = [
    0x8535_BF20,
    0x8E56_40A3,
    0xA4EA_A098,
    0x2C1B_6DF2,
    0x1A,
    2,
    0,
    0x4_0000,
    0x802C,
    0x8000,
    0x2C,
];
pub const IMAGE_BYTES: u64 = 0x2C + 0x8000 + 0x4_0000;
pub const CONTAINER_HDR_BYTES: usize = 0x2C;
/// Offset inside the 256 KiB HBM section where the verbatim `0x2C`-byte header mirror lives.
pub const HBM_MIRROR_HDR_OFF: usize = 0x3_8000;
pub const HBM_CODE_BASE: u32 = 0x4000_0000;
pub const HBM_CODE_END: u32 = 0x4004_0000;
/// Image stem installed in the staged SCAL firmware directory (`eng_g2cf_mme.bin`).
pub const IMAGE_NAME: &str = "eng_g2cf_mme";

/// Maps an MME compute ARC number (`31` or `32`) to its physical DCCM block address.
pub fn dccm_block(arc: u32) -> Option<u64> {
    match arc {
        ARC_DCORE0 => Some(DCCM_BLOCK_DCORE0),
        ARC_DCORE2 => Some(DCCM_BLOCK_DCORE2),
        _ => None,
    }
}

/// Returns whether a 64-bit HBM VA carries the valid Gaudi 2 user HBM upper prefix.
pub fn hbm_prefix_ok(addr: u64) -> bool {
    let hi = (addr >> 32) as u32;
    (hi & HBM_HI_MASK) == HBM_HI_PREFIX
}

/// Human-readable description for a `G2CF_MME_FAULT_*` / `ack_status` code.
pub fn fault_name(code: u32) -> &'static str {
    match code {
        FAULT_NONE => "none",
        FAULT_BAD_ARC_NUM => "bad_arc_num",
        FAULT_BAD_HS_ADDR => "bad_hs_addr",
        FAULT_BAD_HBM_PREFIX => "bad_hbm_prefix",
        FAULT_TABLE_OOB => "table_oob",
        FAULT_WIN_MISMATCH => "win_mismatch",
        FAULT_BAD_MODE => "bad_mode",
        FAULT_BAD_ENTRY_ADDR => "bad_entry_addr",
        FAULT_BAD_SYNC_ADDR => "bad_sync_addr",
        abi::FAULT_BAD_BUCKET => "bad_bucket",
        abi::FAULT_BAD_BIAS => "bad_bias",
        FAULT_EXCEPTION => "cpu_exception",
        _ => "unknown",
    }
}

/// Glue library for Wave MME kernels.
pub const MME_GLUE: &str = "libgaudium_mme.so";

/// Returns `true` for recipe-fingerprint hash keys belonging exclusively to Wave MME kernels or
/// `libgaudium_mme.so`. Non-Wave-MME graphs (such as wide `T = 2048` BF16 `moe_bf16` prefill
/// tiles, `head_t1`, and drafter graphs) omit these keys from their recipe cache fingerprint so
/// enabling or updating Wave MME kernels preserves existing stock recipe caches.
pub fn is_mme_wave_only_hash_key(key: &str) -> bool {
    key == MME_GLUE
        || matches!(
            key,
            "GAUDIUM_MGATHER_ELF"
                | "GAUDIUM_MCOMB_ELF"
                | "GAUDIUM_MWPLAN_ELF"
                | "GAUDIUM_MWSWIGLU_ELF"
                | "GAUDIUM_MWPLAN8_ELF"
                | "GAUDIUM_MWGATHER8_ELF"
                | "GAUDIUM_MWSWIGLU8_ELF"
                | "GAUDIUM_MWCOMB8_ELF"
        )
}

/// Synapse graph-compiler toggles required on Wave MME graphs so Synapse keeps each `W12`/`W3`
/// slot reading its persistent HBM weight pointer directly (preventing shared-weight SRAM reuse
/// slicing across slots that firmware redirects to distinct experts), while preserving on-chip
/// SRAM and MME CD-concurrency for every GEMM in the graph.
pub const MME_WAVE_GC_SETTINGS: &[(&str, &str)] = &[
    ("SRAM_SLICER_SHARED_MME_INPUT_EXPANSION_ENABLED", "false"),
    ("ENABLE_LB_CACHE_REUSED_SLICES", "false"),
];
