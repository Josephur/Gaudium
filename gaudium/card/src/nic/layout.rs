//! The layout the NIC-core firmware and the engine share: the numbers of
//! `firmware/nic-core/fw/nicfw.h`. A test reads that header and fails on any difference.

/// Control block offset inside a core's data memory.
pub const BLOCK_OFF: u64 = 0x600;
/// "GNIC", the last word the image writes at boot.
pub const MAGIC: u32 = 0x4349_4E47;
/// Interface version: the engine refuses an image with another.
pub const VERSION: u32 = 1;
/// What an image does beyond the first one of its interface version (`block::CAPS`, zero in an
/// older image). Each bit is a request parameter that an older image does not read.
pub const CAP_RADAR_WIDE: u32 = 1;
pub const CAP_RADAR_PACKED: u32 = 2;
/// The capabilities of the image in this tree.
pub const CAPS: u32 = 3;

pub const ST_RUN: u32 = 2;
pub const ST_FAULT: u32 = 0xFA17;

pub const ARC_RADAR: u32 = 45;
pub const ARC_PROBES: u32 = 46;
pub const ARC_WATCHDOG: u32 = 68;
pub const ARC_RECORDER: u32 = 47;
pub const ARC_PATCHER: u32 = 48;
pub const ROLE_IDLE: u32 = 0;
pub const ROLE_RADAR: u32 = 1;
pub const ROLE_PROBES: u32 = 2;
pub const ROLE_WATCHDOG: u32 = 3;
pub const ROLE_RECORDER: u32 = 4;
pub const ROLE_PATCHER: u32 = 5;

pub const HS_DONE: u32 = 1;

pub const REQ_PING: u32 = 1;
pub const REQ_STOP: u32 = 2;
pub const REQ_RADAR_CONFIG: u32 = 16;
pub const REQ_RADAR_CHUNK: u32 = 17;
pub const REQ_RADAR_SCORE: u32 = 18;
pub const REQ_PROBE_CONFIG: u32 = 32;
pub const REQ_PROBE_STEP: u32 = 33;
pub const REQ_WD_CONFIG: u32 = 48;
pub const REQ_WD_SCAN: u32 = 49;
pub const REQ_FR_START: u32 = 50;
pub const REQ_FR_READ: u32 = 52;
pub const REQ_STEER_CONFIG: u32 = 64;
pub const REQ_STEER_CTL: u32 = 65;
pub const REQ_STEER_STEP: u32 = 66;

pub const ARC_OBSERVER: u32 = 49;
pub const ROLE_OBSERVER: u32 = 6;
pub const REQ_OBS_CONFIG: u32 = 80;
pub const REQ_OBS_STEP: u32 = 81;
pub const OBS_ROUTES: u32 = 1;
pub const OBS_DENSE: u32 = 2;
pub const OBS_LAYERS: u32 = 64;
pub const OBS_ROWS: u32 = 16;
pub const OBS_STRIDE: u32 = 10240;
pub const OBS_CHANNELS: u32 = 16;

pub const OK: u32 = 0;
pub const REFUSED_ARG: u32 = 1;
pub const REFUSED_KIND: u32 = 3;
pub const REFUSED_STATE: u32 = 4;
pub const WIN_MISMATCH: u32 = 5;
pub const REFUSED_ROLE: u32 = 6;

/// One address window of a core: 256 MiB.
pub const WIN_SPAN: u64 = 0x1000_0000;
/// Device addresses the runtime hands out for HBM have these upper 24 bits of their high word.
pub const WIN_MSB_MASK: u32 = 0xFFFF_FF00;
pub const WIN_MSB_BITS: u32 = 0x1001_6000;

pub const PARAM_OFF: u64 = 0x1000;
pub const PARAM_WORDS: u64 = 384;
pub const RESULT_OFF: u64 = 0x1600;
pub const RESULT_WORDS: u64 = 1024;
pub const DCCM_BYTES: u64 = 0x8000;

pub const MAX_KV_HEADS: u64 = 8;
pub const MAX_ROW_ELEMS: u64 = 1024;
pub const MAX_CHUNKS: u64 = 1024;
pub const MAX_PIECES: u64 = 16;
pub const MAX_CHUNK_POS: u64 = 4096;
pub const DEF_CHUNK_POS: u64 = 1024;
pub const MAX_GQ: u64 = 16;
pub const MAX_ROWS: u64 = 32;
pub const MAX_STEP_ROWS: u64 = 64;
pub const MAX_PROBES: u64 = 16;
pub const MAX_HIDDEN: u64 = 8192;
pub const EXP_PAD: u64 = 8;
pub const MAX_WD_ELEMS: u64 = 0x8_0000;
pub const MAX_STEER_LAYERS: u64 = 16;
pub const MAX_STEER_READS: u64 = 4;
pub const MAX_STEER_LANES: u64 = 16;

pub const ACC_MAX_SHIFT: i32 = 12;
pub const STEP_MAX_SHIFT: i32 = 5;
pub const X_MAX_SHIFT: i32 = 3;
pub const X_LIMIT: i32 = 2047;
pub const S8_LIMIT: i32 = 127;

pub const RC_SUM_LO: usize = 0;
pub const RC_SUM_HI: usize = 1;
pub const RC_SUM_BYTES: usize = 2;
pub const RC_NKV: usize = 3;
pub const RC_DH: usize = 4;
pub const RC_ELEM_BYTES: usize = 5;
pub const RC_CHUNK_CAP: usize = 6;
pub const RC_K_BASE: usize = 7;
pub const RC_GQ: usize = 8;
pub const RC_CHUNK_POS: usize = 9;
pub const RC_PACKED: usize = 10;
pub const RC_HX: usize = 16;
pub const RC_LUT: usize = 32;
pub const RP_WORDS: usize = 5;
pub const RP_WORDS_PACKED: usize = 7;
pub const RS_Q_LO: usize = 0;
pub const RS_Q_HI: usize = 1;
pub const RS_ROWS: usize = 2;
pub const PC_W_LO: usize = 0;
pub const PC_W_HI: usize = 1;
pub const PC_W_BYTES: usize = 2;
pub const PC_PROBES: usize = 3;
pub const PC_HIDDEN: usize = 4;
pub const PC_X_BASE: usize = 5;
pub const PS_TAP_LO: usize = 0;
pub const PS_TAP_HI: usize = 1;
pub const PS_ROWS: usize = 2;
pub const WS_TAP_LO: usize = 0;
pub const WS_TAP_HI: usize = 1;
pub const WS_ROWS: usize = 2;
pub const WR_BAD: usize = 0;
pub const WR_ROW: usize = 1;
pub const WR_ELEM: usize = 2;
pub const WR_BITS: usize = 3;
pub const WR_NONE: u32 = 0xFFFF_FFFF;

/// The patcher: a dose is a signed fixed-point number, `ALPHA_ONE` = 1.0, inside `+-ALPHA_LIMIT`.
pub const ALPHA_ONE: i32 = 256;
pub const ALPHA_LIMIT: i32 = 1024;
pub const SM_OFF: u32 = 0;
pub const SM_MANUAL: u32 = 1;
pub const SM_AUTO: u32 = 2;
pub const HOLD_FOREVER: u32 = 0xFFFF_FFFF;
pub const LANE_ALL: u32 = 0xFFFF_FFFF;
pub const SF_BEGIN: u32 = 1;
pub const SF_RULE: u32 = 1;
pub const SF_READ_SHIFT: u32 = 8;
pub const SC_BUF_LO: usize = 0;
pub const SC_BUF_HI: usize = 1;
pub const SC_BUF_BYTES: usize = 2;
pub const SC_LAYERS: usize = 3;
pub const SC_HIDDEN: usize = 4;
pub const SC_X_BASE: usize = 5;
pub const SC_TRIGGER: usize = 6;
pub const SC_THR_ON: usize = 7;
pub const SC_THR_OFF: usize = 8;
pub const SC_ALPHA: usize = 9;
pub const SC_RAMP: usize = 10;
pub const SC_HOLD: usize = 11;
pub const SC_LANES: usize = 12;
pub const SC_READS: usize = 13;
pub const SC_READ_THR: usize = 14;
pub const SS_TAPS: usize = 0;
pub const SS_ROWS: usize = 32;
pub const SR_ALPHA_IN: usize = 0;
pub const SR_ALPHA_OUT: usize = 1;
pub const SR_ARMED: usize = 2;
pub const SR_FIRED: usize = 3;
pub const SR_FIRED_ALL: usize = 4;
pub const SR_ROWS_ALL: usize = 5;
pub const SR_EPOCH: usize = 6;
pub const SR_HEAD: usize = 8;
pub const SR_CELL_WORDS: usize = 2;
pub const SR_NORM_SHIFT: u32 = 4;
/// The control table at the start of the patcher's buffer: two slots of doses, one live.
pub const CT_BYTES: u64 = 256;
pub const CT_MAGIC_WORD: u32 = 0x5254_5347;
pub const CT_LIVE: usize = 0;
pub const CT_EPOCH: usize = 1;
pub const CT_MAGIC: usize = 2;
pub const CT_LANES: usize = 3;
pub const CT_SLOT0: usize = 8;
pub const CT_SLOT_WORDS: usize = 24;
pub const CTS_SEQ: usize = 0;
pub const CTS_ALPHA: usize = 1;

/// The recorder: three counters of each of the 16 signal sets of sync manager 3, one record of
/// 32 words per launch, the newest `FR_RING` kept on the core, `FR_READ_MAX` per read.
pub const FR_SETS: u64 = 16;
pub const FR_SM_BASE: u32 = 0xF470_2000;
pub const FR_SET_STRIDE: u32 = 0x200;
pub const FR_MME_OFF: u32 = 0x000;
pub const FR_TPC_OFF: u32 = 0x040;
pub const FR_EDMA_OFF: u32 = 0x140;
pub const FR_COUNT_MASK: u32 = 0x7FFF;
pub const FR_BUCKETS: usize = 16;
pub const FR_BUCKET_STEP: u64 = 64;
pub const FR_REC_WORDS: usize = 32;
pub const FR_RING: u64 = 128;
pub const FR_READ_MAX: u64 = 31;
pub const FR_RES_HEAD: usize = 4;
pub const FRR_SEQ: usize = 0;
pub const FRR_SET: usize = 1;
pub const FRR_T_START: usize = 2;
pub const FRR_T_LAST: usize = 3;
pub const FRR_T_RESET: usize = 4;
pub const FRR_T_DONE: usize = 5;
pub const FRR_MME: usize = 6;
pub const FRR_TPC: usize = 7;
pub const FRR_EDMA: usize = 8;
pub const FRR_SAMPLES: usize = 9;
pub const FRR_FLAGS: usize = 10;
pub const FRR_BUCKET0: usize = 11;
pub const FRS_WRITTEN: usize = 0;
pub const FRS_FIRST: usize = 1;
pub const FRS_COUNT: usize = 2;
pub const FRS_PASSES: usize = 3;

/// Byte offsets of the control block's words (the `struct nicfw_block` of the header).
pub mod block {
    pub const MAGIC: u64 = 0x00;
    pub const VERSION: u64 = 0x04;
    pub const STATE: u64 = 0x08;
    pub const HEARTBEAT: u64 = 0x0c;
    pub const ARC_NUM: u64 = 0x1c;
    pub const ROLE: u64 = 0x20;
    pub const CONFIGURED: u64 = 0x24;
    pub const F_ECR: u64 = 0x28;
    pub const F_ERET: u64 = 0x2c;
    pub const F_EFA: u64 = 0x30;
    pub const REQ_SEQ: u64 = 0x40;
    pub const REQ_KIND: u64 = 0x44;
    pub const REQ_A0: u64 = 0x48;
    pub const REQ_A1: u64 = 0x4c;
    pub const ACK_SEQ: u64 = 0x50;
    pub const ACK_STATUS: u64 = 0x54;
    pub const ACK_VALUE: u64 = 0x58;
    pub const HS_STATE: u64 = 0x74;
    pub const ACK_EXTRA: u64 = 0x78;
    pub const REQ_A2: u64 = 0x7c;
    pub const REQ_A3: u64 = 0x80;
    pub const SATURATED: u64 = 0xd0;
    pub const FR_WRITTEN: u64 = 0xd4;
    pub const FR_PASSES: u64 = 0xd8;
    pub const FR_ACTIVE: u64 = 0xdc;
    pub const FR_RESETTING: u64 = 0xe0;
    pub const CAPS: u64 = 0xe8;
}

/// The image file: an 11-word header, the data-memory image, the code image.
pub const IMAGE_HEADER: [u32; 11] = [
    0x8535_BF20, 0x8E56_40A3, 0xA4EA_A098, 0x2C1B_6DF2, 0x1A, 2, 0, 0x4_0000, 0x802C, 0x8000, 0x2C,
];
pub const IMAGE_BYTES: u64 = 0x2C + 0x8000 + 0x4_0000;
/// File offset of the image's tag: "ATAG", [`MAGIC`], [`VERSION`], !"ATAG".
pub const IMAGE_TAG_OFF: u64 = 0x2C + 0x8000 + 0x100;
pub const IMAGE_TAG_WORD: u32 = 0x4741_5441;
/// The image's name in the directory the runtime loads engine images from.
pub const IMAGE_NAME: &str = "eng_gaudium_nic";

#[cfg(test)]
mod tests {
    use super::*;

    fn header() -> String {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../firmware/nic-core/fw/nicfw.h");
        std::fs::read_to_string(p).expect("read nicfw.h")
    }

    fn define(h: &str, name: &str) -> u64 {
        for line in h.lines() {
            let mut f = line.split_whitespace();
            if f.next() == Some("#define") && f.next() == Some(name) {
                let v = f.next().expect("value").trim_end_matches('u');
                return match v.strip_prefix("0x") {
                    Some(x) => u64::from_str_radix(x, 16).expect("hex"),
                    None => v.parse().expect("decimal"),
                };
            }
        }
        panic!("nicfw.h has no {name}");
    }

    #[test]
    fn constants_equal_the_firmware_header() {
        let h = header();
        let pairs: &[(&str, u64)] = &[
            ("NICFW_BLOCK_OFF", BLOCK_OFF),
            ("NICFW_MAGIC", MAGIC as u64),
            ("NICFW_VERSION", VERSION as u64),
            ("NICFW_CAP_RADAR_WIDE", CAP_RADAR_WIDE as u64),
            ("NICFW_CAP_RADAR_PACKED", CAP_RADAR_PACKED as u64),
            ("NICFW_CAPS", CAPS as u64),
            ("NICFW_ST_RUN", ST_RUN as u64),
            ("NICFW_ST_FAULT", ST_FAULT as u64),
            ("NICFW_ARC_RADAR", ARC_RADAR as u64),
            ("NICFW_ARC_PROBES", ARC_PROBES as u64),
            ("NICFW_ARC_WATCHDOG", ARC_WATCHDOG as u64),
            ("NICFW_ROLE_WATCHDOG", ROLE_WATCHDOG as u64),
            ("NICFW_REQ_WD_CONFIG", REQ_WD_CONFIG as u64),
            ("NICFW_REQ_WD_SCAN", REQ_WD_SCAN as u64),
            ("NICFW_MAX_WD_ELEMS", MAX_WD_ELEMS),
            ("NICFW_WS_TAP_LO", WS_TAP_LO as u64),
            ("NICFW_WS_TAP_HI", WS_TAP_HI as u64),
            ("NICFW_WS_ROWS", WS_ROWS as u64),
            ("NICFW_WR_BAD", WR_BAD as u64),
            ("NICFW_WR_ROW", WR_ROW as u64),
            ("NICFW_WR_ELEM", WR_ELEM as u64),
            ("NICFW_WR_BITS", WR_BITS as u64),
            ("NICFW_WR_NONE", WR_NONE as u64),
            ("NICFW_ARC_RECORDER", ARC_RECORDER as u64),
            ("NICFW_ROLE_RECORDER", ROLE_RECORDER as u64),
            ("NICFW_REQ_FR_START", REQ_FR_START as u64),
            ("NICFW_REQ_FR_READ", REQ_FR_READ as u64),
            ("NICFW_FR_SETS", FR_SETS),
            ("NICFW_FR_SM_BASE", FR_SM_BASE as u64),
            ("NICFW_FR_SET_STRIDE", FR_SET_STRIDE as u64),
            ("NICFW_FR_MME_OFF", FR_MME_OFF as u64),
            ("NICFW_FR_TPC_OFF", FR_TPC_OFF as u64),
            ("NICFW_FR_EDMA_OFF", FR_EDMA_OFF as u64),
            ("NICFW_FR_COUNT_MASK", FR_COUNT_MASK as u64),
            ("NICFW_FR_BUCKETS", FR_BUCKETS as u64),
            ("NICFW_FR_BUCKET_STEP", FR_BUCKET_STEP),
            ("NICFW_FR_REC_WORDS", FR_REC_WORDS as u64),
            ("NICFW_FR_RING", FR_RING),
            ("NICFW_FR_READ_MAX", FR_READ_MAX),
            ("NICFW_FR_RES_HEAD", FR_RES_HEAD as u64),
            ("NICFW_FRR_SEQ", FRR_SEQ as u64),
            ("NICFW_FRR_SET", FRR_SET as u64),
            ("NICFW_FRR_T_START", FRR_T_START as u64),
            ("NICFW_FRR_T_LAST", FRR_T_LAST as u64),
            ("NICFW_FRR_T_RESET", FRR_T_RESET as u64),
            ("NICFW_FRR_T_DONE", FRR_T_DONE as u64),
            ("NICFW_FRR_MME", FRR_MME as u64),
            ("NICFW_FRR_TPC", FRR_TPC as u64),
            ("NICFW_FRR_EDMA", FRR_EDMA as u64),
            ("NICFW_FRR_SAMPLES", FRR_SAMPLES as u64),
            ("NICFW_FRR_FLAGS", FRR_FLAGS as u64),
            ("NICFW_FRR_BUCKET0", FRR_BUCKET0 as u64),
            ("NICFW_FRS_WRITTEN", FRS_WRITTEN as u64),
            ("NICFW_FRS_FIRST", FRS_FIRST as u64),
            ("NICFW_FRS_COUNT", FRS_COUNT as u64),
            ("NICFW_FRS_PASSES", FRS_PASSES as u64),
            ("NICFW_ARC_OBSERVER", ARC_OBSERVER as u64),
            ("NICFW_ROLE_OBSERVER", ROLE_OBSERVER as u64),
            ("NICFW_REQ_OBS_CONFIG", REQ_OBS_CONFIG as u64),
            ("NICFW_REQ_OBS_STEP", REQ_OBS_STEP as u64),
            ("NICFW_OBS_ROUTES", OBS_ROUTES as u64),
            ("NICFW_OBS_DENSE", OBS_DENSE as u64),
            ("NICFW_OBS_LAYERS", OBS_LAYERS as u64),
            ("NICFW_OBS_ROWS", OBS_ROWS as u64),
            ("NICFW_OBS_STRIDE", OBS_STRIDE as u64),
            ("NICFW_OBS_CHANNELS", OBS_CHANNELS as u64),
            ("NICFW_ARC_PATCHER", ARC_PATCHER as u64),
            ("NICFW_ROLE_PATCHER", ROLE_PATCHER as u64),
            ("NICFW_REQ_STEER_CONFIG", REQ_STEER_CONFIG as u64),
            ("NICFW_REQ_STEER_CTL", REQ_STEER_CTL as u64),
            ("NICFW_REQ_STEER_STEP", REQ_STEER_STEP as u64),
            ("NICFW_MAX_STEER_LAYERS", MAX_STEER_LAYERS),
            ("NICFW_MAX_STEER_READS", MAX_STEER_READS),
            ("NICFW_MAX_STEER_LANES", MAX_STEER_LANES),
            ("NICFW_ALPHA_ONE", ALPHA_ONE as u64),
            ("NICFW_ALPHA_LIMIT", ALPHA_LIMIT as u64),
            ("NICFW_SM_OFF", SM_OFF as u64),
            ("NICFW_SM_MANUAL", SM_MANUAL as u64),
            ("NICFW_SM_AUTO", SM_AUTO as u64),
            ("NICFW_HOLD_FOREVER", HOLD_FOREVER as u64),
            ("NICFW_LANE_ALL", LANE_ALL as u64),
            ("NICFW_SF_BEGIN", SF_BEGIN as u64),
            ("NICFW_SF_RULE", SF_RULE as u64),
            ("NICFW_SC_BUF_LO", SC_BUF_LO as u64),
            ("NICFW_SC_BUF_HI", SC_BUF_HI as u64),
            ("NICFW_SC_BUF_BYTES", SC_BUF_BYTES as u64),
            ("NICFW_SC_LAYERS", SC_LAYERS as u64),
            ("NICFW_SC_HIDDEN", SC_HIDDEN as u64),
            ("NICFW_SC_X_BASE", SC_X_BASE as u64),
            ("NICFW_SC_TRIGGER", SC_TRIGGER as u64),
            ("NICFW_SC_THR_ON", SC_THR_ON as u64),
            ("NICFW_SC_THR_OFF", SC_THR_OFF as u64),
            ("NICFW_SC_ALPHA", SC_ALPHA as u64),
            ("NICFW_SC_RAMP", SC_RAMP as u64),
            ("NICFW_SC_HOLD", SC_HOLD as u64),
            ("NICFW_SC_LANES", SC_LANES as u64),
            ("NICFW_SC_READS", SC_READS as u64),
            ("NICFW_SC_READ_THR", SC_READ_THR as u64),
            ("NICFW_SF_READ_SHIFT", SF_READ_SHIFT as u64),
            ("NICFW_SS_TAPS", SS_TAPS as u64),
            ("NICFW_SS_ROWS", SS_ROWS as u64),
            ("NICFW_SR_ALPHA_IN", SR_ALPHA_IN as u64),
            ("NICFW_SR_ALPHA_OUT", SR_ALPHA_OUT as u64),
            ("NICFW_SR_ARMED", SR_ARMED as u64),
            ("NICFW_SR_FIRED", SR_FIRED as u64),
            ("NICFW_SR_FIRED_ALL", SR_FIRED_ALL as u64),
            ("NICFW_SR_ROWS_ALL", SR_ROWS_ALL as u64),
            ("NICFW_SR_EPOCH", SR_EPOCH as u64),
            ("NICFW_SR_HEAD", SR_HEAD as u64),
            ("NICFW_SR_CELL_WORDS", SR_CELL_WORDS as u64),
            ("NICFW_SR_NORM_SHIFT", SR_NORM_SHIFT as u64),
            ("NICFW_CT_BYTES", CT_BYTES),
            ("NICFW_CT_MAGIC_WORD", CT_MAGIC_WORD as u64),
            ("NICFW_CT_LIVE", CT_LIVE as u64),
            ("NICFW_CT_EPOCH", CT_EPOCH as u64),
            ("NICFW_CT_MAGIC", CT_MAGIC as u64),
            ("NICFW_CT_LANES", CT_LANES as u64),
            ("NICFW_CT_SLOT0", CT_SLOT0 as u64),
            ("NICFW_CT_SLOT_WORDS", CT_SLOT_WORDS as u64),
            ("NICFW_CTS_SEQ", CTS_SEQ as u64),
            ("NICFW_CTS_ALPHA", CTS_ALPHA as u64),
            ("NICFW_ROLE_IDLE", ROLE_IDLE as u64),
            ("NICFW_ROLE_RADAR", ROLE_RADAR as u64),
            ("NICFW_ROLE_PROBES", ROLE_PROBES as u64),
            ("NICFW_HS_DONE", HS_DONE as u64),
            ("NICFW_REQ_PING", REQ_PING as u64),
            ("NICFW_REQ_STOP", REQ_STOP as u64),
            ("NICFW_REQ_RADAR_CONFIG", REQ_RADAR_CONFIG as u64),
            ("NICFW_REQ_RADAR_CHUNK", REQ_RADAR_CHUNK as u64),
            ("NICFW_REQ_RADAR_SCORE", REQ_RADAR_SCORE as u64),
            ("NICFW_REQ_PROBE_CONFIG", REQ_PROBE_CONFIG as u64),
            ("NICFW_REQ_PROBE_STEP", REQ_PROBE_STEP as u64),
            ("NICFW_OK", OK as u64),
            ("NICFW_REFUSED_ARG", REFUSED_ARG as u64),
            ("NICFW_REFUSED_KIND", REFUSED_KIND as u64),
            ("NICFW_REFUSED_STATE", REFUSED_STATE as u64),
            ("NICFW_WIN_MISMATCH", WIN_MISMATCH as u64),
            ("NICFW_REFUSED_ROLE", REFUSED_ROLE as u64),
            ("NICFW_WIN_SPAN", WIN_SPAN),
            ("NICFW_WIN_MSB_MASK", WIN_MSB_MASK as u64),
            ("NICFW_WIN_MSB_BITS", WIN_MSB_BITS as u64),
            ("NICFW_PARAM_OFF", PARAM_OFF),
            ("NICFW_PARAM_WORDS", PARAM_WORDS),
            ("NICFW_RESULT_OFF", RESULT_OFF),
            ("NICFW_RESULT_WORDS", RESULT_WORDS),
            ("NICFW_DCCM_BYTES", DCCM_BYTES),
            ("NICFW_MAX_KV_HEADS", MAX_KV_HEADS),
            ("NICFW_MAX_ROW_ELEMS", MAX_ROW_ELEMS),
            ("NICFW_MAX_CHUNKS", MAX_CHUNKS),
            ("NICFW_MAX_PIECES", MAX_PIECES),
            ("NICFW_MAX_CHUNK_POS", MAX_CHUNK_POS),
            ("NICFW_DEF_CHUNK_POS", DEF_CHUNK_POS),
            ("NICFW_MAX_GQ", MAX_GQ),
            ("NICFW_MAX_ROWS", MAX_ROWS),
            ("NICFW_MAX_STEP_ROWS", MAX_STEP_ROWS),
            ("NICFW_MAX_PROBES", MAX_PROBES),
            ("NICFW_MAX_HIDDEN", MAX_HIDDEN),
            ("NICFW_EXP_PAD", EXP_PAD),
            ("NICFW_ACC_MAX_SHIFT", ACC_MAX_SHIFT as u64),
            ("NICFW_STEP_MAX_SHIFT", STEP_MAX_SHIFT as u64),
            ("NICFW_X_MAX_SHIFT", X_MAX_SHIFT as u64),
            ("NICFW_X_LIMIT", X_LIMIT as u64),
            ("NICFW_S8_LIMIT", S8_LIMIT as u64),
            ("NICFW_RC_SUM_LO", RC_SUM_LO as u64),
            ("NICFW_RC_SUM_HI", RC_SUM_HI as u64),
            ("NICFW_RC_SUM_BYTES", RC_SUM_BYTES as u64),
            ("NICFW_RC_NKV", RC_NKV as u64),
            ("NICFW_RC_DH", RC_DH as u64),
            ("NICFW_RC_ELEM_BYTES", RC_ELEM_BYTES as u64),
            ("NICFW_RC_CHUNK_CAP", RC_CHUNK_CAP as u64),
            ("NICFW_RC_K_BASE", RC_K_BASE as u64),
            ("NICFW_RC_GQ", RC_GQ as u64),
            ("NICFW_RC_CHUNK_POS", RC_CHUNK_POS as u64),
            ("NICFW_RC_PACKED", RC_PACKED as u64),
            ("NICFW_RC_HX", RC_HX as u64),
            ("NICFW_RC_LUT", RC_LUT as u64),
            ("NICFW_RP_WORDS", RP_WORDS as u64),
            ("NICFW_RP_WORDS_PACKED", RP_WORDS_PACKED as u64),
            ("NICFW_RS_Q_LO", RS_Q_LO as u64),
            ("NICFW_RS_Q_HI", RS_Q_HI as u64),
            ("NICFW_RS_ROWS", RS_ROWS as u64),
            ("NICFW_PC_W_LO", PC_W_LO as u64),
            ("NICFW_PC_W_HI", PC_W_HI as u64),
            ("NICFW_PC_W_BYTES", PC_W_BYTES as u64),
            ("NICFW_PC_PROBES", PC_PROBES as u64),
            ("NICFW_PC_HIDDEN", PC_HIDDEN as u64),
            ("NICFW_PC_X_BASE", PC_X_BASE as u64),
            ("NICFW_PS_TAP_LO", PS_TAP_LO as u64),
            ("NICFW_PS_TAP_HI", PS_TAP_HI as u64),
            ("NICFW_PS_ROWS", PS_ROWS as u64),
        ];
        for (name, mine) in pairs {
            assert_eq!(define(&h, name), *mine, "{name}");
        }
    }

    #[test]
    fn block_offsets_equal_the_firmware_header() {
        // the struct's fields carry their offset in a comment: `uint32_t name; /* 0x.. */`
        let h = header();
        let off = |field: &str| -> u64 {
            for line in h.lines() {
                let t = line.trim();
                if let Some(rest) = t.strip_prefix("uint32_t ") {
                    let name = rest.split([';', '[']).next().unwrap();
                    if name == field {
                        let c = t.split("/* 0x").nth(1).expect("offset comment");
                        return u64::from_str_radix(c.split_whitespace().next().unwrap(), 16).unwrap();
                    }
                }
            }
            panic!("no field {field}");
        };
        for (field, mine) in [
            ("magic", block::MAGIC),
            ("version", block::VERSION),
            ("state", block::STATE),
            ("heartbeat", block::HEARTBEAT),
            ("arc_num", block::ARC_NUM),
            ("role", block::ROLE),
            ("configured", block::CONFIGURED),
            ("f_ecr", block::F_ECR),
            ("f_eret", block::F_ERET),
            ("f_efa", block::F_EFA),
            ("req_seq", block::REQ_SEQ),
            ("req_kind", block::REQ_KIND),
            ("req_a0", block::REQ_A0),
            ("req_a1", block::REQ_A1),
            ("ack_seq", block::ACK_SEQ),
            ("ack_status", block::ACK_STATUS),
            ("ack_value", block::ACK_VALUE),
            ("hs_state", block::HS_STATE),
            ("ack_extra", block::ACK_EXTRA),
            ("req_a2", block::REQ_A2),
            ("req_a3", block::REQ_A3),
            ("saturated", block::SATURATED),
            ("fr_written", block::FR_WRITTEN),
            ("fr_passes", block::FR_PASSES),
            ("fr_active", block::FR_ACTIVE),
            ("fr_resetting", block::FR_RESETTING),
            ("caps", block::CAPS),
        ] {
            assert_eq!(off(field), mine, "{field}");
        }
    }

    #[test]
    fn areas_do_not_overlap() {
        assert!(BLOCK_OFF + block::CAPS + 4 <= 0x800, "the control block ends before the stack");
        // the recorder's records, after its read header, fit the result area
        assert!(FR_RES_HEAD as u64 + FR_READ_MAX * FR_REC_WORDS as u64 <= RESULT_WORDS);
        assert!(FRR_BUCKET0 + FR_BUCKETS <= FR_REC_WORDS);
        assert!(FR_RING.is_power_of_two());
        assert!(PARAM_OFF + 4 * PARAM_WORDS <= RESULT_OFF);
        assert!(RESULT_OFF + 4 * RESULT_WORDS <= DCCM_BYTES);
        assert!(RC_LUT + 256 <= PARAM_WORDS as usize);
        assert!(MAX_PIECES as usize * RP_WORDS <= PARAM_WORDS as usize);
        assert!(MAX_PIECES as usize * RP_WORDS_PACKED <= PARAM_WORDS as usize);
        assert!(RC_PACKED < RC_HX && RC_HX + MAX_KV_HEADS as usize <= RC_LUT);
        assert!(WS_ROWS + MAX_ROWS as usize <= PARAM_WORDS as usize);
        assert!(WR_BITS < RESULT_WORDS as usize);
        // the patcher: a step's addresses end where its rows start, both fit the parameters; the
        // two slots of the control table fit it, each holding every lane's dose
        assert_eq!(SS_ROWS, SS_TAPS + 2 * MAX_STEER_LAYERS as usize);
        assert!(SS_ROWS + MAX_ROWS as usize <= PARAM_WORDS as usize);
        assert!(SC_READ_THR + MAX_STEER_READS as usize <= PARAM_WORDS as usize);
        // a reading's number + 1 lies above every flag of a step
        assert!(SF_RULE < 1 << SF_READ_SHIFT);
        assert!(SR_EPOCH < SR_HEAD && SR_HEAD + SR_CELL_WORDS <= RESULT_WORDS as usize);
        assert!(CTS_ALPHA + MAX_STEER_LANES as usize <= CT_SLOT_WORDS);
        assert!(4 * (CT_SLOT0 + 2 * CT_SLOT_WORDS) as u64 <= CT_BYTES);
        assert!(CT_LANES < CT_SLOT0);
    }
}
