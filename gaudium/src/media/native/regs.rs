//! Register image of one decoder core: named fields, and the check that no value was cut.
//!
//! Register numbers count 32-bit words from the start of the decoder's own register page. Field
//! positions come from the vendor's published register headers; what a value must be for a given
//! stream was measured on the card.

use super::mem::Span;

/// Words in the register image (`swreg0` to `swreg511`).
pub(super) const WORDS: usize = 512;

/// One field: register number, lowest bit, width in bits.
#[derive(Clone, Copy, Debug)]
pub(super) struct Field(pub u16, pub u8, pub u8);

pub(super) struct Regs {
    w: [u32; WORDS],
    bad: Option<(Field, i64)>,
}

impl Regs {
    pub fn new() -> Self {
        Self { w: [0; WORDS], bad: None }
    }

    /// Sets a field. A value that does not fit is remembered and refused by [`Regs::words`].
    // TODO(rusty-bends-overhaul): a field never changes a bit outside its own range, and an image
    // with a value that did not fit is never sent.
    pub fn set(&mut self, f: Field, v: u32) {
        let mask = if f.2 >= 32 { u32::MAX } else { (1 << f.2) - 1 };
        if v & !mask != 0 {
            self.bad.get_or_insert((f, i64::from(v)));
            return;
        }
        let w = &mut self.w[usize::from(f.0)];
        *w = (*w & !(mask << f.1)) | (v << f.1);
    }

    pub fn flag(&mut self, f: Field, on: bool) {
        self.set(f, u32::from(on));
    }

    /// Sets a two's complement field.
    pub fn set_signed(&mut self, f: Field, v: i32) {
        let half = 1i64 << (f.2 - 1);
        if i64::from(v) < -half || i64::from(v) >= half {
            self.bad.get_or_insert((f, i64::from(v)));
            return;
        }
        self.set(f, v as u32 & ((1u32 << f.2) - 1));
    }

    /// Sets a whole register.
    pub fn word(&mut self, reg: usize, v: u32) {
        self.w[reg] = v;
    }

    /// Points a high/low register pair at a checked piece of mapped memory.
    pub fn addr(&mut self, msb_reg: usize, s: Span) {
        self.w[msb_reg] = (s.va() >> 32) as u32;
        self.w[msb_reg + 1] = s.va() as u32;
    }

    pub fn words(&self) -> Result<&[u32; WORDS], String> {
        match self.bad {
            Some((f, v)) => Err(format!("value {v} does not fit register {} bit {} width {}", f.0, f.1, f.2)),
            None => Ok(&self.w),
        }
    }
}

macro_rules! fields {
    ($($name:ident = $r:literal, $s:literal, $w:literal;)*) => {
        $(pub(in crate::media::native) const $name: Field = Field($r, $s, $w);)*
    };
}

fields! {
    // Shared by the video codecs, or by H.264 and HEVC where the two agree.
    CLK_GATE = 2, 10, 1;
    TAB_SWAP = 2, 12, 4;
    TILED_LSB = 2, 7, 1;
    BUFFER_EMPTY_INT = 3, 2, 1;
    L2_SHAPER = 3, 3, 1;
    SLICE_DEC_DIS = 3, 6, 1;
    PIC_ORDER_COUNT = 3, 9, 1;
    WRITE_MVS = 3, 12, 1;
    FILTERING_DIS = 3, 14, 1;
    DEC_OUT_DIS = 3, 15, 1;
    PIC_TOPFIELD = 3, 19, 1;
    DEC_MODE = 3, 27, 5;
    REF_FRAMES = 4, 0, 5;
    HEIGHT_IN_CBS = 4, 6, 13;
    WIDTH_IN_CBS = 4, 19, 13;
    DEPTH_C = 8, 4, 2;
    DEPTH_Y = 8, 6, 2;
    CH_QP_OFFSET2 = 5, 14, 5;
    CH_QP_OFFSET = 5, 19, 5;
    SCALING_LIST = 5, 24, 1;
    REFIDX0_ACTIVE = 9, 14, 5;
    REFIDX1_ACTIVE = 9, 19, 5;
    HDR_SKIP_LENGTH = 9, 0, 14;
    MAX_CB_SIZE = 12, 10, 3;
    MIN_CB_SIZE = 12, 13, 3;
    INIT_QP = 13, 24, 7;
    START_CODE = 13, 31, 1;
    APF_THRESHOLD = 55, 0, 16;
    MAX_BURST = 58, 0, 8;
    BUS_WIDTH = 58, 8, 3;
    AXI_RD_ID = 58, 14, 1;
    WR_OSTD = 265, 8, 10;
    RD_OSTD = 265, 18, 10;
    WR_4K_DIS = 265, 31, 1;
    OUT_C_STRIDE = 314, 0, 16;
    OUT_Y_STRIDE = 314, 16, 16;
    PP_OUT_E = 320, 0, 1;
    PP_P010 = 320, 11, 2;
    PP_OUT_FORMAT = 322, 18, 5;
    PP_IN_FORMAT = 322, 27, 5;
    PP_C_STRIDE = 329, 0, 16;
    PP_Y_STRIDE = 329, 16, 16;
    PP_CROP_Y = 330, 0, 13;
    PP_CROP_X = 330, 16, 13;
    PP_IN_H = 331, 0, 16;
    PP_IN_W = 331, 16, 16;
    PP_OUT_H = 332, 0, 16;
    PP_OUT_W = 332, 16, 16;
}

/// H.264 only.
pub(super) mod h264 {
    use super::Field;
    fields! {
        FRAME_NUM = 7, 0, 16;
        FRAME_NUM_LEN = 7, 16, 5;
        WEIGHT_BIPRED = 7, 26, 2;
        WEIGHT_PRED = 7, 28, 1;
        DIRECT_8X8 = 7, 29, 1;
        GREY = 7, 30, 1;
        CABAC = 7, 31, 1;
        IDR = 8, 16, 1;
        MARKING_LEN = 8, 17, 11;
        TRANSFORM_8X8 = 8, 28, 1;
        REDUNDANT_COUNT = 8, 29, 1;
        FILTER_CONTROL = 8, 30, 1;
        CONST_INTRA = 8, 31, 1;
        PPS_ID = 9, 24, 8;
        IDR_PIC_ID = 12, 16, 16;
    }
}

/// HEVC only.
pub(super) mod hevc {
    use super::Field;
    fields! {
        CU_QP_DELTA = 5, 4, 1;
        CU_QP_DELTA_DEPTH = 5, 5, 6;
        TEMPORAL_MVP = 5, 11, 1;
        SIGN_HIDING = 5, 12, 1;
        EXTRA_BITS = 7, 3, 3;
        HEADER_EXTENSION = 7, 6, 1;
        TC_OFFSET = 7, 7, 5;
        BETA_OFFSET = 7, 12, 5;
        STRONG_INTRA = 7, 17, 1;
        FILTER_OVERRIDE = 7, 18, 1;
        DEPENDENT_SLICES = 7, 19, 1;
        SLICE_CHROMA_QP = 7, 20, 1;
        SAO = 7, 22, 1;
        AMP = 7, 23, 1;
        FILTER_TILE_EDGES = 7, 24, 1;
        FILTER_SLICE_EDGES = 7, 25, 1;
        WEIGHT_BIPRED = 7, 26, 1;
        WEIGHT_PRED = 7, 28, 1;
        CABAC_INIT = 7, 31, 1;
        ENTRY = 8, 16, 1;
        FILTER_CONTROL = 8, 30, 1;
        CONST_INTRA = 8, 31, 1;
        ENTROPY_SYNC = 10, 0, 1;
        TILES = 10, 1, 1;
        TILE_ROWS = 10, 12, 5;
        TILE_COLS = 10, 17, 7;
        LIST_CHANGE = 12, 0, 1;
        BYPASS = 12, 1, 1;
        TRANSFORM_SKIP = 12, 2, 1;
        PARALLEL_MERGE = 13, 0, 4;
        INTER_DEPTH = 13, 4, 3;
        INTRA_DEPTH = 13, 7, 3;
        MAX_TB = 13, 10, 3;
        MIN_TB = 13, 13, 3;
        PARTIAL_X = 20, 31, 1;
        PARTIAL_Y = 20, 30, 1;
    }
}

/// VP9 only.
pub(super) mod vp9 {
    use super::Field;
    fields! {
        // More than 8 bits a sample; the other codecs have only the depths.
        DEEP = 3, 16, 1;
        PREV_MVS = 5, 11, 1;
        INTRA = 8, 16, 1;
        TILES = 10, 1, 1;
        TILE_ROWS = 10, 12, 5;
        TILE_COLS = 10, 17, 7;
        REFERENCE_MODE = 11, 4, 2;
        HIGH_PRECISION = 11, 7, 1;
        FILTER_KIND = 11, 8, 3;
        TX_MODE = 11, 27, 3;
        SEGMENTS = 13, 0, 1;
        SEGMENT_UPDATE = 13, 1, 1;
        SEGMENT_TEMPORAL = 13, 2, 1;
        COMP_FIXED = 13, 3, 2;
        COMP_FIRST = 13, 5, 2;
        COMP_SECOND = 13, 7, 2;
        LOSSLESS = 13, 9, 1;
        SIGN_LAST = 13, 10, 1;
        Q_CHROMA_AC = 13, 11, 6;
        Q_CHROMA_DC = 13, 17, 6;
        Q_LUMA_DC = 13, 23, 6;
        LEVEL = 14, 18, 6;
        MODE_DELTA_1 = 30, 14, 7;
        MODE_DELTA_0 = 30, 21, 7;
        SHARPNESS = 30, 28, 3;
        REF_DELTA_3 = 59, 0, 7;
        REF_DELTA_2 = 59, 7, 7;
        REF_DELTA_1 = 59, 14, 7;
        REF_DELTA_0 = 59, 21, 7;
        SIGN_ALTREF = 59, 28, 1;
        SIGN_GOLDEN = 59, 29, 1;
    }
    /// The words with the values of the eight segments.
    pub const SEGMENT: [usize; 8] = [14, 15, 16, 17, 18, 19, 31, 32];
}

/// Address register pairs (the high word's register; the low word follows it).
pub(super) mod base {
    pub const OUT_Y: usize = 64;
    pub const REF_Y: usize = 66;
    pub const OUT_C: usize = 98;
    pub const REF_C: usize = 100;
    pub const OUT_MV: usize = 132;
    pub const REF_MV: usize = 134;
    pub const SEGMENTS_OUT: usize = 78;
    pub const SEGMENTS_IN: usize = 80;
    pub const TILES: usize = 166;
    pub const STREAM: usize = 168;
    pub const SCALING: usize = 170;
    pub const COUNTS: usize = 170;
    pub const PROBS: usize = 172;
    pub const TABLES: usize = 174;
    pub const TILE_EDGE_FILTER: usize = 178;
    pub const TILE_EDGE_SAO: usize = 180;
    pub const TILE_EDGE_STATE: usize = 182;
    pub const OUT_Y_TAB: usize = 189;
    pub const REF_Y_TAB: usize = 191;
    pub const OUT_C_TAB: usize = 223;
    pub const REF_C_TAB: usize = 225;
    pub const PP_Y: usize = 325;
    pub const PP_C: usize = 327;
    pub const PP_SCALER: usize = 439;
}

pub(super) const STREAM_LEN: usize = 6;
pub(super) const STREAM_BUF_LEN: usize = 258;

/// The register values every codec shares: bus set-up and the core's own time limits. The limits
/// make a core that waits for memory or for stream bits stop with a status, which the driver of
/// this module reports, long before anything outside the core would act.
pub(super) fn common(r: &mut Regs) {
    r.flag(CLK_GATE, true);
    r.flag(BUFFER_EMPTY_INT, true);
    r.flag(SLICE_DEC_DIS, true);
    r.set(MAX_BURST, 16);
    r.set(BUS_WIDTH, 2);
    r.flag(AXI_RD_ID, true);
    r.set(WR_OSTD, 64);
    r.set(RD_OSTD, 64);
    r.word(318, 0x8050_0000);
    r.word(319, 0x8050_0000);
}

/// The raster picture the output unit writes: NV12, `stride` bytes per row, no scaling.
pub(super) struct Output {
    pub luma: Span,
    pub chroma: Span,
    pub scaler: Span,
    pub stride: u32,
    /// 16-bit samples instead of 8-bit ones.
    pub deep: bool,
    pub crop_x: u32,
    pub crop_y: u32,
    pub width: u32,
    pub height: u32,
}

pub(super) fn output(r: &mut Regs, o: &Output) {
    r.flag(PP_OUT_E, true);
    r.addr(base::PP_Y, o.luma);
    r.addr(base::PP_C, o.chroma);
    r.addr(base::PP_SCALER, o.scaler);
    if o.deep {
        r.set(PP_P010, 1);
        r.set(PP_OUT_FORMAT, 1);
    }
    r.set(PP_Y_STRIDE, o.stride);
    r.set(PP_C_STRIDE, o.stride);
    // The input window and its origin count pairs of samples.
    r.set(PP_CROP_X, o.crop_x / 2);
    r.set(PP_CROP_Y, o.crop_y / 2);
    r.set(PP_IN_W, o.width / 2);
    r.set(PP_IN_H, o.height / 2);
    r.set(PP_OUT_W, o.width);
    r.set(PP_OUT_H, o.height);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_field_keeps_its_neighbours_and_refuses_what_does_not_fit() {
        let mut r = Regs::new();
        r.word(4, u32::MAX);
        r.set(HEIGHT_IN_CBS, 136);
        assert_eq!(r.words().unwrap()[4], 0xfff8_003f | 136 << 6);
        r.set_signed(CH_QP_OFFSET, -2);
        assert_eq!(r.words().unwrap()[5], 30 << 19);
        r.set(HEIGHT_IN_CBS, 1 << 13);
        assert!(r.words().is_err());
        let mut r = Regs::new();
        r.set_signed(CH_QP_OFFSET, -17);
        assert!(r.words().is_err());
    }
}
