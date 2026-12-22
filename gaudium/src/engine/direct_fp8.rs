//! FP8-143 pieces shared by the Direct engines: matrix views, the static
//! activation cast and the tables that feed the cast and the per-channel
//! scale after an FP8 product.
//!
//! An FP8 site is cast once with its power-of-two scale `cs`. A product of
//! the cast codes and per-channel FP8 weights is scaled back by `sa * sB[n]`.
//! Every factor is a power of two, so each table entry is an exact BF16.
use g2cf_exec::{
    arena::Span,
    kernel::Kernel,
    tpc::{
        native::quant::{Operation, Plan},
        IndexSpace,
    },
};
use g2cf_mme_desc::Fp8Matrix;

type Result<T> = std::result::Result<T, String>;

/// The E4M3 exponent bias of every Direct FP8 operand.
pub(crate) const FP8_BIAS: u8 = 7;
/// Cast vector widths, widest first.
const LANES: [u32; 5] = [4096, 2048, 1024, 512, 256];
const TPC_ENGINES: u32 = 24;

/// An FP8-143 matrix view with `pitch` elements per row.
pub(crate) fn fp8(b: Span, pitch: u32) -> Fp8Matrix {
    Fp8Matrix::new(b.address(), b.bytes(), pitch, FP8_BIAS)
}

// TODO(rusty-bends-overhaul): the cast's complete vectors exactly cover the input.
/// How the site cast walks `{k, rows}`: as `vectors` dense rows of `lanes` elements, a box of
/// `box_rows` of them per TPC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CastShape {
    pub lanes: u32,
    pub vectors: u32,
    pub box_rows: u32,
}

impl CastShape {
    /// The widest cast vector that divides `k`. The cast scale is one value, so any division of
    /// the activation into equal vectors gives the same codes.
    pub(crate) fn of(rows: u32, k: u32) -> Result<Self> {
        let lanes = LANES
            .into_iter()
            .find(|&l| k != 0 && k.is_multiple_of(l))
            .ok_or_else(|| format!("activation width {k} is not a positive multiple of 256"))?;
        let vectors = (k / lanes)
            .checked_mul(rows)
            .filter(|&v| v != 0)
            .ok_or_else(|| format!("cast of {rows} rows of {k} is empty or too large"))?;
        Ok(Self {
            lanes,
            vectors,
            box_rows: vectors.div_ceil(TPC_ENGINES),
        })
    }

    /// One point per vector, a box of `box_rows` per TPC.
    pub(crate) fn space(&self) -> IndexSpace {
        IndexSpace {
            base: [0; 5],
            grid: [1, self.vectors, 1, 1, 1],
            box_size: [1, self.box_rows, 1, 1, 1],
            first_tpc: 0,
        }
    }

    /// The input and output views `{lanes, vectors}`. The scale view is `{lanes}`.
    pub(crate) fn dims(&self) -> [u32; 2] {
        [self.lanes, self.vectors]
    }
}

/// The native BF16 -> FP8 cast of `lanes`-wide vectors and its code.
/// The cast never needs the H6 coefficient table.
pub(crate) fn cast_kernel(lanes: u32) -> Result<(Plan, Vec<u8>)> {
    let p = Plan {
        kernel: Operation::Bf16Quant,
        lanes,
        unroll: 1,
    };
    let code = p.emit().map_err(|e| format!("native cast {lanes}: {e:?}"))?;
    let k = p
        .authenticate(Kernel::binary(&code).map_err(|e| format!("native cast {lanes}: {e:?}"))?)
        .map_err(|e| format!("native cast {lanes}: {e:?}"))?;
    if k.needs_h6() {
        return Err("native cast H6".into());
    }
    Ok((p, code))
}

// TODO(rusty-bends-overhaul): every table entry is a positive normal power of
// two, so BF16 holds it exactly and the scaled product rounds only once.
/// BF16 bytes of positive, normal powers of two.
pub(crate) fn encode(values: impl Iterator<Item = f32>) -> Result<Vec<u8>> {
    let mut out = vec![];
    for x in values {
        let v = x.to_bits();
        if !x.is_normal() || x <= 0.0 || v & 0x7fffff != 0 {
            return Err("unrepresentable FP8 scale".into());
        }
        out.extend_from_slice(&((v >> 16) as u16).to_le_bytes())
    }
    Ok(out)
}

/// The Direct constant holding the cast vector of the scale tensor `cs`.
pub(crate) fn cast_name(cs: &str) -> String {
    format!("#cast.{cs}")
}

/// The Direct constant holding the per-channel table of FP8 weight `w`.
pub(crate) fn table_name(w: &str) -> String {
    format!("#table.{w}")
}

/// The scale tensor or weight a Direct constant derives from.
pub(crate) fn table_source(name: &str) -> Option<&str> {
    name.strip_prefix("#table.").or_else(|| name.strip_prefix("#cast."))
}

/// The cast's broadcast table: `lanes` copies of the site scale `cs`.
pub(crate) fn cast_table(cs: f32, lanes: u32) -> Result<Vec<u8>> {
    encode(std::iter::repeat_n(cs, lanes as usize))
}

/// The per-channel table after an FP8 product: `sa * sB[n]` for each column.
pub(crate) fn channel_table(sa: f32, columns: &[f32]) -> Result<Vec<u8>> {
    encode(columns.iter().map(|s| s * sa))
}

/// The little-endian FP32 powers of two of a scale tensor.
pub(crate) fn scales(data: &[u8]) -> Result<Vec<f32>> {
    let (words, rest) = data.as_chunks::<4>();
    if !rest.is_empty() || words.is_empty() {
        return Err("invalid scale length".into());
    }
    words
        .iter()
        .map(|b| {
            let x = f32::from_le_bytes(*b);
            if !x.is_normal() || x <= 0.0 || x.to_bits() & 0x7fffff != 0 {
                return Err(format!("non-binary scale: {x}"));
            }
            Ok(x)
        })
        .collect()
}

/// The pinned per-channel scale after a full-K FP8 product: `y = x * s` for
/// each column, one BF16 multiply per element (`direct_chscale_gaudi2.c`).
pub(crate) const CHSCALE_FILE: &str = "direct_chscale_gaudi2.o";
pub(crate) const CHSCALE_PIN: &str = "a0b08a7521498eb5716d4b5bbbab5c177ba5403e349026a33b014f6bd1b0e4f2ff27cd127f139f525197cc6aca79c2db";

/// One point per 128 columns, the box rounded up to a power of two so the
/// whole product takes at most one round of 24 cores.
pub(crate) fn chscale_space(columns: u32) -> Result<IndexSpace> {
    if columns == 0 || !columns.is_multiple_of(128) {
        return Err(format!("scaled product width {columns} is not a multiple of 128"));
    }
    let points = columns / 128;
    let size = points.div_ceil(TPC_ENGINES).next_power_of_two();
    Ok(IndexSpace {
        base: [0; 5],
        grid: [points, 1, 1, 1, 1],
        box_size: [size, 1, 1, 1, 1],
        first_tpc: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn casts_take_the_widest_dividing_vector() {
        let c = CastShape::of(8, 2048).unwrap();
        assert_eq!((c.lanes, c.vectors, c.box_rows), (2048, 8, 1));
        let c = CastShape::of(64, 5120).unwrap();
        assert_eq!((c.lanes, c.vectors, c.box_rows), (1024, 320, 14));
        assert!(CastShape::of(1, 200).is_err());
        assert!(CastShape::of(0, 4096).is_err());
    }

    #[test]
    fn tables_hold_exact_powers_of_two_only() {
        assert_eq!(cast_table(4.0, 2).unwrap(), [0x80, 0x40, 0x80, 0x40]);
        assert_eq!(channel_table(0.25, &[2.0, 8.0]).unwrap(), [0x00, 0x3f, 0x00, 0x40]);
        assert!(channel_table(1.0, &[3.0]).is_err());
        assert!(cast_table(0.0, 1).is_err());
        assert!(channel_table(1.0, &[f32::MIN_POSITIVE / 2.0]).is_err());
        assert_eq!(scales(&0.5f32.to_le_bytes()).unwrap(), [0.5]);
        assert!(scales(&3f32.to_le_bytes()).is_err());
        assert!(scales(&[0; 3]).is_err());
        assert!(encode([0.0, f32::NAN].into_iter()).is_err());
        assert_eq!(encode([2.0].into_iter()).unwrap(), 0x4000u16.to_le_bytes());
    }

    #[test]
    fn channel_scale_boxes_keep_one_round() {
        for (n, grid, size) in [(1024, 8, 1), (4096, 32, 2), (5120, 40, 2), (12288, 96, 4), (16384, 128, 8), (17408, 136, 8), (512, 4, 1), (2048, 16, 1), (8192, 64, 4)] {
            let s = chscale_space(n).unwrap();
            assert_eq!((s.grid[0], s.box_size[0]), (grid, size), "{n}");
            assert!(grid.div_ceil(size) <= TPC_ENGINES);
        }
        assert!(chscale_space(100).is_err());
    }
}
