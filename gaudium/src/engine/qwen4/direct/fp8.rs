//! The two FP8 programs of a Qwen4 Direct step that come from the shared
//! Direct FP8 pieces: the native activation cast and the per-channel scale
//! after an FP8 product. Both keep the contracts of `engine::direct_fp8`.
use super::{rows::dense, Program};
use crate::engine::direct_fp8::{self, CastShape};
use g2cf_exec::{
    arena::Span,
    packets::PacketError,
    tpc::{
        Element::{Bf16, Fp8_143},
        IndexSpace, KernelSpec,
        Operand::{Input, Output},
        Tensor,
    },
};

type Result<T> = std::result::Result<T, String>;

/// Emitted cast programs, one per vector width. They have no ELF file.
const CASTS: [(&str, u32); 5] = [
    ("#native_cast_4096", 4096),
    ("#native_cast_2048", 2048),
    ("#native_cast_1024", 1024),
    ("#native_cast_512", 512),
    ("#native_cast_256", 256),
];

/// The vector width of an emitted cast program.
pub(super) fn cast_lanes(file: &str) -> Option<u32> {
    CASTS.iter().find(|c| c.0 == file).map(|c| c.1)
}

// TODO(rusty-bends-overhaul): the cast reads `{lanes, vectors}` BF16 values
// and one `lanes` scale vector and writes the same extent of FP8 codes.
fn validate_cast(args: &[Tensor], scalars: &[u32], space: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([x, s, y], []) = (args, scalars) else {
        return Err(PacketError::Job);
    };
    let [lanes, vectors] = [x.size[0], x.size[1]];
    let c = CastShape::of(vectors, lanes).map_err(|_| PacketError::Job)?;
    if c.lanes != lanes || c.vectors != vectors || *space != c.space() {
        return Err(PacketError::Job);
    }
    dense(x, &[lanes, vectors], 2)?;
    dense(s, &[lanes], 2)?;
    dense(y, &[lanes, vectors], 1)
}

/// The cast of `x {k, rows}` to FP8 codes `y` with the BF16 scale vector `table`.
pub(super) fn cast(rows: u32, k: u32, x: Span, table: Span, y: Span) -> Result<(Program, Vec<Tensor>)> {
    let c = CastShape::of(rows, k)?;
    let file = CASTS
        .iter()
        .find(|f| f.1 == c.lanes)
        .ok_or("no cast width")?
        .0;
    let p = Program {
        file,
        spec: KernelSpec {
            // Authenticated from its plan, not from a pinned ELF.
            text_sha384: [0; 48],
            operands: &[Input(Bf16), Input(Bf16), Output(Fp8_143)],
            scalar_words: 0,
            validate: validate_cast,
        },
        scalars: &[],
        space: c.space(),
    };
    let dims = c.dims();
    let args = vec![
        Tensor::dense(x, &dims).map_err(|e| format!("cast input: {e:?}"))?,
        Tensor::dense(table, &dims[..1]).map_err(|e| format!("cast scale: {e:?}"))?,
        Tensor::dense(y, &dims).map_err(|e| format!("cast output: {e:?}"))?,
    ];
    Ok((p, args))
}

const ROWS: [u32; 9] = [1, 2, 4, 8, 16, 32, 64, 128, 256];

/// The channel scale built to read and overwrite one tensor (`-DIN_PLACE`).
/// A launch never lets a written view overlap another view, so the product
/// is passed once.
pub(super) const CHSCALE_IN_PLACE: &str = "direct_chscale_inplace_gaudi2.o";
pub(super) const CHSCALE_IN_PLACE_PIN: &str = "3cd8f86955bab72aa57af1a9ceb3ea54224e564d29fff9bec06bc285a360eec8689ec5792895b55f410a185db8f132de";

// TODO(rusty-bends-overhaul): one table entry per output column, and the
// product is the only written view.
fn validate_scale(args: &[Tensor], scalars: &[u32], space: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([y, s], [rows]) = (args, scalars) else {
        return Err(PacketError::Job);
    };
    let columns = y.size[0];
    if direct_fp8::chscale_space(columns).ok().as_ref() != Some(space) {
        return Err(PacketError::Job);
    }
    dense(y, &[columns, *rows], 2)?;
    dense(s, &[columns], 2)
}

/// Scale the raw product `c {columns, rows}` in place by its channel table.
pub(super) fn scale(rows: u32, columns: u32, c: Span, table: Span) -> Result<(Program, Vec<Tensor>)> {
    let at = ROWS.iter().position(|&r| r == rows).ok_or("no scale width")?;
    let p = Program {
        file: CHSCALE_IN_PLACE,
        spec: KernelSpec {
            text_sha384: const { super::abi::pin(CHSCALE_IN_PLACE_PIN) },
            operands: &[Output(Bf16), Input(Bf16)],
            scalar_words: 1,
            validate: validate_scale,
        },
        scalars: std::slice::from_ref(&ROWS[at]),
        space: direct_fp8::chscale_space(columns)?,
    };
    let view = |s, d: &[u32]| Tensor::dense(s, d).map_err(|e| format!("channel scale: {e:?}"));
    let args = vec![view(c, &[columns, rows])?, view(table, &[columns])?];
    Ok((p, args))
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::{Arena, CACHE_LINE};

    #[test]
    fn casts_and_scales_validate_their_own_views() -> Result<()> {
        let mut a = Arena::hbm(0x1001_6000_0000_0000, 1 << 30).map_err(|e| format!("{e:?}"))?;
        let mut take = |b| a.persistent(b, CACHE_LINE).map_err(|e| format!("{e:?}"));
        for rows in [1, 2, 4, 8, 64] {
            let (x, t, y) = (take(2 * 2048 * rows)?, take(2 * 2048)?, take(2048 * rows)?);
            let (p, args) = cast(rows as u32, 2048, x, t, y)?;
            assert_eq!(cast_lanes(p.file), Some(2048));
            (p.spec.validate)(&args, p.scalars, &p.space).map_err(|e| format!("{e:?}"))?;
            let (c, s) = (take(2 * 12288 * rows)?, take(2 * 12288)?);
            let (p, args) = scale(rows as u32, 12288, c, s)?;
            assert_eq!(p.scalars, [rows as u32]);
            (p.spec.validate)(&args, p.scalars, &p.space).map_err(|e| format!("{e:?}"))?;
            // A table of the wrong width is refused.
            let short = Tensor::dense(take(2 * 8192)?, &[8192]).map_err(|e| format!("{e:?}"))?;
            let bad = [args[0], short];
            assert!((p.spec.validate)(&bad, p.scalars, &p.space).is_err());
        }
        assert!(scale(3, 12288, take(2 * 12288 * 3)?, take(2 * 12288)?).is_err());
        Ok(())
    }
}
