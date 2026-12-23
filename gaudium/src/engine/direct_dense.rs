//! Dense projections of the Direct engines, shared by the model families, in BF16 or with FP8-143
//! operands (exponent bias 7, the scales left to the kernels before and after) and a BF16 result:
//! `C[M, N] = A[M, K] B[N, K]^T` with the weight B in the checkpoint's `[N, K]` order, each
//! output reduced over the whole K once and stored once, on the matrix engine's packed walks.
//!
//! The walk depends on the row count only: whole 256-row panels up to 1,024 rows take the
//! panel walk, other counts up to 256 the long walk, repeated across up to 32,768 columns for
//! 16 rows or fewer ([`repeats`]). A product that cannot take its walk is refused, never run on a
//! slower one. A row's result does not depend on how many rows share the product.
use g2cf_exec::{arena::Span, packets::dag::Operation};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Fp8Matrix, Gemm, LayoutError, MAX_M};

/// Widest column group of the repeated long walk.
const REPEAT_COLUMNS: u32 = 32768;
/// Fewest columns the long walk repeats over: a narrower product is one or two column blocks.
const REPEAT_FROM: u32 = 2048;
/// Lines of A a port of the matrix engine holds through a repeated walk, which gives each of its
/// two ports half of the rows (`Gemm::with_repeated_nk`).
const PORT_LINES: u32 = 2176;

/// Whether the packed walks take K and N: K in `128..=32768` and N in `128..=262144`, both by
/// 128. A width outside that runs zero-padded or on another walk.
// TODO(rusty-bends-overhaul): fits(k, n) implies bf16_nk(m, k, n, ..) is accepted for every
// m in 1..=256 and every m in {256, 512, 768, 1024} on dense aligned views.
#[cfg(test)]
pub(crate) const fn fits(k: u32, n: u32) -> bool {
    k >= 128 && k <= 32768 && k.is_multiple_of(128) && n >= 128 && n <= 262_144 && n.is_multiple_of(128)
}

/// Whether the long walk of `m` rows of `k` elements of `el` bytes repeats over its columns.
// TODO(rusty-bends-overhaul): repeats(m, k, n, el) holds exactly when with_repeated_nk accepts the
// dense aligned product, for every k and n that fits() takes.
const fn repeats(m: u32, k: u32, n: u32, el: u32) -> bool {
    m <= 16 && n >= REPEAT_FROM && m.div_ceil(2) * (k * el / 128) <= PORT_LINES
}

/// Whether `m` rows take the panel walk.
pub(crate) const fn panel(m: u32) -> bool {
    m >= 256 && m <= 1024 && m.is_multiple_of(256)
}

fn view(s: Span, pitch: u32) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), pitch)
}

/// An FP8-143 view at exponent bias 7, the one the packed walks are qualified with.
fn codes(s: Span, pitch: u32) -> Fp8Matrix {
    Fp8Matrix::new(s.address(), s.bytes(), pitch, 7)
}

/// Plans one product over dense BF16 views: A `[m][k]`, B `[n][k]`, C `[m][n]`.
pub(crate) fn bf16_nk(m: u32, k: u32, n: u32, [a, b, c]: [Span; 3]) -> Result<Gemm, LayoutError> {
    let (a, b, c) = (view(a, k), view(b, k), view(c, n));
    walk(if panel(m) { Gemm::bf16_panel_nk(m, k, n, a, b, c)? } else { Gemm::bf16_long_nk(m, k, n, a, b, c)? })
}

/// [`bf16_nk`] with A and B in FP8-143.
pub(crate) fn fp8_nk(m: u32, k: u32, n: u32, [a, b, c]: [Span; 3]) -> Result<Gemm, LayoutError> {
    let (a, b, c) = (codes(a, k), codes(b, k), view(c, n));
    walk(if panel(m) { Gemm::fp8_143_panel_nk(m, k, n, a, b, c)? } else { Gemm::fp8_143_long_nk(m, k, n, a, b, c)? })
}

/// The traversal of a panel or long product of `m` rows and `n` columns.
fn walk(g: Gemm) -> Result<Gemm, LayoutError> {
    let [m, k, n] = g.dimensions();
    if panel(m) {
        let height = if m.is_multiple_of(512) { 512 } else { 256 };
        // The last column block clips to N.
        g.with_panel_walk(height, n.next_multiple_of(512).min(REPEAT_COLUMNS), false).ok_or(LayoutError::Columns)
    } else if repeats(m, k, n, g.input().bytes()) {
        g.with_repeated_nk(REPEAT_COLUMNS).ok_or(LayoutError::Columns)
    } else {
        Ok(g)
    }
}

/// One attention product with a direct FP32 store: A `[m][k]`, B `[n][k]` (Nk) or `[k][n]`
/// (Kn), C `[m][n]`, dense. A row walk that fits is taken; a height the matrix engine refuses
/// whole runs in blocks of [`MAX_M`] rows.
pub(crate) fn f32_rows(m: u32, k: u32, n: u32, layout: BLayout, [a, b, c]: [Span; 3]) -> Result<Vec<Operation>, LayoutError> {
    let pitch_b = if layout == BLayout::Nk { k } else { n };
    let one = |m: u32, a: Span, c: Span| -> Result<Fp32Gemm, LayoutError> {
        let g = Fp32Gemm::new(m, k, n, layout, view(a, k), view(b, pitch_b), Fp32Matrix::new(c.address(), c.bytes(), n))?;
        Ok(g.with_row_loop().or_else(|| g.with_tall_rows()).unwrap_or(g))
    };
    if let Ok(g) = one(m, a, c) {
        return Ok(vec![Operation::Fp32(g)]);
    }
    let (row_a, row_c) = (u64::from(k) * 2, u64::from(n) * 4);
    let mut out = Vec::with_capacity(m.div_ceil(MAX_M) as usize);
    for first in (0..m).step_by(MAX_M as usize) {
        let rows = (m - first).min(MAX_M);
        let part = |s: Span, row: u64| s.subspan(u64::from(first) * row, u64::from(rows) * row).map_err(|_| LayoutError::Capacity);
        out.push(Operation::Fp32(one(rows, part(a, row_a)?, part(c, row_c)?)?));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    fn spans(m: u32, k: u32, n: u32) -> [Span; 3] {
        let a = u64::from(m) * u64::from(k) * 2;
        let b = u64::from(n) * u64::from(k) * 2;
        let c = u64::from(m) * u64::from(n) * 2;
        let s = Arena::hbm(0x1001_6000_8000_0000, (a + b + c).next_multiple_of(4096)).unwrap().backing();
        [s.subspan(0, a).unwrap(), s.subspan(a, b).unwrap(), s.subspan(a + b, c).unwrap()]
    }

    #[test]
    fn an_fp8_product_takes_the_walk_of_its_bf16_twin() {
        for (k, n) in [(4096, 4096), (6656, 19968), (15360, 4096), (8192, 5120)] {
            for m in [1, 2, 16, 17, 64, 256, 512] {
                let half = |s: Span| s.subspan(0, s.bytes() / 2).unwrap();
                let s = spans(m, k, n);
                let q = fp8_nk(m, k, n, [half(s[0]), half(s[1]), s[2]]).unwrap_or_else(|e| panic!("{m}x{k}x{n}: {e:?}"));
                assert_eq!(q.tile_count(), bf16_nk(m, k, n, s).unwrap().tile_count(), "{m}x{k}x{n}");
            }
        }
    }

    #[test]
    fn every_row_count_of_a_step_and_a_tile_plans() {
        for (k, n) in [(4096, 4096), (4096, 15360), (3840, 15360), (15360, 3840), (3840, 2048), (4096, 262_144), (3840, 262_144), (5376, 21504), (21504, 5376), (19968, 6656), (8192, 5376), (1536, 256)] {
            assert!(fits(k, n));
            for m in 1..=17 {
                let [a, b, c] = spans(m, k, n);
                let g = Gemm::bf16_long_nk(m, k, n, view(a, k), view(b, k), view(c, n)).unwrap();
                assert_eq!(g.with_repeated_nk(REPEAT_COLUMNS).is_some(), repeats(m, k, n, 2), "{m}x{k}x{n}");
                let g = Gemm::fp8_143_long_nk(m, k, n, codes(a, k), codes(b, k), view(c, n)).unwrap();
                assert_eq!(g.with_repeated_nk(REPEAT_COLUMNS).is_some(), repeats(m, k, n, 1), "FP8 {m}x{k}x{n}");
            }
            for m in [1, 2, 16, 17, 64, 256, 512, 1024] {
                let g = bf16_nk(m, k, n, spans(m, k, n)).unwrap_or_else(|e| panic!("{m}x{k}x{n}: {e:?}"));
                // One activation of each engine pair covers up to 32,768 columns of a row block.
                if panel(m) {
                    let height = if m.is_multiple_of(512) { 512 } else { 256 };
                    assert_eq!(g.tile_count(), m / height * n.div_ceil(REPEAT_COLUMNS), "{m}x{k}x{n}");
                }
            }
        }
        assert!(!fits(3900, 4096) && !fits(4096, 3900) && !fits(4096, 0) && !fits(0, 4096));
    }

    fn f32_spans(m: u32, k: u32, n: u32) -> [Span; 3] {
        let a = u64::from(m) * u64::from(k) * 2;
        let b = u64::from(n) * u64::from(k) * 2;
        let c = u64::from(m) * u64::from(n) * 4;
        let s = Arena::hbm(0x1001_6000_8000_0000, (a + b + c).next_multiple_of(4096)).unwrap().backing();
        [s.subspan(0, a).unwrap(), s.subspan(a, b).unwrap(), s.subspan(a + b, c).unwrap()]
    }

    #[test]
    fn attention_products_of_every_gemma_4_size_plan() {
        // (rows, head width, keys): steps and tiles against a ring or a chunk.
        for (m, dh, keys) in [(2, 256, 2048), (16, 512, 4096), (1024, 256, 2048), (8192, 512, 4096), (4096, 512, 4096), (4096, 256, 1024)] {
            let qk = f32_rows(m, dh, keys, BLayout::Nk, f32_spans(m, dh, keys)).unwrap_or_else(|e| panic!("qk {m} {dh} {keys}: {e:?}"));
            let pv = f32_rows(m, keys, dh, BLayout::Kn, f32_spans(m, keys, dh)).unwrap_or_else(|e| panic!("pv {m} {dh} {keys}: {e:?}"));
            assert!(!qk.is_empty() && !pv.is_empty());
        }
    }
}
