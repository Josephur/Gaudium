//! Dense projections of the Direct engines, shared by the model families, in BF16 or with FP8-143
//! operands (exponent bias 7, the scales left to the kernels before and after) and a BF16 result:
//! `C[M, N] = A[M, K] B[N, K]^T` with the weight B in the checkpoint's `[N, K]` order, each
//! output reduced over the whole K once and stored once, on the matrix engine's packed walks.
//!
//! The walk depends on the row count only: whole 256-row panels up to 1,024 rows take the
//! panel walk, other counts up to 256 the long walk, repeated across up to 32,768 columns for
//! 16 rows or fewer ([`repeats`]). A product that cannot take its walk is refused, never run on a
//! slower one. A row's result does not depend on how many rows share the product.
use g2cf_exec::{
    arena::{self, Span, CACHE_LINE},
    packets::dag::Operation,
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Fp8Matrix, Gemm, LayoutError, MAX_M};

/// Bytes of A, B and C for one product, independent of the order of B's axes.
// TODO(proof #1217): every returned extent is the exact element count times its byte width.
pub(crate) fn operand_bytes(m: u32, k: u32, n: u32, input: u32, output: u32) -> Option<[u64; 3]> {
    let size = |x: u32, y: u32, width: u32| (u64::from(x) * u64::from(y)).checked_mul(u64::from(width));
    Some([size(m, k, input)?, size(k, n, input)?, size(m, n, output)?])
}

/// Return the first invalid operand index so each planner can report its shape and buffers.
// TODO(proof #1217): the aligned, disjoint buffers hold exactly the requested batches.
pub(crate) fn check_operands(buffers: &[Span; 3], bytes: [u64; 3], batches: u32) -> Result<(), usize> {
    for (i, &span) in buffers.iter().enumerate() {
        if !span.address().is_multiple_of(CACHE_LINE)
            || bytes[i].checked_mul(u64::from(batches)) != Some(span.bytes())
            || buffers[..i].iter().any(|other| other.overlaps(span))
        {
            return Err(i);
        }
    }
    Ok(())
}

/// A view can use fewer bytes than the distance between consecutive batches.
// TODO(proof #1217): each view starts at batch * stride without wrap and fits its parent.
pub(crate) fn operand_batch(
    buffers: &[Span; 3],
    batch: u32,
    strides: [u64; 3],
    bytes: [u64; 3],
) -> Result<[Span; 3], arena::Error> {
    let part = |i: usize| {
        let offset = strides[i].checked_mul(u64::from(batch)).ok_or(arena::Error::Capacity)?;
        buffers[i].subspan(offset, bytes[i])
    };
    Ok([part(0)?, part(1)?, part(2)?])
}

/// Widest column group of the repeated long walk.
const REPEAT_COLUMNS: u32 = 32768;
/// Widest panel of a product beside routed experts: the matrix engine of an owner that routes them
/// takes no wider one (`Gemm::requires_stock_tiling`).
pub(crate) const ROUTED_COLUMNS: u32 = 8192;
/// Fewest columns the long walk repeats over: a narrower product is one or two column blocks.
const REPEAT_FROM: u32 = 2048;
/// Lines of A a port of the matrix engine holds through a repeated walk, which gives each of its
/// two ports half of the rows (`Gemm::with_repeated_nk`).
const PORT_LINES: u32 = 2176;

/// Whether the packed walks take K and N: K in `128..=32768` and N in `128..=262144`, both by
/// 128. A width outside that runs zero-padded or on another walk.
// TODO(proof #1217): fits(k, n) implies bf16_nk(m, k, n, ..) is accepted for every
// m in 1..=256 and every m in {256, 512, 768, 1024} on dense aligned views.
pub(crate) const fn fits(k: u32, n: u32) -> bool {
    k >= 128 && k <= 32768 && k.is_multiple_of(128) && n >= 128 && n <= 262_144 && n.is_multiple_of(128)
}

/// Whether the long walk of `m` rows of `k` elements of `el` bytes repeats over its columns.
// TODO(proof #1217): repeats(m, k, n, el) holds exactly when with_repeated_nk accepts the
// dense aligned product, for every k and n that fits() takes.
const fn repeats(m: u32, k: u32, n: u32, el: u32) -> bool {
    m <= 16 && n >= REPEAT_FROM && m.div_ceil(2) * (k * el / 128) <= PORT_LINES
}

/// Most rows of the panel walk.
const PANEL_ROWS: u32 = 1024;

/// `m` rows as blocks `(first, rows)` the packed walks take: whole panels of at most
/// [`PANEL_ROWS`] rows, then the rows past the last one.
// TODO(proof #1217): the blocks partition 0..m in order.
pub(crate) fn row_blocks(m: u32) -> impl Iterator<Item = (u32, u32)> {
    let mut first = 0;
    std::iter::from_fn(move || {
        let left = m - first;
        let rows = if left < 256 { left } else { (left / 256 * 256).min(PANEL_ROWS) };
        first += rows;
        (rows > 0).then_some((first - rows, rows))
    })
}

/// `m` rows as the blocks `(first, rows)` of one weight product each: a single one where a packed walk
/// takes all rows, else those of [`row_blocks`].
// TODO(proof #1217): the blocks partition 0..m in order, and each is at most 256 rows or a panel.
pub(crate) fn product_blocks(m: u32) -> impl Iterator<Item = (u32, u32)> {
    let whole = m <= 256 || panel(m);
    (whole && m > 0).then_some((0, m)).into_iter().chain(row_blocks(if whole { 0 } else { m }))
}

/// Whether `m` rows take the panel walk.
pub(crate) const fn panel(m: u32) -> bool {
    m >= 256 && m <= PANEL_ROWS && m.is_multiple_of(256)
}

/// Rows a panel of `m` walks at a time.
const fn panel_height(m: u32) -> u32 {
    if m.is_multiple_of(512) { 512 } else { 256 }
}

fn view(s: Span, pitch: u32) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), pitch)
}

/// An FP8-143 view at exponent bias 7, the one the packed walks are qualified with.
fn codes(s: Span, pitch: u32) -> Fp8Matrix {
    Fp8Matrix::new(s.address(), s.bytes(), pitch, 7)
}

/// Plans one product over dense BF16 views: A `[m][k]`, B `[n][k]`, C `[m][n]`.
pub(crate) fn bf16_nk(m: u32, k: u32, n: u32, spans: [Span; 3]) -> Result<Gemm, LayoutError> {
    bf16_nk_by(REPEAT_COLUMNS, m, k, n, spans)
}

/// [`bf16_nk`] in panels of at most `columns` columns.
pub(crate) fn bf16_nk_by(columns: u32, m: u32, k: u32, n: u32, [a, b, c]: [Span; 3]) -> Result<Gemm, LayoutError> {
    let (a, b, c) = (view(a, k), view(b, k), view(c, n));
    walk(if panel(m) { Gemm::bf16_panel_nk(m, k, n, a, b, c)? } else { Gemm::bf16_long_nk(m, k, n, a, b, c)? }, columns)
}

/// [`bf16_nk`] of whole panels with an f32 result, which a kernel adds to other values before anything
/// is rounded.
pub(crate) fn f32_nk(m: u32, k: u32, n: u32, [a, b, c]: [Span; 3]) -> Result<Fp32Gemm, LayoutError> {
    let g = Fp32Gemm::bf16_panel_nk(m, k, n, view(a, k), view(b, k), Fp32Matrix::new(c.address(), c.bytes(), n))?;
    g.with_panel_walk(panel_height(m), n.next_multiple_of(512).min(REPEAT_COLUMNS), false).ok_or(LayoutError::Columns)
}

/// [`bf16_nk`] with A and B in FP8-143.
pub(crate) fn fp8_nk(m: u32, k: u32, n: u32, spans: [Span; 3]) -> Result<Gemm, LayoutError> {
    fp8_nk_by(REPEAT_COLUMNS, m, k, n, spans)
}

/// [`fp8_nk`] in panels of at most `columns` columns.
pub(crate) fn fp8_nk_by(columns: u32, m: u32, k: u32, n: u32, [a, b, c]: [Span; 3]) -> Result<Gemm, LayoutError> {
    let (a, b, c) = (codes(a, k), codes(b, k), view(c, n));
    walk(if panel(m) { Gemm::fp8_143_panel_nk(m, k, n, a, b, c)? } else { Gemm::fp8_143_long_nk(m, k, n, a, b, c)? }, columns)
}

/// The traversal of a panel or long product of `m` rows and `n` columns, in panels of at most
/// `columns`.
fn walk(g: Gemm, columns: u32) -> Result<Gemm, LayoutError> {
    let [m, k, n] = g.dimensions();
    if panel(m) {
        // The last column block clips to N.
        g.with_panel_walk(panel_height(m), n.next_multiple_of(512).min(columns), false).ok_or(LayoutError::Columns)
    } else if repeats(m, k, n, g.input().bytes()) {
        g.with_repeated_nk(REPEAT_COLUMNS).ok_or(LayoutError::Columns)
    } else {
        Ok(g)
    }
}

/// One attention product with a direct FP32 store: A `[m][k]`, B `[n][k]` (Nk) or `[k][n]`
/// (Kn), C `[m][n]`, dense. A row walk that fits is taken; a height the matrix engine refuses
/// whole runs in blocks of [`MAX_M`] rows.
pub(crate) fn f32_rows(m: u32, k: u32, n: u32, layout: BLayout, spans: [Span; 3]) -> Result<Vec<Operation>, LayoutError> {
    f32_product(false, m, k, n, layout, spans)
}

/// The products of FP8-143 queries `[m][k]` with keys `[n][k]` into bf16 scores `[m][n]`: one product
/// where the matrix engine's row loop takes all rows, else blocks of whole panels (at most
/// [`PANEL_ROWS`] rows), the rows past the last one by themselves. Each score is one reduction and one
/// rounding, whatever block it lies in.
// TODO(proof #1217): the blocks cover the rows once, in order.
pub(crate) fn fp8_scores(m: u32, k: u32, n: u32, [a, b, c]: [Span; 3]) -> Result<Vec<Gemm>, LayoutError> {
    let (row_a, row_c) = (u64::from(k), u64::from(n) * 2);
    if m >= PANEL_ROWS {
        // (views of too few bytes are an error of the blocks too)
        if let Some(g) = Gemm::fp8_143(m, k, n, BLayout::Nk, codes(a, k), codes(b, k), view(c, n)).ok().and_then(|g| g.with_row_loop()) {
            return Ok(vec![g]);
        }
    }
    let mut out = Vec::new();
    for (first, rows) in row_blocks(m) {
        let part = |s: Span, row: u64| s.subspan(u64::from(first) * row, u64::from(rows) * row).map_err(|_| LayoutError::Capacity);
        out.push(fp8_nk(rows, k, n, [part(a, row_a)?, b, part(c, row_c)?])?);
    }
    Ok(out)
}

/// [`f32_rows`] with A and B in FP8-143. A Kn product of 128 or 256 columns takes the walk that
/// gives each engine half of the rows.
pub(crate) fn fp8_f32_rows(m: u32, k: u32, n: u32, layout: BLayout, spans: [Span; 3]) -> Result<Vec<Operation>, LayoutError> {
    f32_product(true, m, k, n, layout, spans)
}

/// Keeps `Fp32Gemm::is_short_rows()` limited to the earlier qualified `(128, 4096, 1024 | 2048)`
/// shapes on paths not yet card-qualified for generalized 128-row short walks.
pub(crate) const fn preserve_qualified_short_rows(g: Fp32Gemm) -> Fp32Gemm {
    let [m, k, n] = g.dimensions();
    if g.is_short_rows() && !(m == 128 && k == 4096 && matches!(n, 1024 | 2048)) {
        g.without_short_rows()
    } else {
        g
    }
}

fn f32_product(fp8: bool, m: u32, k: u32, n: u32, layout: BLayout, [a, b, c]: [Span; 3]) -> Result<Vec<Operation>, LayoutError> {
    let pitch_b = if layout == BLayout::Nk { k } else { n };
    let one = |m: u32, a: Span, c: Span| -> Result<Fp32Gemm, LayoutError> {
        let to = Fp32Matrix::new(c.address(), c.bytes(), n);
        let g = if fp8 { Fp32Gemm::fp8_143(m, k, n, layout, codes(a, k), codes(b, pitch_b), to)? } else { Fp32Gemm::new(m, k, n, layout, view(a, k), view(b, pitch_b), to)? };
        let g = preserve_qualified_short_rows(g);
        if fp8 && layout == BLayout::Kn {
            // (one activation for all rows from 1,024 on, which reads B once)
            return Ok(g.with_split_loop(true).or_else(|| g.with_split_rows()).unwrap_or(g));
        }
        Ok(g.with_row_loop().or_else(|| g.with_tall_rows()).unwrap_or(g))
    };
    if let Ok(g) = one(m, a, c) {
        return Ok(vec![Operation::Fp32(g)]);
    }
    let (row_a, row_c) = (u64::from(k) * if fp8 { 1 } else { 2 }, u64::from(n) * 4);
    let mut out = Vec::with_capacity(m.div_ceil(MAX_M) as usize);
    for first in (0..m).step_by(MAX_M as usize) {
        let rows = (m - first).min(MAX_M);
        let part = |s: Span, row: u64| s.subspan(u64::from(first) * row, u64::from(rows) * row).map_err(|_| LayoutError::Capacity);
        out.push(Operation::Fp32(one(rows, part(a, row_a)?, part(c, row_c)?)?));
    }
    Ok(out)
}

/// The product of [`f32_rows`] as products of one tile each: at most `tile[0]` rows by `tile[1]`
/// columns, all rows of the first columns, then all rows of the next. C holds the column blocks one
/// after another, each a dense `[m][tile[1]]`; where one block holds all columns that is the plain
/// `[m][n]`.
///
/// One-tile products share descriptor lists. A program outside a tiled window spends a list, a
/// completion and at least one command page on every tile of a larger product.
// TODO(proof #1217): the products cover every row and column once, no two write the same
// bytes, each has one tile, and each reduces over the whole K.
pub(crate) fn f32_tiles(m: u32, k: u32, n: u32, layout: BLayout, tile: [u32; 2], [a, b, c]: [Span; 3]) -> Result<Vec<Fp32Gemm>, LayoutError> {
    let [rows, columns] = tile;
    // (columns of a K x N operand B do not lie together)
    if rows == 0 || columns == 0 || !n.is_multiple_of(columns) || layout == BLayout::Kn && columns != n {
        return Err(LayoutError::Columns);
    }
    let part = |s: Span, first: u64, count: u64, bytes: u64| s.subspan(first * bytes, count * bytes).map_err(|_| LayoutError::Capacity);
    let (row_a, row_c, pitch_b) = (u64::from(k) * 2, u64::from(columns) * 4, if layout == BLayout::Nk { k } else { n });
    let mut out = Vec::with_capacity((m.div_ceil(rows) * (n / columns)) as usize);
    for j in 0..n / columns {
        let b = if layout == BLayout::Nk { part(b, u64::from(j * columns), columns.into(), row_a)? } else { b };
        for first in (0..m).step_by(rows as usize) {
            let own = rows.min(m - first);
            let a = part(a, first.into(), own.into(), row_a)?;
            let c = part(c, u64::from(j) * u64::from(m) + u64::from(first), own.into(), row_c)?;
            let g = Fp32Gemm::new(own, k, columns, layout, view(a, k), view(b, pitch_b), Fp32Matrix::new(c.address(), c.bytes(), columns))?;
            // Up to 64 rows are one tile as they are. More take the walk that reads them in one go.
            let g = match layout {
                _ if own <= 64 => g,
                BLayout::Nk => g.with_row_block(own).ok_or(LayoutError::Columns)?,
                BLayout::Kn => g.with_split_rows().ok_or(LayoutError::Columns)?,
            };
            if g.tile_count() != 1 {
                return Err(LayoutError::Columns);
            }
            out.push(g);
        }
    }
    Ok(out)
}

/// The router's scores of `m` rows in f32, which stay so until the experts are picked: A `[m][k]`,
/// the weight B `[k][n]`, C `[m][n]`, dense. A tile takes 512 rows, which read the weight once.
// TODO(proof #1217): each row is one reduction over the whole K and one store, and does not
// depend on the rows beside it: every lane, step and prompt tile picks the same experts.
pub(crate) fn router_scores(m: u32, k: u32, n: u32, spans: [Span; 3]) -> Result<Vec<Operation>, LayoutError> {
    let bytes = |rows: u32, columns: u32, size: u64| u64::from(rows) * u64::from(columns) * size;
    if spans.map(|s| s.bytes()) != [bytes(m, k, 2), bytes(k, n, 2), bytes(m, n, 4)] {
        return Err(LayoutError::Capacity);
    }
    Ok(f32_tiles(m, k, n, BLayout::Kn, [512, n], spans)?.into_iter().map(Operation::Fp32).collect())
}

/// Exercise the same malformed buffers through each planner's public entry point.
#[cfg(test)]
pub(crate) fn assert_invalid_operands(bytes: [u64; 3], batches: u32, reject: impl Fn([Span; 3], usize)) {
    let mut arena = arena::Arena::hbm(0x1001_6000_8000_0000, 8 << 30).unwrap();
    let lengths = bytes.map(|n| n * u64::from(batches));
    // Leave room to move any operand across another's end without touching a third.
    let padding = *lengths.iter().max().unwrap();
    let padded = lengths.map(|n| arena.persistent(n + padding, CACHE_LINE).unwrap());
    let spans = [0, 1, 2].map(|i| padded[i].subspan(0, lengths[i]).unwrap());
    for (i, n) in lengths.into_iter().enumerate() {
        let mut bad = spans;
        for (offset, len) in [(1, n), (0, n - 1), (0, n + 1)] {
            bad[i] = padded[i].subspan(offset, len).unwrap();
            reject(bad, i);
        }
        for j in 0..i {
            // An aligned, exact-length view overlapping just the last line of another operand.
            bad[i] = padded[j].subspan(lengths[j] - CACHE_LINE, n).unwrap();
            reject(bad, i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;
    use g2cf_mme_desc::Input;

    #[test]
    fn operand_extents_and_batch_offsets_never_wrap() {
        let max = u32::MAX;
        assert_eq!(operand_bytes(max, max, 1, 1, 2).unwrap()[0], u64::from(max).pow(2));
        assert_eq!(operand_bytes(max, max, 1, 2, 2), None);
        assert_eq!(operand_bytes(1, max, max, 2, 2), None);
        assert_eq!(operand_bytes(max, 1, max, 2, 4), None);

        // Adjacent buffers are valid. A wrapped length or offset would look valid too.
        let buffers = spans(8, 8, 8);
        let bytes = [64; 3];
        assert_eq!(check_operands(&buffers, bytes, 2), Ok(()));
        assert_eq!(check_operands(&buffers, [64, (1 << 63) + 64, 64], 2), Err(1));
        assert_eq!(operand_batch(&buffers, 2, [1 << 63; 3], bytes), Err(arena::Error::Capacity));
        assert_eq!(operand_batch(&buffers, 2, bytes, bytes), Err(arena::Error::Capacity));
    }

    /// The scores of every width of a step, a lane and a prompt tile: one f32 result per row and expert,
    /// each row once, by tiles of up to 512 rows.
    #[test]
    fn product_blocks_cover_the_rows_once_and_each_fits_a_walk() {
        for m in 0..=2100 {
            let mut next = 0;
            for (first, rows) in product_blocks(m) {
                assert_eq!(first, next, "{m}");
                assert!(rows > 0 && (rows <= 256 || panel(rows)), "{m}: {rows}");
                next += rows;
            }
            assert_eq!(next, m);
        }
        assert_eq!(product_blocks(320).collect::<Vec<_>>(), [(0, 256), (256, 64)]);
        assert_eq!(product_blocks(512).collect::<Vec<_>>(), [(0, 512)]);
        assert_eq!(product_blocks(33).collect::<Vec<_>>(), [(0, 33)]);
    }

    #[test]
    fn the_routers_scores_cover_every_row_once() {
        for m in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
            let [a, b, c] = f32_spans(m, 2048, 256);
            let ops = router_scores(m, 2048, 256, [a, b, c]).unwrap_or_else(|e| panic!("{m} rows: {e:?}"));
            assert_eq!(ops.len() as u32, m.div_ceil(512));
            let mut row = 0;
            for op in &ops {
                let Operation::Fp32(g) = op else { panic!("{m} rows: not f32") };
                let [rows, k, n] = g.dimensions();
                assert_eq!((g.tile_count(), k, n, g.input()), (1, 2048, 256, Input::Bf16));
                assert_eq!(g.matrix_spans().map(|s| s.0), [a.address() + row * 4096, b.address(), c.address() + row * 1024]);
                row += u64::from(rows);
            }
            assert_eq!(row, u64::from(m));
            assert!(router_scores(m, 2048, 256, [a, b, c.subspan(0, c.bytes() / 2).unwrap()]).is_err(), "BF16 scores");
        }
    }

    /// One tile each, in order, every row and column once and without a hole.
    #[test]
    fn a_product_in_one_tile_parts_covers_it_once() {
        // (index scores, chunk scores, chunk values, a last block of fewer rows)
        for (m, k, n, layout, tile) in [
            (2048, 128, 65_536, BLayout::Nk, [64, 4096]),
            (2048, 256, 4096, BLayout::Nk, [512, 4096]),
            (2048, 4096, 256, BLayout::Kn, [512, 256]),
            (100, 128, 8192, BLayout::Nk, [64, 4096]),
        ] {
            let [a, b, c] = f32_spans(m, k, n);
            let parts = f32_tiles(m, k, n, layout, tile, [a, b, c]).unwrap_or_else(|e| panic!("{m}x{k}x{n}: {e:?}"));
            assert_eq!(parts.len() as u32, m.div_ceil(tile[0]) * (n / tile[1]));
            let mut end = c.address();
            for (i, p) in parts.iter().enumerate() {
                let [rows, _, columns] = p.dimensions();
                let ([pa, pb, pc], i) = (p.matrix_spans(), i as u32);
                let (row, column) = (i % m.div_ceil(tile[0]) * tile[0], i / m.div_ceil(tile[0]) * tile[1]);
                assert_eq!((p.tile_count(), columns, rows), (1, tile[1], tile[0].min(m - row)));
                assert_eq!(pa.0, a.address() + u64::from(row) * u64::from(k) * 2);
                assert_eq!(pb.0, b.address() + u64::from(column) * u64::from(k) * 2);
                assert_eq!(pc.0, end);
                end += pc.1;
            }
            assert_eq!(end, c.address() + c.bytes());
        }
        let s = f32_spans(64, 4096, 256);
        for (layout, tile) in [(BLayout::Kn, [64, 128]), (BLayout::Nk, [64, 100]), (BLayout::Nk, [0, 256])] {
            assert!(f32_tiles(64, 4096, 256, layout, tile, s).is_err(), "{tile:?}");
        }
    }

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

    #[test]
    fn fp8_scores_cover_their_rows_once() {
        // the global layers' tiles and steps, and counts that end in a partial panel
        for m in [1, 8, 40, 256, 272, 512, 1024, 1300, 2048, 4096, 8192] {
            let [a, b, c] = spans(m, 512, 4096);
            let half = |s: Span| s.subspan(0, s.bytes() / 2).unwrap();
            let all = fp8_scores(m, 512, 4096, [half(a), half(b), c]).unwrap_or_else(|e| panic!("{m} rows: {e:?}"));
            let rows: Vec<u32> = all.iter().map(|g| g.dimensions()[0]).collect();
            assert_eq!(rows.iter().sum::<u32>(), m);
            if m >= 1024 && m.is_multiple_of(512) {
                assert!(rows.len() == 1 && all[0].tile_count() == 1, "{rows:?} in one activation");
            } else {
                assert!(rows.iter().all(|&r| r <= 256 || panel(r)) && rows.len() as u32 <= m.div_ceil(PANEL_ROWS) + 1, "{rows:?}");
            }
        }
        let [a, b, c] = spans(512, 512, 4096);
        assert!(fp8_scores(1024, 512, 4096, [a, b, c]).is_err(), "rows past the scores");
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
        for (m, dh, keys) in [(2, 256, 2048), (8, 512, 4096), (16, 512, 4096), (40, 512, 4096), (80, 512, 4096), (512, 512, 4096), (1024, 512, 4096), (2048, 512, 4096), (1024, 256, 2048), (8192, 512, 4096), (4096, 512, 4096), (4096, 256, 1024), (1024, 256, 4096), (8192, 256, 4096)] {
            let qk = f32_rows(m, dh, keys, BLayout::Nk, f32_spans(m, dh, keys)).unwrap_or_else(|e| panic!("qk {m} {dh} {keys}: {e:?}"));
            let pv = f32_rows(m, keys, dh, BLayout::Kn, f32_spans(m, keys, dh)).unwrap_or_else(|e| panic!("pv {m} {dh} {keys}: {e:?}"));
            assert!(!qk.is_empty() && !pv.is_empty());
            // an FP8 product of more than MAX_M rows runs in blocks until the matrix engine's row walks
            // take FP8 scores; every other one takes as many operations as its bf16 twin
            let half = |[a, b, c]: [Span; 3]| [a.subspan(0, a.bytes() / 2).unwrap(), b.subspan(0, b.bytes() / 2).unwrap(), c];
            let qk8 = fp8_f32_rows(m, dh, keys, BLayout::Nk, half(f32_spans(m, dh, keys))).unwrap_or_else(|e| panic!("FP8 qk {m} {dh} {keys}: {e:?}"));
            let pv8 = fp8_f32_rows(m, keys, dh, BLayout::Kn, half(f32_spans(m, keys, dh))).unwrap_or_else(|e| panic!("FP8 pv {m} {dh} {keys}: {e:?}"));
            assert!(qk8.len() == qk.len() || qk8.len() as u32 == m.div_ceil(MAX_M), "{m} {dh} {keys}");
            assert_eq!(pv8.len(), pv.len(), "{m} {dh} {keys}");
            if dh == 256 && m >= 1024 {
                assert!(matches!(pv8[..], [Operation::Fp32(g)] if g.tile_count() == 1), "{m} rows of 256 values in one activation");
            }
        }
    }

    #[test]
    fn preserve_qualified_short_rows_isolates_unrelated_128_row_callers() {
        for &(k, n, want_short, want_tiles) in &[
            (4096u32, 1024u32, true, 1u32),
            (4096, 2048, true, 1),
            (4096, 4096, false, 8),
            (2048, 2048, false, 4),
            (2048, 1536, false, 4),
        ] {
            let [a, b, c] = f32_spans(128, k, n);
            let raw = Fp32Gemm::new(128, k, n, BLayout::Kn, view(a, k), view(b, n), Fp32Matrix::new(c.address(), c.bytes(), n)).unwrap();
            assert!(raw.is_short_rows(), "SDK 128-row short walk expected on 128x{k}x{n}");
            let kept = preserve_qualified_short_rows(raw);
            assert_eq!(kept.is_short_rows(), want_short, "128x{k}x{n} short_rows mismatch");
            assert_eq!(kept.tile_count(), want_tiles, "128x{k}x{n} tile_count mismatch");
        }
    }
}
