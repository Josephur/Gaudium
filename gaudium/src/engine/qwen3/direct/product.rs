//! Dense projections and QK/PV products. The checkpoint stays in [N,K].
//! Use the full packed readout and let the scheduler partition its tiles.
use super::{commands::Attention, Error, Result};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::Operation,
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Format {
    Bf16,
    Quant,
    Scores,
    Values,
    Partial,
    /// The router's scores, f32 until the experts are picked (`direct_dense::router_scores`).
    Router,
}

/// Keep the short-context plan and its measured command budget independent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Input {
    Hbm,
    PagedHbm,
    /// One 256-row half of a split 512-row paged FP8 projection. It keeps
    /// the full-tile panel walk so each output row is reduced exactly as in
    /// the unsplit 512-row product.
    PagedHalf,
    Sram,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Dense {
    pub(super) kind: Format,
    pub(super) m: u32,
    pub(super) k: u32,
    pub(super) n: u32,
    pub(super) batches: u32,
}

fn size(x: u32, y: u32, b: u32) -> Result<u64> {
    u64::from(x)
        .checked_mul(u64::from(y))
        .and_then(|r| r.checked_mul(u64::from(b)))
        .ok_or_else(|| Error::from("projection extent overflow"))
}

fn bf(b: Span, pitch: u32) -> Bf16Matrix {
    Bf16Matrix::new(b.address(), b.bytes(), pitch)
}
use crate::engine::direct_fp8::fp8 as fp;

// The sliding draft cache exceeds the single reduction limit. The
// split adds one BF16 rounding to proposals only. Target verification
// is independent and always uses the unsplit, full attention result.
// TODO(rusty-bends-overhaul): both inner ranges partition one head and
// the pitched A view of each range ends inside the same head.
pub(super) fn draft_values(a: Span, b: Span, out: [Span; 2]) -> Result<Vec<Operation>> {
    const R: u64 = super::RING;
    let views = [a, b, out[0], out[1]];
    if [
        64 * R * 2 * 8,
        128 * R * 2 * 8,
        64 * 128 * 2 * 8,
        64 * 128 * 2 * 8,
    ] != views.map(|x| x.bytes())
        || views
            .iter()
            .enumerate()
            .any(|(i, x)| views[..i].iter().any(|y| y.overlaps(*x)))
    {
        return Err("invalid draft value spans".into());
    }
    let mut ops = vec![];
    for h in 0..8 {
        for (off, k, dst) in [(0, 8192, out[0]), (8192, R - 8192, out[1])] {
            let x = a.subspan((h * 64 * R + off) * 2, (63 * R + k) * 2)?;
            let w = b.subspan((h * R + off) * 128 * 2, k * 128 * 2)?;
            let y = dst.subspan(h * 64 * 128 * 2, 64 * 128 * 2)?;
            ops.push(Operation::Gemm(Gemm::bf16(
                64,
                k as u32,
                128,
                bf(x, R as u32),
                bf(w, 128),
                bf(y, 128),
            )?));
        }
    }
    Ok(ops)
}

/// Whether a BF16 projection of `k` to `n` channels reads its weight as the checkpoint has it, a
/// row per output (`[n, k]`); any other reads it transposed.
// TODO(rusty-bends-overhaul): the upload transposes exactly the weights whose products read them
// transposed (`Layout::kn`).
pub(super) const fn keeps_rows(k: u32, n: u32) -> bool {
    k >= NARROW && (n.is_multiple_of(512) || n >= 8192)
}
/// The fewest channels of a projection that reads its weight in the checkpoint's order.
const NARROW: u32 = 1536;
/// Whether a projection of `k` to `n` channels takes the shared packed walks (`direct_dense`):
/// those of models narrower than the ones whose walks this file qualifies.
const fn shared_walk(k: u32, n: u32) -> bool {
    k < 4096 && keeps_rows(k, n)
}

impl Dense {
    fn bytes(self) -> Result<[u64; 3]> {
        let Self {
            kind,
            m,
            k,
            n,
            batches,
        } = self;
        // TODO(rusty-bends-overhaul): only the QK and PV of the six or eight query heads of one
        // 512-row prompt tile exceed the 2048-row single-list limit.
        let tall = matches!(kind, Format::Scores | Format::Values) && matches!(m, 3072 | 4096);
        if [m, k, n, batches].contains(&0)
            || (m > 2048 && !tall)
            || k > 32768
            || n > 248320
            || batches > 128
        {
            return Err(format!("unsupported dimensions {self:?}").into());
        }
        let input = if kind == Format::Quant { 1 } else { 2 };
        let output = if matches!(kind, Format::Scores | Format::Values | Format::Router) {
            4
        } else {
            2
        };
        Ok([size(m, k, input)?, size(k, n, input)?, size(m, n, output)?])
    }

    // TODO(rusty-bends-overhaul): batch slices partition all views and all
    // products emit one complete reduction per output, including the tail.
    pub(super) fn products(self, buffers: [Span; 3]) -> Result<Vec<Operation>> {
        self.for_prefix(buffers, Attention::Full)
    }
    pub(super) fn for_prefix(
        self,
        buffers: [Span; 3],
        attention: Attention,
    ) -> Result<Vec<Operation>> {
        self.for_location(buffers, attention, Input::Hbm)
    }
    pub(super) fn for_location(
        self,
        buffers: [Span; 3],
        attention: Attention,
        input: Input,
    ) -> Result<Vec<Operation>> {
        // TODO(rusty-bends-overhaul): a product off the SRAM bank walks panels, whose weight is read
        // as the checkpoint has it.
        let local = input == Input::Sram;
        if local
            && !(matches!(self.m,256|512)
                && self.batches == 1
                && self.k.max(self.n) <= 17408
                && (keeps_rows(self.k, self.n) || (self.k, self.n) == (5120, 128)))
        {
            return Err(format!("unqualified SRAM projection {self:?}").into());
        }
        let bytes = self.bytes()?;
        for (index, b) in buffers.iter().enumerate() {
            if !b.address().is_multiple_of(CACHE_LINE)
                || b.bytes() != bytes[index] * u64::from(self.batches)
                || buffers[..index].iter().any(|v| v.overlaps(*b))
            {
                return Err(
                    format!("invalid input or result {index} of {self:?} at {buffers:?}").into(),
                );
            }
        }
        // TODO(rusty-bends-overhaul): preserve the full K/V batch stride. Only
        // intermediate scores and probabilities are packed by active width.
        if attention != Attention::Full
            && matches!(self.kind, Format::Scores | Format::Values)
        {
            let mut op = self;
            match (op.kind, op.k, op.n) {
                (Format::Scores, _, 4096) => op.n = attention.width(),
                (Format::Values, 4096, _) => op.k = attention.width(),
                _ => return Err(format!("unexpected attention shape {self:?}").into()),
            }
            op.batches = 1;
            let sizes = op.bytes()?;
            let mut out = Vec::new();
            for i in 0..u64::from(self.batches) {
                let batch = |j: usize| {
                    buffers[j].subspan(i * if j == 1 { bytes[1] } else { sizes[j] }, sizes[j])
                };
                out.extend(op.products([batch(0)?, batch(1)?, batch(2)?])?);
            }
            return Ok(out);
        }
        let mut out = vec![];
        for i in 0..self.batches {
            let part = |j: usize| buffers[j].subspan(u64::from(i) * bytes[j], bytes[j]);
            let [a, b, c] = [part(0)?, part(1)?, part(2)?];
            let Self { kind, m, k, n, .. } = self;
            match kind {
                Format::Partial => {
                    out.push(Operation::Gemm(Gemm::bf16(
                        m,
                        k,
                        n,
                        bf(a, k),
                        bf(b, n),
                        bf(c, n),
                    )?));
                }
                Format::Router => {
                    out.extend(crate::engine::direct_dense::router_scores(m, k, n, [a, b, c]).map_err(|e| format!("{self:?}: {e:?}"))?);
                }
                Format::Scores | Format::Values => {
                    let (lay, pitch) = if kind == Format::Scores {
                        (BLayout::Nk, k)
                    } else {
                        (BLayout::Kn, n)
                    };
                    let r = Fp32Gemm::new(
                        m,
                        k,
                        n,
                        lay,
                        bf(a, k),
                        bf(b, pitch),
                        Fp32Matrix::new(c.address(), c.bytes(), n),
                    )?;
                    // TODO(rusty-bends-overhaul): a product of more than 2,048 rows is one
                    // looped descriptor over complete 512-row blocks.
                    let r = if m > 2048 {
                        if kind == Format::Scores {
                            r.with_row_loop()
                        } else {
                            r.with_split_loop(false)
                        }
                        .ok_or("no row loop for this attention product")?
                    } else {
                        r.with_tall_rows().unwrap_or(r)
                    };
                    if r.tile_count() > 64 && !(m == 1536 && r.tile_count() == 96) {
                        return Err("too many attention descriptors".into());
                    }
                    out.push(Operation::Fp32(r));
                }
                // TODO(rusty-bends-overhaul): one product covers every row and column once, and no
                // activation of it is wider than an owner with routed experts takes.
                Format::Bf16 | Format::Quant if shared_walk(k, n) => {
                    use crate::engine::direct_dense::{bf16_nk_by, fp8_nk_by, ROUTED_COLUMNS};
                    let plan = if kind == Format::Quant { fp8_nk_by } else { bf16_nk_by };
                    let g = plan(ROUTED_COLUMNS, m, k, n, [a, b, c]).map_err(|e| format!("{self:?}: {e:?}"))?;
                    if g.tile_count() > 64 || g.requires_stock_tiling() {
                        return Err(format!("{self:?} takes {} descriptors", g.tile_count()).into());
                    }
                    out.push(Operation::Gemm(g));
                }
                Format::Bf16 | Format::Quant => {
                    // TODO(rusty-bends-overhaul): retain A across full-K column walks
                    // only for the checked 256- and 512-row FP8 projections.
                    let is_panel = |rows: u32, columns: u32| match input {
                        Input::Hbm => false,
                        Input::Sram => columns != 128,
                        Input::PagedHbm => matches!(
                            (kind, rows, k, columns),
                            (Format::Quant, 256, 5120, 12288 | 16384 | 17408)
                                | (Format::Quant, 512, 5120, 1024 | 12288 | 16384 | 17408)
                                | (Format::Quant, 512, 6144 | 17408, 5120)
                        ),
                        Input::PagedHalf => matches!(
                            (kind, rows, k, columns),
                            (Format::Quant, 256, 5120, 16384 | 17408)
                                | (Format::Quant, 256, 6144 | 17408, 5120)
                        ),
                    };
                    let make = |a: Span,
                                b: Span,
                                c: Span,
                                rows: u32,
                                columns: u32|
                     -> Result<Operation> {
                        let panel = is_panel(rows, columns);
                        let p = if panel && kind == Format::Bf16 {
                            Gemm::bf16_panel_nk(
                                rows,
                                k,
                                columns,
                                bf(a, k),
                                bf(b, k),
                                bf(c, columns),
                            )?
                        } else if panel {
                            Gemm::fp8_143_panel_nk(
                                rows,
                                k,
                                columns,
                                fp(a, k),
                                fp(b, k),
                                bf(c, columns),
                            )?
                        } else if kind == Format::Quant {
                            crate::engine::direct_fp8::product(rows, k, columns, a, b, c)?
                        } else if keeps_rows(k, columns) {
                            Gemm::bf16_long_nk(
                                rows,
                                k,
                                columns,
                                bf(a, k),
                                bf(b, k),
                                bf(c, columns),
                            )?
                        } else {
                            Gemm::bf16(rows, k, columns, bf(a, k), bf(b, columns), bf(c, columns))?
                        };
                        let p = if panel {
                            p.with_panel_walk(rows,if rows==512 {columns.max(1024)} else {8192}, !local && k<=5120)
                                .ok_or("no projection panel")?
                        } else if rows >= 128 {
                            p.with_tall_nk().ok_or("no tall path for this product")?
                        } else {
                            // TODO(rusty-bends-overhaul): this changes only N traversal, never K or the view strides.
                            p.with_repeated_nk(32768).unwrap_or(p)
                        };
                        if p.tile_count() > 64
                            && !(rows == 256 && columns == 17408 && p.tile_count() == 68)
                            && !(columns == 248320 && k == 5120 && p.tile_count() == 243)
                        {
                            return Err("projection did not fit a list".into());
                        }
                        Ok(Operation::Gemm(p))
                    };
                    // TODO(rusty-bends-overhaul): splits keep full K and share B.
                    // Each row block is a complete reduction of its own rows.
                    let rows = if m >= 128 && kind == Format::Bf16 && !keeps_rows(k, n) {
                        // (a weight read transposed has no tall path)
                        64
                    } else if m == 512 && !is_panel(m, n) {
                        // Only the 256-row tall path is qualified off the panel.
                        256
                    } else {
                        m
                    };
                    if rows != m {
                        let parts = u64::from(m / rows);
                        let x = bytes[0] / parts;
                        let y = bytes[2] / parts;
                        for i in 0..parts {
                            out.push(make(a.subspan(i * x, x)?, b, c.subspan(i * y, y)?, rows, n)?);
                        }
                    } else {
                        out.push(make(a, b, c, m, n)?);
                    }
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;
    fn reserve(d: Dense) -> [Span; 3] {
        let mut ar = Arena::hbm(0x1001_6000_8000_0000, 8 << 30).unwrap();
        d.bytes()
            .unwrap()
            .map(|v| ar.persistent(v * u64::from(d.batches), CACHE_LINE).unwrap())
    }
    #[test]
    fn short_prompt_keeps_its_original_projection_schedule() -> Result<()> {
        for (n, tiles) in [(12288, 24), (16384, 32), (17408, 34)] {
            let d = Dense {
                kind: Format::Quant,
                m: 256,
                k: 5120,
                n,
                batches: 1,
            };
            let spans = reserve(d);
            for (input, expected) in [(Input::Hbm, tiles), (Input::PagedHbm, n.div_ceil(8192))] {
                let ops = d.for_location(spans, Attention::Full, input)?;
                let [Operation::Gemm(g)] = ops.as_slice() else {
                    panic!("expected one complete reduction")
                };
                assert_eq!(g.tile_count(), expected);
            }
        }
        Ok(())
    }
    #[test]
    fn full_reductions_of_the_dense_target() {
        for m in [1, 8, 16] {
            for (k, n) in [
                (5120, 16384),
                (5120, 128),
                (6144, 5120),
                (5120, 17408),
                (17408, 5120),
                (5120, 12288),
                (5120, 1024),
                (25600, 5120),
                (5120, 248320),
            ] {
                for kind in [Format::Bf16, Format::Quant] {
                    if kind == Format::Quant && (n == 128 || k == 25600) {
                        continue;
                    }
                    let d = Dense {
                        kind,
                        m,
                        n,
                        k,
                        batches: 1,
                    };
                    let v = reserve(d);
                    let ops = d.products(v).unwrap_or_else(|e| panic!("{d:?}: {e}"));
                    let mut end = v[2].address();
                    for op in ops {
                        let Operation::Gemm(g) = op else { panic!() };
                        assert_eq!(g.dimensions()[1], k);
                        if k == 5120 && n == 248320 {
                            assert_eq!(g.tile_count(), 9);
                        } else if n >= 2048 && !(m == 16 && k == 25600) {
                            assert_eq!(g.tile_count(), 1);
                        } else if m == 16 && k == 25600 {
                            assert_eq!(g.tile_count(), 5);
                        }
                        let [a, b, c] = g.matrix_spans();
                        for (part, (at, sz)) in v.into_iter().zip([a, b, c]) {
                            assert!(
                                at >= part.address() && at + sz <= part.address() + part.bytes()
                            );
                        }
                        assert_eq!(end, c.0);
                        end += c.1;
                    }
                    assert_eq!(end, v[2].address() + v[2].bytes());
                    assert!(d.products([v[0], v[1], v[0]]).is_err());
                    let c = v[2].subspan(0, v[2].bytes() - 2).unwrap();
                    assert!(d.products([v[0], v[1], c]).is_err());
                }
            }
        }
    }
    #[test]
    fn attention_keeps_kv_stride_and_packs_only_the_active_view() -> Result<()> {
        use Attention::{Early, Full, K1, K2, K3};
        for t in [1, 8, 16, 64, 128, 256] {
            for view in [Early, K1, K2, K3, Full] {
                for (kind, k, n) in [(Format::Scores, 256, 4096), (Format::Values, 4096, 256)] {
                    let m = t * 6;
                    let d = Dense {
                        kind,
                        m,
                        k,
                        n,
                        batches: 4,
                    };
                    let data = reserve(d);
                    let ops = d.for_prefix(data, view)?;
                    assert_eq!(ops.len(), 4);
                    let (k, n, layout, pitch) = if kind == Format::Scores {
                        (256, view.width(), BLayout::Nk, 256)
                    } else {
                        (view.width(), 256, BLayout::Kn, 256)
                    };
                    let a_bytes = 2 * u64::from(m * k);
                    let b_bytes = 2 * u64::from(k * n);
                    let c_bytes = 4 * u64::from(m * n);
                    for (i, op) in ops.iter().enumerate() {
                        let Operation::Fp32(product) = op else {
                            panic!("expected FP32")
                        };
                        let i = i as u64;
                        assert_eq!(product.dimensions(), [m, k, n]);
                        assert_eq!(product.b_layout(), layout);
                        assert_eq!(product.row_strides(), [k, pitch, n]);
                        assert_eq!(
                            product.matrix_spans(),
                            [
                                (data[0].address() + i * a_bytes, a_bytes),
                                (data[1].address() + i * (2 << 20), b_bytes),
                                (data[2].address() + i * c_bytes, c_bytes),
                            ]
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn wide_prompt_attention_is_one_loop_per_kv_group() -> Result<()> {
        // six query heads on four K/V heads, and eight on two
        let sizes = [(3072, 4), (4096, 2)];
        for ((kind, k, n), (m, batches)) in [(Format::Scores, 256, 4096), (Format::Values, 4096, 256)].into_iter().flat_map(|f| sizes.map(|s| (f, s))) {
            let d = Dense { kind, m, k, n, batches };
            let ops = d.products(reserve(d))?;
            assert_eq!(ops.len(), batches as usize);
            for op in &ops {
                let Operation::Fp32(p) = op else {
                    panic!("expected FP32")
                };
                assert_eq!((p.dimensions(), p.tile_count()), ([m, k, n], 1));
            }
            for m in [2560, 3584] {
                assert!(Dense { m, ..d }.bytes().is_err());
            }
        }
        let wide = Dense {
            kind: Format::Bf16,
            m: 3072,
            k: 5120,
            n: 5120,
            batches: 1,
        };
        assert!(wide.bytes().is_err());
        Ok(())
    }

    /// The products of a model of 2,048 channels: one packed walk over every row and column, or,
    /// where a BF16 weight is read transposed, blocks of 64 rows for prompts.
    #[test]
    fn a_narrow_model_reduces_every_row_once() -> Result<()> {
        for m in [1, 8, 16, 64, 128, 256, 512] {
            for (k, n) in [(2048, 12288), (2048, 8192), (2048, 512), (2048, 256), (2048, 128), (2048, 1), (4096, 2048), (512, 2048)] {
                for kind in [Format::Bf16, Format::Quant] {
                    if kind == Format::Quant && n < 512 {
                        continue;
                    }
                    let d = Dense { kind, m, k, n, batches: 1 };
                    let v = reserve(d);
                    let ops = d.for_location(v, Attention::Full, Input::PagedHbm).map_err(|e| format!("{d:?}: {e}"))?;
                    let step = if shared_walk(k, n) {
                        m
                    } else if kind == Format::Bf16 && !keeps_rows(k, n) && m >= 128 {
                        64
                    } else {
                        m.min(256)
                    };
                    assert_eq!(ops.len(), m.div_ceil(step) as usize, "{d:?}");
                    let mut end = v[2].address();
                    for op in ops {
                        let Operation::Gemm(g) = op else { panic!("expected a dense product") };
                        assert_eq!(g.dimensions(), [step, k, n]);
                        let [_, b, c] = g.matrix_spans();
                        assert_eq!((b.0, c.0), (v[1].address(), end));
                        end += c.1;
                    }
                    assert_eq!(end, v[2].address() + v[2].bytes());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn each_kv_group_has_its_own_f32_output() {
        for t in [1, 8, 16] {
            for (kind, k, n) in [(Format::Scores, 256, 4096), (Format::Values, 4096, 256)] {
                let d = Dense {
                    kind,
                    m: t * 6,
                    k,
                    n,
                    batches: 4,
                };
                let ops = d.products(reserve(d)).unwrap();
                assert_eq!(ops.len(), 4);
                assert!(ops.iter().all(|op| matches!(op, Operation::Fp32(_))));
            }
        }
    }
}
