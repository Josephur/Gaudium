//! Dense projections and QK/PV products. The checkpoint stays in [N,K].
//! Use the full packed readout and let the scheduler partition its tiles.
use super::{commands::Attention, Error, Result};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::Operation,
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Fp8Matrix, Gemm};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Format {
    Bf16,
    Quant,
    Scores,
    Values,
    Partial,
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
fn fp(b: Span, pitch: u32) -> Fp8Matrix {
    Fp8Matrix::new(b.address(), b.bytes(), pitch, 7)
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
        if [m, k, n, batches].contains(&0) || m > 2048 || k > 32768 || n > 248320 || batches > 128 {
            return Err(format!("unsupported dimensions {self:?}").into());
        }
        let input = if kind == Format::Quant { 1 } else { 2 };
        let output = if matches!(kind, Format::Scores | Format::Values) {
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
            && self.batches == 4
        {
            let mut op = self;
            match (op.kind, op.k, op.n) {
                (Format::Scores, 256, 4096) => op.n = attention.width(),
                (Format::Values, 4096, 256) => op.k = attention.width(),
                _ => return Err(format!("unexpected attention shape {self:?}").into()),
            }
            op.batches = 1;
            let sizes = op.bytes()?;
            let mut out = Vec::new();
            for i in 0..4u64 {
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
                    let r = r.with_tall_rows().unwrap_or(r);
                    if r.tile_count() > 64 && !(m == 1536 && r.tile_count() == 96) {
                        return Err("too many attention descriptors".into());
                    }
                    out.push(Operation::Fp32(r));
                }
                Format::Bf16 | Format::Quant => {
                    let make = |a: Span,
                                b: Span,
                                c: Span,
                                rows: u32,
                                columns: u32|
                     -> Result<Operation> {
                        let p = if kind == Format::Quant {
                            if k > 8192
                                || columns == 248320
                                || (rows <= 16
                                    && k >= 4096
                                    && columns >= 2048
                                    && columns.is_multiple_of(512))
                                || (rows >= 128 && k >= 4096 && columns.is_multiple_of(512))
                            {
                                Gemm::fp8_143_long_nk(
                                    rows,
                                    k,
                                    columns,
                                    fp(a, k),
                                    fp(b, k),
                                    bf(c, columns),
                                )?
                            } else {
                                Gemm::fp8_143(
                                    rows,
                                    k,
                                    columns,
                                    BLayout::Nk,
                                    fp(a, k),
                                    fp(b, k),
                                    bf(c, columns),
                                )?
                            }
                        } else if k >= 4096 && columns.is_multiple_of(512) {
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
                        let p = if rows >= 128 {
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
                    if m >= 128 && n == 128 && k == 5120 {
                        for i in 0..u64::from(m / 64) {
                            let x = bytes[0] / u64::from(m / 64);
                            let y = bytes[2] / u64::from(m / 64);
                            out.push(make(a.subspan(i * x, x)?, b, c.subspan(i * y, y)?, 64, n)?);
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
