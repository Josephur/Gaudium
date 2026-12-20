//! QSA uses the gathered K and V planes in their original physical order.
//! Each product reduces all of K into FP32 before any subsequent TPC work.
use super::{Bf16Matrix, Bindings, NodeIoView, Result, Shape, Span};
use g2cf_mme_desc::{BLayout, Fp32Batch, Fp32Gemm, Fp32Matrix};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attention {
    pub shape: Shape,
    pub operands: [String; 3],
    pub(in super::super) dims: [Vec<u64>; 3],
}

impl Attention {
    pub(super) fn from_graph(node: &NodeIoView<'_>, shape: &Shape) -> Result<Option<Self>> {
        Self::from_graph_rows(node, shape, 1)
    }

    /// The same three products when a step packs `rows` target rows.
    pub(super) fn from_graph_rows(
        node: &NodeIoView<'_>,
        shape: &Shape,
        rows: u64,
    ) -> Result<Option<Self>> {
        let [a, b, c] = [&node.inputs[0], &node.inputs[1], &node.outputs[0]];
        if width(shape) != Some(rows)
            || a.persistent
            || c.persistent
            || b.persistent != (shape.batch == 1)
            || (b.persistent && !b.name.ends_with("_ibcache"))
        {
            return Ok(None);
        }
        let op = Self {
            shape: shape.clone(),
            operands: [a, b, c].map(|t| t.name.to_owned()),
            dims: [a, b, c].map(|t| t.dims.to_vec()),
        };
        if [a, b, c].map(|t| t.bytes) != op.sizes() {
            return Err(format!("inconsistent FP32 matrix extents at {}", node.name));
        }
        Ok(Some(op))
    }

    pub(in super::super) fn sizes(&self) -> [u64; 3] {
        let Shape { batch, m, k, n, .. } = self.shape;
        [batch * m * k * 2, batch * k * n * 2, batch * m * n * 4]
    }

    // TODO(rusty-bends-overhaul): Batch planes partition three disjoint tensors without a transpose copy or reduction split.
    pub(in super::super) fn bind(&self, buffers: [Span; 3]) -> Result<Vec<Fp32Gemm>> {
        let [a, b, c] = buffers;
        if width(&self.shape).is_none()
            || buffers.map(|s| s.bytes()) != self.sizes()
            || a.overlaps(b)
            || a.overlaps(c)
            || b.overlaps(c)
        {
            return Err("invalid QSA matrix binding".into());
        }
        let s = &self.shape;
        let (m, k, n) = (s.m as u32, s.k as u32, s.n as u32);
        let (layout, ldb) = if s.transpose_b {
            (BLayout::Nk, k)
        } else {
            (BLayout::Kn, n)
        };
        let mut products = Vec::new();
        for i in 0..s.batch {
            let plane = |x: Span| {
                let bytes = x.bytes() / s.batch;
                x.subspan(i * bytes, bytes).map_err(|e| e.to_string())
            };
            let (a, b, c) = (plane(a)?, plane(b)?, plane(c)?);
            products.push(
                Fp32Gemm::new(
                    m,
                    k,
                    n,
                    layout,
                    Bf16Matrix::new(a.address(), a.bytes(), k),
                    Bf16Matrix::new(b.address(), b.bytes(), ldb),
                    Fp32Matrix::new(c.address(), c.bytes(), n),
                )
                .map_err(|e| e.to_string())?,
            );
        }
        Fp32Batch::new(&products).map_err(|e| e.to_string())?;
        Ok(products)
    }
}

// TODO(rusty-bends-overhaul): Packed rows widen the indexer product in M and add
// one plane per row and KV head to the gathered products. Each plane keeps the
// one-row M, K and N.
fn width(s: &Shape) -> Option<u64> {
    if s.output != "f32" {
        return None;
    }
    let rows = match (s.m, s.k, s.n, s.transpose_b) {
        (m, 128, n, true) if s.batch == 1 && m.is_multiple_of(4) && n >= 1024 && n.is_multiple_of(1024) && n <= 262_144 => m / 4,
        (8, 256, 2176, true) | (8, 2176, 256, false) if s.batch.is_multiple_of(2) => s.batch / 2,
        _ => return None,
    };
    super::WIDTHS.contains(&rows).then_some(rows)
}

impl Bindings<'_> {
    /// Bind the full indexer cache or two independent gathered KV heads.
    pub fn attention(&self, name: &str) -> Result<Vec<Fp32Gemm>> {
        let op = self
            .plan
            .attention
            .get(name)
            .ok_or("unknown attention product")?;
        let [a, b, c] = &op.operands;
        op.bind([
            self.tensor(a, false)?,
            self.tensor(b, false)?,
            self.tensor(c, false)?,
        ])
    }
}
