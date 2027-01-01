//! Device addresses for a [`DraftPlan`] and its checked MME products.
use super::{DraftPlan, Form, Product, Result, HEAD_TILE};
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Batch, Fp32Gemm, Fp32Matrix, Gemm};
use std::collections::BTreeMap;

/// How the scratch slab is shared between the section's tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// A tensor's bytes are free after the level of its last reader. Every
    /// level must have completed before the next one is submitted.
    #[cfg(test)]
    Reused,
    /// Every tensor keeps its bytes for the whole step, so any order that
    /// respects the data edges is safe.
    Whole,
}

/// The MME plans of one [`Product`], in submission order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Bound {
    /// Products with a BF16 store: one per readout block or KV head.
    Bf16(Vec<Gemm>),
    /// Independent products with an FP32 store: one per part or KV head.
    Fp32(Vec<Fp32Gemm>),
}

impl Bound {
    /// `(address, bytes)` of A, B and C of every plan.
    pub fn spans(&self) -> Vec<[(u64, u64); 3]> {
        match self {
            Self::Bf16(plans) => plans.iter().map(Gemm::matrix_spans).collect(),
            Self::Fp32(plans) => plans.iter().map(Fp32Gemm::matrix_spans).collect(),
        }
    }

    /// Activations per engine over every plan.
    #[cfg(test)]
    pub fn tiles(&self) -> u32 {
        match self {
            Self::Bf16(plans) => plans.iter().map(Gemm::tile_count).sum(),
            Self::Fp32(plans) => plans.iter().map(Fp32Gemm::tile_count).sum(),
        }
    }
}

/// A [`DraftPlan`] on concrete buffers. It describes addresses only: the
/// device owner checks them against its live allocations.
#[derive(Debug)]
pub struct Bindings<'a> {
    plan: &'a DraftPlan,
    weights: Span,
    /// The caches and the block state behind the weights.
    own: Span,
    scratch: Span,
    seat: Seat,
    layout: Layout,
    external: BTreeMap<String, Span>,
}

/// Which of the lanes that draft in one program a plan is bound for. The scratch slab then holds each
/// tensor once a lane, the lanes one behind the other, so that a product by the same weights can read
/// the rows of all of them at once ([`joined`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Seat {
    pub lane: u64,
    pub of: u64,
}

impl Seat {
    /// A lane that drafts alone.
    pub const ALONE: Self = Self { lane: 0, of: 1 };

    /// Where this lane's copy of the tensor of `bytes` at `at` starts.
    // TODO(proof #1217): two lanes' copies of a tensor, and those of two tensors, are disjoint.
    pub fn place(self, at: u64, bytes: u64) -> u64 {
        at * self.of + self.lane * bytes.next_multiple_of(CACHE_LINE)
    }
}

impl DraftPlan {
    /// Bytes of the scratch slab in `layout`.
    pub fn scratch_bytes(&self, layout: Layout) -> u64 {
        match layout {
            #[cfg(test)]
            Layout::Reused => self.scratch_peak,
            Layout::Whole => self.scratch_total,
        }
    }

    /// Places the plan. `slab` holds the drafter's own tensors
    /// ([`super::Storage::bytes`]), `scratch` its activations in SRAM or HBM
    /// ([`DraftPlan::scratch_bytes`]). `external` names every buffer of
    /// [`DraftPlan::inputs`] and [`DraftPlan::shared`], nothing else.
    #[cfg(test)]
    pub fn bind(
        &self,
        slab: Span,
        scratch: Span,
        layout: Layout,
        external: &BTreeMap<String, Span>,
    ) -> Result<Bindings<'_>> {
        if slab.bytes() != self.storage.bytes() {
            return Err(format!("the drafter's slab must be {} cache-line aligned bytes", self.storage.bytes()));
        }
        let weights = self.storage.weights;
        self.bind_own(sub(slab, 0, weights)?, sub(slab, weights, slab.bytes() - weights)?, scratch, Seat::ALONE, layout, external)
    }

    /// [`Self::bind`] with the weights and what is behind them (`own`) in two places: several lanes
    /// draft with one copy of the weights. `scratch` is that of all lanes of `seat`.
    // TODO(proof #1217): the weights, a lane's own part, the scratch and every external
    // buffer are exact, cache-line aligned and pairwise disjoint.
    pub fn bind_own(
        &self,
        weights: Span,
        own: Span,
        scratch: Span,
        seat: Seat,
        layout: Layout,
        external: &BTreeMap<String, Span>,
    ) -> Result<Bindings<'_>> {
        let aligned = |s: Span| s.address().is_multiple_of(CACHE_LINE);
        if [weights.bytes(), own.bytes()] != [self.storage.weights, self.storage.own()] || !aligned(weights) || !aligned(own) {
            return Err(format!(
                "the drafter's slab must be {} and {} cache-line aligned bytes",
                self.storage.weights,
                self.storage.own()
            ));
        }
        let wide = self.scratch_bytes(layout) * seat.of;
        if scratch.bytes() != wide || !aligned(scratch) || seat.lane >= seat.of {
            return Err(format!("the drafter's scratch must be {wide} cache-line aligned bytes"));
        }
        let wanted = || self.inputs.iter().chain(&self.shared);
        if external.len() != self.inputs.len() + self.shared.len() {
            return Err("the drafter's external buffers do not match its plan".into());
        }
        let mut spans = vec![weights, own, scratch];
        for (name, &bytes) in wanted() {
            let span = *external
                .get(name)
                .ok_or_else(|| format!("missing external buffer {name}"))?;
            if span.bytes() != bytes || !aligned(span) {
                return Err(format!(
                    "external buffer {name} must be {bytes} cache-line aligned bytes"
                ));
            }
            spans.push(span);
        }
        for (i, a) in spans.iter().enumerate() {
            if spans[..i].iter().any(|b| a.overlaps(*b)) {
                return Err("the drafter's buffers overlap".into());
            }
        }
        Ok(Bindings {
            plan: self,
            weights,
            own,
            scratch,
            seat,
            layout,
            external: external.clone(),
        })
    }
}

fn sub(span: Span, offset: u64, bytes: u64) -> Result<Span> {
    span.subspan(offset, bytes).map_err(|e| e.to_string())
}

fn bf16(s: Span, stride: u32) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), stride)
}

impl Bindings<'_> {
    #[cfg(test)]
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// The bytes of any tensor a product or kernel names.
    pub fn tensor(&self, name: &str) -> Result<Span> {
        let plan = self.plan;
        if let Some(a) = plan.scratch.get(name) {
            let offset = match self.layout {
                #[cfg(test)]
                Layout::Reused => a.offset,
                Layout::Whole => a.slot,
            };
            return sub(self.scratch, self.seat.place(offset, a.bytes), a.bytes);
        }
        let owner = plan.aliases.get(name).map_or(name, String::as_str);
        if let Some(r) = plan.storage.regions.get(owner) {
            return match r.offset.checked_sub(plan.storage.weights) {
                Some(at) => sub(self.own, at, r.bytes),
                None => sub(self.weights, r.offset, r.bytes),
            };
        }
        self.external
            .get(name)
            .copied()
            .ok_or_else(|| format!("unknown drafter tensor {name}"))
    }

    /// Every product of the section with its checked plans.
    #[cfg(test)]
    pub fn products(&self) -> Result<Vec<(&Product, Bound)>> {
        self.plan
            .products
            .iter()
            .map(|p| Ok((p, self.product(p)?)))
            .collect()
    }

    // TODO(proof #1217): Each plan reads and writes whole planned tensors, and every store stays inside the scratch slab.
    pub fn product(&self, p: &Product) -> Result<Bound> {
        lower_product(p, self.scratch, |name| self.tensor(name))
    }
}

/// A product by the drafter's weights over the rows of all `lanes`, which hold the plan side by side
/// ([`Seat`]): it reads the weights once. `None`: each lane has a right side of its own, or its rows
/// lie apart. `taps`: where the lanes' taps lie, one behind the other as well.
// TODO(proof #1217): row r of lane l is row l * m + r of what the product reads and writes.
pub fn joined(p: &Product, lanes: &[Bindings<'_>], taps: Span) -> Result<Option<Bound>> {
    let [first, ..] = lanes else { return Err("a product of no lane".into()) };
    if matches!(p.form, Form::Scores | Form::Mix) {
        return Ok(None);
    }
    // One place, or one a lane without a gap.
    let whole = |name: &str| -> Result<Option<Span>> {
        let one = first.tensor(name)?;
        let spans = lanes.iter().map(|l| l.tensor(name)).collect::<Result<Vec<_>>>()?;
        if spans.iter().all(|s| *s == one) {
            return Ok(Some(one));
        }
        let dense = (0..).zip(&spans).all(|(i, s)| s.bytes() == one.bytes() && s.address() == one.address() + i * one.bytes());
        let area = [first.scratch, taps].into_iter().find(|area| dense && area.contains(one));
        area.map(|area| sub(area, one.address() - area.address(), one.bytes() * lanes.len() as u64)).transpose()
    };
    let rows: Vec<&String> = match &p.form {
        Form::Folded { parts, sums } => parts.iter().chain(sums).collect(),
        _ => vec![&p.a, &p.c],
    };
    for name in rows {
        if whole(name)?.is_none() {
            return Ok(None);
        }
    }
    let m = u32::try_from(u64::from(p.m) * lanes.len() as u64).map_err(|e| e.to_string())?;
    let all = Product { m, ..p.clone() };
    lower_product(&all, first.scratch, |name| whole(name)?.ok_or_else(|| format!("the lanes hold {name} apart"))).map(Some)
}

// TODO(proof #1217): Each plan reads and writes whole planned tensors, and every store stays inside the scratch slab.
pub(super) fn lower_product(
    p: &Product,
    scratch: Span,
    tensor: impl Fn(&str) -> Result<Span>,
) -> Result<Bound> {
    let (m, k, n) = (p.m, p.k, p.n);
    let (rows, width, columns) = (u64::from(m), u64::from(k), u64::from(n));
    let batch = u64::from(p.batch);
    let wrong = || format!("wrong buffers for the matrix product {}", p.node);
    let b = tensor(&p.b)?;
    let c = tensor(&p.c).ok();
    let exact = |s: Span, bytes: u64| {
        if s.bytes() == bytes {
            Ok(s)
        } else {
            Err(wrong())
        }
    };
    // One KV head of a batched tensor.
    let plane = |s: Span, i: u64| sub(s, i * (s.bytes() / batch), s.bytes() / batch);
    let bound = match &p.form {
        Form::Dense => {
            let a = exact(tensor(&p.a)?, 2 * rows * width)?;
            let b = exact(b, 2 * width * columns)?;
            let c = exact(c.ok_or_else(wrong)?, 2 * rows * columns)?;
            Bound::Bf16(vec![Gemm::bf16(
                m,
                k,
                n,
                bf16(a, k),
                bf16(b, n),
                bf16(c, n),
            )
            .map_err(|e| e.to_string())?])
        }
        Form::Head => {
            let a = exact(tensor(&p.a)?, 2 * rows * width)?;
            let b = exact(b, 2 * width * columns)?;
            let c = exact(c.ok_or_else(wrong)?, 2 * rows * columns)?;
            let mut plans = vec![];
            for column in (0..columns).step_by(HEAD_TILE as usize) {
                let wide = HEAD_TILE.min(columns - column);
                let block = sub(b, 2 * width * column, 2 * width * wide)?;
                let store = sub(c, 2 * column, c.bytes() - 2 * column)?;
                let plan = Gemm::bf16(
                    m,
                    k,
                    wide as u32,
                    bf16(a, k),
                    bf16(block, wide as u32),
                    bf16(store, n),
                )
                .map_err(|e| e.to_string())?;
                // One activation per engine reads one block of the bank.
                if plan.tile_count() != 1 {
                    return Err(wrong());
                }
                plans.push(plan);
            }
            Bound::Bf16(plans)
        }
        Form::Folded { parts, sums } => {
            if parts.len() != sums.len() || parts.is_empty() {
                return Err(wrong());
            }
            let b = exact(b, 2 * width * columns * parts.len() as u64)?;
            let mut plans = vec![];
            for (i, (part, sum)) in parts.iter().zip(sums).enumerate() {
                let a = exact(tensor(part)?, 2 * rows * width)?;
                let block = sub(b, 2 * width * columns * i as u64, 2 * width * columns)?;
                let c = exact(tensor(sum)?, 4 * rows * columns)?;
                plans.push(
                    crate::engine::direct_dense::preserve_qualified_short_rows(
                        Fp32Gemm::new(
                            m,
                            k,
                            n,
                            BLayout::Kn,
                            bf16(a, k),
                            bf16(block, n),
                            Fp32Matrix::new(c.address(), c.bytes(), n),
                        )
                        .map_err(|e| e.to_string())?,
                    ),
                );
            }
            Fp32Batch::new(&plans).map_err(|e| e.to_string())?;
            Bound::Fp32(plans)
        }
        Form::Scores => {
            let a = exact(tensor(&p.a)?, 2 * batch * rows * width)?;
            let b = exact(b, 2 * batch * columns * width)?;
            let c = exact(c.ok_or_else(wrong)?, 4 * batch * rows * columns)?;
            let mut plans = vec![];
            for i in 0..batch {
                let (a, b, c) = (plane(a, i)?, plane(b, i)?, plane(c, i)?);
                plans.push(
                    Fp32Gemm::new(
                        m,
                        k,
                        n,
                        BLayout::Nk,
                        bf16(a, k),
                        bf16(b, k),
                        Fp32Matrix::new(c.address(), c.bytes(), n),
                    )
                    .map_err(|e| e.to_string())?,
                );
            }
            Fp32Batch::new(&plans).map_err(|e| e.to_string())?;
            Bound::Fp32(plans)
        }
        Form::Mix => {
            let a = exact(tensor(&p.a)?, 2 * batch * rows * width)?;
            let b = exact(b, 2 * batch * width * columns)?;
            let c = exact(c.ok_or_else(wrong)?, 2 * batch * rows * columns)?;
            let mut plans = vec![];
            for i in 0..batch {
                let (a, b, c) = (plane(a, i)?, plane(b, i)?, plane(c, i)?);
                plans.push(
                    Gemm::bf16(m, k, n, bf16(a, k), bf16(b, n), bf16(c, n))
                        .map_err(|e| e.to_string())?,
                );
            }
            Bound::Bf16(plans)
        }
    };
    // A product never stores into a weight, a cache or another owner.
    for [_, _, (address, bytes)] in bound.spans() {
        let end = scratch.address() + scratch.bytes();
        if address < scratch.address() || address + bytes > end {
            return Err(wrong());
        }
    }
    Ok(bound)
}
