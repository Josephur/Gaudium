//! Strict MME GEMM planner for Muse Glimmer 1.5 30B (BF16 weights in [N, K] checkpoint layout).
//! Only accepts Muse Glimmer's verified dense and attention matrix shapes.
use super::{
    head_columns, joint::MAX_JOINT_ROWS, Error, Result, HEAD_BLOCK, HEAD_BLOCKS, HEAD_DIM, HIDDEN, INTER, KV_CHUNK, N_KV_HEADS, PF_MLP_BLOCK, PF_SWA_M_ATTN, PREFILL_ROWS,
    PV_CHUNK, Q_DIM, ROWS, SWA_RING, VOCAB_PAD,
};
use crate::engine::direct_dense::{check_operands, operand_batch, operand_bytes};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::Operation,
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Gemm};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Format {
    /// Dense BF16 projection with checkpoint weight B stored in `[N, K]`.
    Bf16Nk,
    /// Dense FP8-143 projection: FP8 activations A `[M, K]` and FP8 weight codes B `[N, K]`
    /// (both at the hardware exponent bias 7), one BF16 store per complete reduction.
    Fp8Nk,
    /// DFlash2 drafter dense projection (same MME form, drafter shapes).
    DraftNk,
    /// DFlash2 drafter FP8-143 projection (drafter layers and drafter FP8 `lm_head`;
    /// its activation scale is independent of the target).
    DraftFp8Nk,
    /// Attention `Q @ K^T` -> F32 scores (`BLayout::Nk`).
    Scores,
    /// Attention `P @ V` -> BF16 context (`BLayout::Kn`).
    Values,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Dense {
    pub(super) kind: Format,
    pub(super) m: u32,
    pub(super) k: u32,
    pub(super) n: u32,
    pub(super) batches: u32,
}

/// The columns of the last block of a readout.
const HEAD_LAST: u32 = head_columns(HEAD_BLOCKS - 1);

fn bf(b: Span, pitch: u32) -> Bf16Matrix {
    Bf16Matrix::new(b.address(), b.bytes(), pitch)
}

impl Dense {
    pub(super) const fn bf16_nk(m: u32, k: u32, n: u32) -> Self {
        Self {
            kind: Format::Bf16Nk,
            m,
            k,
            n,
            batches: 1,
        }
    }

    /// FP8 dense projection of the target (`[N, K]` FP8 weight codes).
    pub(super) const fn fp8_nk(m: u32, k: u32, n: u32) -> Self {
        Self {
            kind: Format::Fp8Nk,
            m,
            k,
            n,
            batches: 1,
        }
    }

    /// The target's dense projection at the load's weight precision.
    pub(super) const fn proj(fp8: bool, m: u32, k: u32, n: u32) -> Self {
        if fp8 {
            Self::fp8_nk(m, k, n)
        } else {
            Self::bf16_nk(m, k, n)
        }
    }

    /// DFlash2 drafter dense projection (checkpoint `[N, K]` layout).
    pub(super) const fn draft_nk(m: u32, k: u32, n: u32) -> Self {
        Self {
            kind: Format::DraftNk,
            m,
            k,
            n,
            batches: 1,
        }
    }

    /// DFlash2 drafter FP8-143 dense projection (`[N, K]` FP8 codes, bias 7).
    pub(super) const fn draft_fp8_nk(m: u32, k: u32, n: u32) -> Self {
        Self {
            kind: Format::DraftFp8Nk,
            m,
            k,
            n,
            batches: 1,
        }
    }

    /// Drafter attention scores (`Q @ K^T` -> F32), 8 KV-head batches.
    pub(super) const fn dg_attn_scores(m: u32, kv_len: u32) -> Self {
        Self {
            kind: Format::Scores,
            m,
            k: HEAD_DIM,
            n: kv_len,
            batches: super::DG_KV_HEADS,
        }
    }

    /// Drafter attention values (`P @ V` -> BF16), 8 KV-head batches.
    pub(super) const fn dg_attn_values(m: u32, kv_len: u32) -> Self {
        Self {
            kind: Format::Values,
            m,
            k: kv_len,
            n: HEAD_DIM,
            batches: super::DG_KV_HEADS,
        }
    }

    pub(super) const fn attn_scores(m: u32, kv_len: u32) -> Self {
        Self {
            kind: Format::Scores,
            m,
            k: HEAD_DIM,
            n: kv_len,
            batches: N_KV_HEADS,
        }
    }

    pub(super) const fn attn_values(m: u32, kv_len: u32) -> Self {
        Self {
            kind: Format::Values,
            m,
            k: kv_len,
            n: HEAD_DIM,
            batches: N_KV_HEADS,
        }
    }

    /// Whether a product may have these rows: up to `few`, those of the drafted steps of up to sixteen
    /// lanes, or those of a prompt tile.
    // TODO(rusty-bends-overhaul): a row of a dense product does not depend on how many rows share it, for
    // every height accepted here (`direct_dense`: 1..=256 rows, and whole panels).
    fn takes_rows(self, few: u32) -> bool {
        (1..=few).contains(&self.m) || self.m <= MAX_JOINT_ROWS && self.m.is_multiple_of(ROWS) && self.m > 0 || self.m == PREFILL_ROWS
    }

    fn validate_shape(self) -> Result<()> {
        match self.kind {
            Format::Bf16Nk => {
                // TODO(rusty-bends-overhaul): BF16 dense projections cover 1..=64 lanes or PREFILL_ROWS.
                if self.batches != 1 || !self.takes_rows(64) {
                    return Err(format!("unsupported Muse Glimmer Bf16Nk shape {self:?}").into());
                }
                let ok = matches!(
                    (self.k, self.n),
                    (HIDDEN, Q_DIM)          // q_proj, gate_proj: [4096, 6656]
                        | (HIDDEN, 512)      // kv_proj (packed k+v): [512, 6656]
                        | (Q_DIM, HIDDEN)    // o_proj: [6656, 4096]
                        | (HIDDEN, INTER | PF_MLP_BLOCK) // mlp.gate_proj, mlp.up_proj: [19968, 6656] and a block of its columns
                        | (INTER, HIDDEN)    // mlp.down_proj: [6656, 19968]
                        | (HIDDEN, VOCAB_PAD | HEAD_BLOCK | HEAD_LAST) // lm_head (padded 202048 -> 202240): [202240, 6656], and a block of its columns
                );
                if !ok {
                    return Err(
                        format!("unqualified Muse Glimmer dense matrix shape {self:?}").into(),
                    );
                }
            }
            Format::Fp8Nk => {
                // TODO(rusty-bends-overhaul): FP8 projections cover exactly the target's
                // dense matrices and padded or blocked readout at 1..=64 or PREFILL_ROWS rows, and blocks of
                // PF_MLP_BLOCK columns of the MLP's.
                if self.batches != 1 || !self.takes_rows(64) {
                    return Err(format!("unsupported Muse Glimmer Fp8Nk shape {self:?}").into());
                }
                let ok = matches!(
                    (self.k, self.n),
                    (HIDDEN, Q_DIM) | (HIDDEN, 512) | (Q_DIM, HIDDEN) | (HIDDEN, INTER | PF_MLP_BLOCK) | (INTER, HIDDEN)
                        | (HIDDEN, VOCAB_PAD | HEAD_BLOCK | HEAD_LAST)
                );
                if !ok {
                    return Err(format!("unqualified Muse Glimmer FP8 matrix shape {self:?}").into());
                }
            }
            Format::DraftNk => {
                if self.batches != 1 || !self.takes_rows(16) {
                    return Err(format!("unsupported DFlash2 draft shape {self:?}").into());
                }
                let ok = matches!(
                    (self.k, self.n),
                    (super::DG_FC_IN, HIDDEN)     // fc: [6656, 33280]
                        | (HIDDEN, super::DG_Q_DIM)   // q_proj: [4096, 6656]
                        | (HIDDEN, super::DG_KV_DIM)  // k_proj, v_proj: [1024, 6656]
                        | (super::DG_Q_DIM, HIDDEN)   // o_proj: [6656, 4096]
                        | (HIDDEN, INTER)             // mlp.gate/up: [19968, 6656]
                        | (INTER, HIDDEN)             // mlp.down: [6656, 19968]
                        | (HIDDEN, super::DG_KP)      // conv kernel_projection: [1664, 6656]
                        | (HIDDEN, HEAD_BLOCK | HEAD_LAST) // a block of the shared lm_head's columns
                );
                if !ok {
                    return Err(format!("unqualified DFlash2 draft matrix shape {self:?}").into());
                }
            }
            Format::DraftFp8Nk => {
                // TODO(rusty-bends-overhaul): drafter FP8 projections cover only the 16-row draft
                // pass (`o_proj`, MLP, and the drafter FP8 `lm_head`), never the target readout.
                if self.batches != 1 || !self.takes_rows(16) || self.m == PREFILL_ROWS {
                    return Err(format!("unsupported DFlash2 FP8 draft shape {self:?}").into());
                }
                let ok = matches!(
                    (self.k, self.n),
                    (super::DG_Q_DIM, HIDDEN)
                        | (HIDDEN, INTER)
                        | (INTER, HIDDEN)
                        | (HIDDEN, HEAD_BLOCK | HEAD_LAST)
                );
                if !ok {
                    return Err(format!("unqualified DFlash2 FP8 draft shape {self:?}").into());
                }
            }
            Format::Scores => {
                if (self.batches != N_KV_HEADS && self.batches != super::DG_KV_HEADS)
                    || self.k != HEAD_DIM
                    || (self.n != KV_CHUNK && self.n != SWA_RING)
                    || self.m == 0
                    || !self.m.is_multiple_of(16)
                    || self.m > PF_SWA_M_ATTN
                {
                    return Err(format!("unqualified Muse Glimmer Scores shape {self:?}").into());
                }
            }
            Format::Values => {
                if (self.batches != N_KV_HEADS && self.batches != super::DG_KV_HEADS)
                    || (self.k != PV_CHUNK && self.k != SWA_RING)
                    || self.n != HEAD_DIM
                    || self.m == 0
                    || !self.m.is_multiple_of(16)
                    || self.m > PF_SWA_M_ATTN
                {
                    return Err(format!("unqualified Muse Glimmer Values shape {self:?}").into());
                }
            }
        }
        Ok(())
    }

    pub(super) fn bytes(self) -> Result<[u64; 3]> {
        self.validate_shape()?;
        let input = if matches!(self.kind, Format::Fp8Nk | Format::DraftFp8Nk) { 1 } else { 2 };
        let output = if self.kind == Format::Scores { 4 } else { 2 };
        operand_bytes(self.m, self.k, self.n, input, output)
            .ok_or_else(|| Error::from("Muse Glimmer projection extent overflow"))
    }

    pub(super) fn products(self, buffers: [Span; 3]) -> Result<Vec<Operation>> {
        let bytes = self.bytes()?;
        check_operands(&buffers, bytes, self.batches)
            .map_err(|idx| format!("invalid Muse Glimmer operand {idx} for {self:?} at {buffers:?}"))?;
        // (rows of many lanes are more tiles than one lane's or a prompt tile's panel)
        let max_tiles = if self.n == VOCAB_PAD && self.m > 16 && self.m != PREFILL_ROWS || self.m > 64 && self.m <= MAX_JOINT_ROWS { 256 } else { 64 };
        let mut out = Vec::with_capacity(self.batches as usize);
        for i in 0..self.batches {
            let [a, b, c] = operand_batch(&buffers, i, bytes, bytes)?;
            match self.kind {
                Format::Bf16Nk | Format::DraftNk => {
                    let long = (self.k > 8192 || self.n.is_multiple_of(512))
                        && (4096..=32768).contains(&self.k)
                        && self.k.is_multiple_of(128);
                    let g = if long {
                        // The shared walk: the panel for PREFILL_ROWS, the long walk (repeated
                        // up to sixteen lanes) for the batch rows.
                        crate::engine::direct_dense::bf16_nk(self.m, self.k, self.n, [a, b, c])?
                    } else {
                        Gemm::bf16(
                            self.m,
                            self.k,
                            self.n,
                            bf(a, self.k),
                            bf(b, self.n),
                            bf(c, self.n),
                        )?
                    };
                    if g.tile_count() > max_tiles {
                        return Err(format!(
                            "Muse Glimmer GEMM {self:?} exceeded {max_tiles} tiles ({})",
                            g.tile_count()
                        )
                        .into());
                    }
                    out.push(Operation::Gemm(g));
                }
                Format::Fp8Nk | Format::DraftFp8Nk => {
                    // The shared walk of the BF16 products, over FP8 operands. A row's result does
                    // not depend on M.
                    let g = crate::engine::direct_dense::fp8_nk(self.m, self.k, self.n, [a, b, c])?;
                    if g.tile_count() > max_tiles {
                        return Err(format!(
                            "Muse Glimmer FP8 GEMM {self:?} exceeded {max_tiles} tiles ({})",
                            g.tile_count()
                        )
                        .into());
                    }
                    out.push(Operation::Gemm(g));
                }
                Format::Scores => {
                    // Every qualified height fits one product: the shared walk returns one.
                    out.extend(crate::engine::direct_dense::f32_rows(self.m, self.k, self.n, BLayout::Nk, [a, b, c])?);
                }
                Format::Values => {
                    // Both SWA_RING (2560) and PV_CHUNK (8192) fit in a single MME BF16 GEMM.
                    let g = Gemm::bf16(
                        self.m,
                        self.k,
                        self.n,
                        Bf16Matrix::new(a.address(), a.bytes(), self.k),
                        Bf16Matrix::new(b.address(), b.bytes(), self.n),
                        Bf16Matrix::new(c.address(), c.bytes(), self.n),
                    )?;
                    out.push(Operation::Gemm(g));
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
pub(super) fn fc_products(
    taps_cat: Span,
    fc_slabs: Span,
    partials: [Span; 5],
) -> Result<Vec<Operation>> {
    fc_products_rows(16, taps_cat, fc_slabs, partials)
}

pub(super) fn fc_products_rows(
    m: u32,
    taps_cat: Span,
    fc_slabs: Span,
    partials: [Span; 5],
) -> Result<Vec<Operation>> {
    let (k, n) = (HIDDEN, HIDDEN);
    let a_slab = u64::from(m) * u64::from(k) * 2;
    let b_slab = u64::from(n) * u64::from(k) * 2;
    let c_slab = u64::from(m) * u64::from(n) * 2;
    for s in [taps_cat, fc_slabs].into_iter().chain(partials) {
        if !s.address().is_multiple_of(CACHE_LINE) {
            return Err("fc operand is not cache-line aligned".into());
        }
    }
    if taps_cat.bytes() != 5 * a_slab
        || fc_slabs.bytes() != 5 * b_slab
        || partials.iter().any(|c| c.bytes() != c_slab)
    {
        return Err("fc operand byte size mismatch".into());
    }
    let mut out = Vec::with_capacity(5);
    for (i, c) in partials.into_iter().enumerate() {
        let a_i = taps_cat.subspan(i as u64 * a_slab, a_slab)?;
        let b_i = fc_slabs.subspan(i as u64 * b_slab, b_slab)?;
        let g = if m == PREFILL_ROWS {
            let panel = Gemm::bf16_panel_nk(m, k, n, bf(a_i, k), bf(b_i, k), bf(c, n))?;
            panel.with_panel_walk(m, n, false).unwrap_or(panel)
        } else {
            let g = Gemm::bf16_long_nk(m, k, n, bf(a_i, k), bf(b_i, k), bf(c, n))?;
            g.with_repeated_nk(32768).unwrap_or(g)
        };
        if g.tile_count() > 64 {
            return Err("fc GEMM exceeded 64 tiles".into());
        }
        out.push(Operation::Gemm(g));
    }
    Ok(out)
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
    fn attention_rejects_invalid_operands_before_slicing() {
        let d = Dense::dg_attn_values(64, SWA_RING);
        crate::engine::direct_dense::assert_invalid_operands(d.bytes().unwrap(), d.batches, |spans, i| {
            let err = d.products(spans).err().unwrap();
            assert_eq!(err.to_string(), format!("invalid Muse Glimmer operand {i} for {d:?} at {spans:?}"));
        });
    }

    #[test]
    fn attention_descriptors_follow_each_target_and_draft_head() -> Result<()> {
        use g2cf_mme_desc::{Fp32Gemm, Fp32Matrix};

        for d in [
            Dense::attn_scores(16, KV_CHUNK),
            Dense::attn_values(16, PV_CHUNK),
            Dense::dg_attn_scores(64, SWA_RING),
            Dense::dg_attn_values(64, SWA_RING),
        ] {
            let Dense { m, k, n, batches, kind } = d;
            let spans = reserve(d);
            let ops = d.products(spans)?;
            assert_eq!(ops.len(), batches as usize);
            for (i, op) in ops.iter().enumerate() {
                let at = |j: usize, bytes| spans[j].address() + i as u64 * bytes;
                let (x, w, y) = (u64::from(m * k) * 2, u64::from(k * n) * 2, u64::from(m * n));
                let a = Bf16Matrix::new(at(0, x), x, k);
                let b = Bf16Matrix::new(at(1, w), w, HEAD_DIM);
                match (kind, op) {
                    (Format::Scores, Operation::Fp32(g)) => {
                        let c = Fp32Matrix::new(at(2, y * 4), y * 4, n);
                        assert_eq!(*g, Fp32Gemm::new(m, k, n, BLayout::Nk, a, b, c)?);
                    }
                    (Format::Values, Operation::Gemm(g)) => {
                        let c = Bf16Matrix::new(at(2, y * 2), y * 2, n);
                        assert_eq!(*g, Gemm::bf16(m, k, n, a, b, c)?);
                    }
                    _ => panic!("unexpected descriptor for {d:?}"),
                }
            }
        }
        Ok(())
    }

    #[test]
    fn all_muse_glimmer_shapes_build_valid_mme_descriptors() {
        for (k, n) in [
            (HIDDEN, Q_DIM),
            (HIDDEN, 512),
            (Q_DIM, HIDDEN),
            (HIDDEN, INTER),
            (INTER, HIDDEN),
            (HIDDEN, VOCAB_PAD),
        ] {
            let d = Dense::bf16_nk(1, k, n);
            let spans = reserve(d);
            let ops = d.products(spans).unwrap_or_else(|e| panic!("{d:?}: {e}"));
            assert_eq!(ops.len(), 1);
            let Operation::Gemm(g) = ops[0] else {
                panic!("expected BF16 GEMM");
            };
            assert_eq!(g.dimensions(), [1, k, n]);
            assert_eq!(g.b_layout(), BLayout::Nk);
        }

        let sc = Dense::attn_scores(16, KV_CHUNK);
        let sc_ops = sc.products(reserve(sc)).unwrap();
        assert_eq!(sc_ops.len(), 2);
        assert!(sc_ops.iter().all(|o| matches!(o, Operation::Fp32(_))));

        let pv = Dense::attn_values(16, PV_CHUNK);
        let pv_ops = pv.products(reserve(pv)).unwrap();
        assert_eq!(pv_ops.len(), N_KV_HEADS as usize);
        assert!(pv_ops.iter().all(|o| matches!(o, Operation::Gemm(_))));

        // Reject non-Muse-Glimmer shapes (e.g. Qwen's 5120x17408).
        let bad = Dense::bf16_nk(1, 5120, 17408);
        assert!(bad.bytes().is_err());
    }

    #[test]
    fn fp8_projections_build_valid_descriptors_for_every_tile_height() {
        for m in [1, 16, 32, 64, PREFILL_ROWS] {
            for (k, n) in [
                (HIDDEN, Q_DIM),
                (HIDDEN, 512),
                (Q_DIM, HIDDEN),
                (HIDDEN, INTER),
                (INTER, HIDDEN),
            ] {
                let d = Dense::fp8_nk(m, k, n);
                let [a, b, c] = d.bytes().unwrap();
                assert_eq!((a, b, c), (u64::from(m * k), u64::from(k * n), u64::from(m * n) * 2));
                let ops = d.products(reserve(d)).unwrap_or_else(|e| panic!("{d:?}: {e}"));
                assert_eq!(ops.len(), 1);
                let Operation::Gemm(g) = ops[0] else {
                    panic!("expected FP8 GEMM");
                };
                assert_eq!(g.dimensions(), [m, k, n]);
                assert!(g.tile_count() <= 64);
            }
        }
        for n in [VOCAB_PAD, HEAD_BLOCK, HEAD_LAST] {
            assert!(Dense::fp8_nk(1, HIDDEN, n).bytes().is_ok());
        }
        assert!(Dense::fp8_nk(1, 5120, 17408).bytes().is_err());
        assert!(Dense::fp8_nk(0, HIDDEN, Q_DIM).bytes().is_err());
        assert!([65, 272].iter().all(|&m| Dense::fp8_nk(m, HIDDEN, Q_DIM).bytes().is_err()));
    }

    /// The products of a drafted step of 2 to 16 lanes, and of the drafter's rows of a step of one row each.
    #[test]
    fn the_rows_of_several_lanes_build_valid_products() {
        use super::super::{DG_KP, DG_KV_DIM, DG_Q_DIM};
        let same = [(HIDDEN, INTER), (INTER, HIDDEN)];
        let target = [(HIDDEN, Q_DIM), (HIDDEN, 512), (Q_DIM, HIDDEN)];
        let drafter = [(HIDDEN, DG_Q_DIM), (HIDDEN, DG_KV_DIM), (DG_Q_DIM, HIDDEN), (HIDDEN, DG_KP), (HIDDEN, HEAD_BLOCK), (HIDDEN, HEAD_LAST)];
        for m in (2..=16).map(|lanes| 16 * lanes) {
            let mut all: Vec<Dense> = Vec::new();
            for (k, n) in target.into_iter().chain(same) {
                all.extend([Dense::bf16_nk(m, k, n), Dense::fp8_nk(m, k, n)]);
            }
            all.extend((0..HEAD_BLOCKS).map(|j| Dense::bf16_nk(m, HIDDEN, head_columns(j))));
            all.extend(drafter.into_iter().chain(same).map(|(k, n)| Dense::draft_nk(m, k, n)));
            all.extend([(DG_Q_DIM, HIDDEN), (HIDDEN, HEAD_BLOCK), (HIDDEN, HEAD_LAST)].into_iter().chain(same).map(|(k, n)| Dense::draft_fp8_nk(m, k, n)));
            for d in all {
                let ops = d.products(reserve(d)).unwrap_or_else(|e| panic!("{d:?}: {e}"));
                assert!(ops.iter().all(|o| matches!(o, Operation::Gemm(g) if g.dimensions()[0] == m)), "{d:?}");
            }
        }
        for m in (1..=16).chain((2..=16).map(|lanes| 16 * lanes)) {
            let mut ar = Arena::hbm(0x1001_6000_8000_0000, 8 << 30).unwrap();
            let mut take = |bytes: u32| ar.persistent(u64::from(bytes) * 2, CACHE_LINE).unwrap();
            let (a, b) = (take(5 * m * HIDDEN), take(5 * HIDDEN * HIDDEN));
            let partials = [(); 5].map(|()| take(m * HIDDEN));
            assert_eq!(fc_products_rows(m, a, b, partials).unwrap_or_else(|e| panic!("{m} rows: {e}")).len(), 5);
        }
    }

    /// The blocks of a readout are the tiles that one product of the whole vocabulary has at 16 rows or fewer.
    #[test]
    fn the_head_blocks_take_no_more_tiles_than_one_product() {
        let tiles = |d: Dense| match d.products(reserve(d)).unwrap()[..] {
            [Operation::Gemm(g)] => g.tile_count(),
            _ => panic!("expected one product of {d:?}"),
        };
        for m in [1, 16] {
            let blocks: u32 = (0..HEAD_BLOCKS).map(|j| tiles(Dense::bf16_nk(m, HIDDEN, head_columns(j)))).sum();
            assert_eq!(blocks, tiles(Dense::bf16_nk(m, HIDDEN, VOCAB_PAD)), "{m} rows");
        }
        assert_eq!(tiles(Dense::draft_nk(16, HIDDEN, HEAD_BLOCK)), 1);
    }

    #[test]
    fn block_and_draft_shapes_build_valid_mme_descriptors() {
        for (k, n) in [
            (HIDDEN, Q_DIM),
            (HIDDEN, 512),
            (Q_DIM, HIDDEN),
            (HIDDEN, INTER),
            (INTER, HIDDEN),
            (HIDDEN, VOCAB_PAD),
        ] {
            let d = Dense::bf16_nk(16, k, n);
            let ops = d.products(reserve(d)).unwrap_or_else(|e| panic!("{d:?}: {e}"));
            assert_eq!(ops.len(), 1);
        }
        let sc_swa = Dense::attn_scores(256, SWA_RING);
        assert_eq!(sc_swa.products(reserve(sc_swa)).unwrap().len(), 2);
        let pv_swa = Dense::attn_values(256, SWA_RING);
        assert_eq!(pv_swa.products(reserve(pv_swa)).unwrap().len(), 2);
        let sc = Dense::attn_scores(256, KV_CHUNK);
        assert_eq!(sc.products(reserve(sc)).unwrap().len(), 2);
        let pv = Dense::attn_values(256, PV_CHUNK);
        assert_eq!(pv.products(reserve(pv)).unwrap().len(), 2);
        for (k, n) in [
            (HIDDEN, super::super::DG_Q_DIM),
            (HIDDEN, super::super::DG_KV_DIM),
            (super::super::DG_Q_DIM, HIDDEN),
            (HIDDEN, INTER),
            (INTER, HIDDEN),
            (HIDDEN, super::super::DG_KP),
        ] {
            let d = Dense::draft_nk(16, k, n);
            let ops = d.products(reserve(d)).unwrap_or_else(|e| panic!("{d:?}: {e}"));
            assert_eq!(ops.len(), 1);
        }
        for (k, n) in [
            (super::super::DG_Q_DIM, HIDDEN),
            (HIDDEN, INTER),
            (INTER, HIDDEN),
            (HIDDEN, HEAD_BLOCK),
            (HIDDEN, HEAD_LAST),
        ] {
            let d = Dense::draft_fp8_nk(16, k, n);
            let ops = d.products(reserve(d)).unwrap_or_else(|e| panic!("{d:?}: {e}"));
            assert_eq!(ops.len(), 1);
            let Operation::Gemm(g) = ops[0] else { panic!("expected FP8 draft GEMM") };
            assert!(g.tile_count() <= 64);
        }
        assert!(Dense::draft_fp8_nk(16, HIDDEN, super::super::DG_KV_DIM).bytes().is_err());
        let dsc = Dense::dg_attn_scores(64, SWA_RING);
        assert_eq!(dsc.products(reserve(dsc)).unwrap().len(), 8);
        let dpv = Dense::dg_attn_values(64, SWA_RING);
        assert_eq!(dpv.products(reserve(dpv)).unwrap().len(), 8);
        assert!(Dense::bf16_nk(16, super::super::DG_FC_IN, HIDDEN).bytes().is_err());
        assert!(Dense::draft_nk(16, HIDDEN, 512).bytes().is_err());
        let mut ar = Arena::hbm(0x1001_6000_8000_0000, 8 << 30).unwrap();
        let a = ar
            .persistent(u64::from(super::super::DG_FC_IN) * 16 * 2, CACHE_LINE)
            .unwrap();
        let b = ar
            .persistent(u64::from(super::super::DG_FC_IN) * u64::from(HIDDEN) * 2, CACHE_LINE)
            .unwrap();
        let mut partials = Vec::new();
        for _ in 0..5 {
            partials.push(ar.persistent(u64::from(HIDDEN) * 16 * 2, CACHE_LINE).unwrap());
        }
        let ops = fc_products(a, b, partials.try_into().unwrap()).unwrap();
        assert_eq!(ops.len(), 5);
        assert!(ops.iter().all(|o| matches!(o, Operation::Gemm(_))));
    }

    #[test]
    fn probe_chunk_tile_counts() {
        let sc = Dense::attn_scores(256, KV_CHUNK);
        let mut sc_tiles = 0;
        for op in &sc.products(reserve(sc)).unwrap() {
            if let Operation::Fp32(g) = op {
                sc_tiles += g.tile_count();
            }
        }
        let pv = Dense::attn_values(256, PV_CHUNK);
        let mut pv_tiles = 0;
        for op in &pv.products(reserve(pv)).unwrap() {
            if let Operation::Gemm(g) = op {
                pv_tiles += g.tile_count();
            }
        }
        // One pair = 2 * 16K chunks = 2 * (sc_tiles + 2*pv_tiles + 2 TPC ops); must stay well below 128.
        let pair_dispatches = 2 * (sc_tiles + 2 * pv_tiles + 2);
        eprintln!("16K chunk tiles: sc={sc_tiles} pv_half={pv_tiles} pair_dispatches={pair_dispatches}");
        assert!(
            pair_dispatches < 120,
            "pair dispatches {pair_dispatches} (sc={sc_tiles}, pv_half={pv_tiles}) too close to 128"
        );
    }
}
