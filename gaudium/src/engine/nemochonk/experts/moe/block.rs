//! The expert block behind the interface that all blocks share, and the kernels it needs.

use super::MAX_MOE_CHUNK_ROWS;
use super::config::{MoeBlockConfig, MoeScratchLayout};
use crate::engine::nemochonk::block::{
    BlockBytes, BlockExecCtx, BlockKindImpl, BlockPlanRequest, DagEmitter, ProgramRole, ProgramSpec,
    StateBufferDesc, StepArgs, SublayerKind, TileArgs,
};
use crate::engine::nemochonk::experts::direct_kernels::{DEFS, K};
use crate::engine::nemochonk::experts::weights::{aligned_cl, DensePrecision, MoeWeightSpans};
use crate::engine::nemochonk::spec::{BlockSpec, NemoChonkSpec};

/// Required TPC kernel files for one Shortcut Latent MoE block (BF16 shared expert).
pub const MOE_REQUIRED_KERNELS: &[&str] = &[
    DEFS[K::Mxfp4Deq.idx()].file,
    DEFS[K::Mxfp4DeqSel.idx()].file,
    DEFS[K::Mxfp4MvW1.idx()].file,
    DEFS[K::Mxfp4MvW2.idx()].file,
    DEFS[K::NcRoute.idx()].file,
    DEFS[K::NcRouteP.idx()].file,
    DEFS[K::NcRelu2.idx()].file,
    DEFS[K::NcWresReadNorm.idx()].file,
    DEFS[K::NcWresWrite2.idx()].file,
    DEFS[K::IkW4Plan.idx()].file,
    DEFS[K::IkW4Comb.idx()].file,
    DEFS[K::GaRmsNorm.idx()].file,
];

/// Required TPC kernel files for one Shortcut Latent MoE block with FP8 shared/latent projections.
pub const MOE_FP8_REQUIRED_KERNELS: &[&str] = &[
    DEFS[K::Mxfp4Deq.idx()].file,
    DEFS[K::Mxfp4DeqSel.idx()].file,
    DEFS[K::Mxfp4MvW1.idx()].file,
    DEFS[K::Mxfp4MvW2.idx()].file,
    DEFS[K::NcRoute.idx()].file,
    DEFS[K::NcRouteP.idx()].file,
    DEFS[K::NcWresReadNorm.idx()].file,
    DEFS[K::NcWresReadNormFp8.idx()].file,
    DEFS[K::NcRelu2Fp8.idx()].file,
    DEFS[K::NcWresWrite2S.idx()].file,
    DEFS[K::NcBf16ToFp8Row.idx()].file,
    DEFS[K::NcFp8DescaleBf16.idx()].file,
    DEFS[K::IkW4Plan.idx()].file,
    DEFS[K::IkW4Comb.idx()].file,
    DEFS[K::GaRmsNorm.idx()].file,
];

/// [`BlockKindImpl`] adapter for N4's multi-card placement and worker orchestration.
///
/// Reports exact resident packed MXFP4 + dense weight bytes, exact step/tile scratch bytes,
/// zero per-lane state, and required staged kernels for any [`MoeBlockConfig`].
pub struct NemoChonkExpertsBlock {
    pub cfg: MoeBlockConfig,
}

impl NemoChonkExpertsBlock {
    pub fn new(spec: &NemoChonkSpec, block: &BlockSpec) -> Result<Self, String> {
        Self::new_with_precision(spec, block, DensePrecision::Bf16)
    }

    pub fn new_with_precision(
        spec: &NemoChonkSpec,
        block: &BlockSpec,
        shared_precision: DensePrecision,
    ) -> Result<Self, String> {
        Ok(Self {
            cfg: MoeBlockConfig::from_block_with_precision(spec, block, shared_precision)?,
        })
    }
}

impl BlockKindImpl for NemoChonkExpertsBlock {
    fn kind(&self) -> SublayerKind {
        SublayerKind::Experts
    }

    fn plan_bytes(&self, req: &BlockPlanRequest) -> Result<BlockBytes, String> {
        req.validate()?;
        if req.kind != SublayerKind::Experts {
            return Err(format!("NemoChonkExpertsBlock got non-MoE kind {:?}", req.kind));
        }
        let step_scratch = MoeScratchLayout::plan(&self.cfg, req.max_step_rows)?.total_bytes;
        let tile_scratch = MoeScratchLayout::plan(&self.cfg, req.tile_rows)?.total_bytes;
        let command_bytes = aligned_cl(256 * 1024)?;
        Ok(BlockBytes {
            weights: self.cfg.weights_plan.total_bytes,
            kv_cache_per_lane: 0,
            state_per_lane: 0,
            prefix_state_per_slot: 0,
            step_scratch,
            tile_scratch,
            command_bytes,
            route_bytes: 0,
            host_upload_scratch: self.cfg.weights_plan.host_upload_scratch,
            shared_resident: 0,
        })
    }

    fn state_layout(&self, req: &BlockPlanRequest) -> Result<Vec<StateBufferDesc>, String> {
        req.validate()?;
        Ok(Vec::new())
    }

    fn required_kernels(&self) -> &'static [&'static str] {
        match (self.cfg.shared_precision, self.cfg.latent_precision) {
            (DensePrecision::Bf16, DensePrecision::Bf16) => MOE_REQUIRED_KERNELS,
            _ => MOE_FP8_REQUIRED_KERNELS,
        }
    }

    fn program_specs(&self, req: &BlockPlanRequest) -> Result<Vec<ProgramSpec>, String> {
        req.validate()?;
        let step_chunks = req.max_step_rows.div_ceil(MAX_MOE_CHUNK_ROWS) as usize;
        let tile_chunks = req.tile_rows.div_ceil(MAX_MOE_CHUNK_ROWS) as usize;
        Ok(vec![
            ProgramSpec {
                name: format!("moe_b{}_step_r{}", self.cfg.block_idx, req.max_step_rows),
                role: ProgramRole::DecodeStep { rows: req.max_step_rows },
                max_nodes: 24 * step_chunks,
                command_bytes: 128 * 1024,
            },
            ProgramSpec {
                name: format!("moe_b{}_tile_r{}", self.cfg.block_idx, req.tile_rows),
                role: ProgramRole::PrefillTile { tile_rows: req.tile_rows },
                max_nodes: 24 * tile_chunks,
                command_bytes: 128 * 1024,
            },
        ])
    }

    fn emit_step(
        &self,
        ctx: &BlockExecCtx<'_>,
        step: &StepArgs<'_>,
        out: &mut dyn DagEmitter,
    ) -> Result<(), String> {
        for &kname in self.required_kernels() {
            out.require_kernel(kname)?;
        }
        let _w = MoeWeightSpans::from_map(ctx.weights, self.cfg.block_idx)?;
        let need_scratch = MoeScratchLayout::plan(&self.cfg, step.total_rows)?.total_bytes;
        if ctx.scratch.bytes() < need_scratch {
            return Err(format!(
                "MoE block {} scratch {} < required {} for {} rows",
                self.cfg.block_idx,
                ctx.scratch.bytes(),
                need_scratch,
                step.total_rows
            ));
        }
        Ok(())
    }

    fn emit_tile(
        &self,
        ctx: &BlockExecCtx<'_>,
        tile: &TileArgs,
        out: &mut dyn DagEmitter,
    ) -> Result<(), String> {
        for &kname in self.required_kernels() {
            out.require_kernel(kname)?;
        }
        let _w = MoeWeightSpans::from_map(ctx.weights, self.cfg.block_idx)?;
        let need_scratch = MoeScratchLayout::plan(&self.cfg, tile.tile_rows)?.total_bytes;
        if ctx.scratch.bytes() < need_scratch {
            return Err(format!(
                "MoE block {} scratch {} < required {} for tile_rows={}",
                self.cfg.block_idx,
                ctx.scratch.bytes(),
                need_scratch,
                tile.tile_rows
            ));
        }
        Ok(())
    }
}
