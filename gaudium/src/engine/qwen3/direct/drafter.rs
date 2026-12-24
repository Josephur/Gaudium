//! The block drafters a Direct load runs beside its target. Each proposes a block of tokens per step
//! on the card; the programs, the layout, prompt reuse and the request loop take what differs
//! between them from here: the rows of the block, the verify widths, the context they read and the
//! passes of their graphs.
use super::{program_context, whole_pages, ModelSpec, KV_CHUNK, LOOK_BACK};
use crate::engine::qwen3::spec::{self, dflash2::DFlash2Cfg, dspine::DSpineCfg};
use crate::synapse::graph::{GraphBuilder, TensorId};
use std::path::Path;

type Reply<T> = std::result::Result<T, String>;

#[derive(Clone, Debug)]
pub(crate) enum Drafter {
    /// A block of 16 rows, verified whole or over its first 8.
    DSpine(DSpineCfg),
    /// A block of 8 rows with convolutions and a candidate selector, always in BF16.
    DFlash2(DFlash2Cfg),
}

// (a context of one page keeps a row per position: its prompt tiles run in pairs)
/// Positions a prompt pass may write past the cursor of a proposal: three kept 512-row marks and a
/// pending 512-row tile (or the widest verify step of a context of one page).
fn pass_rows(long: bool) -> u64 {
    if long {
        3 * 512 + 512
    } else {
        16
    }
}

impl Drafter {
    /// The checkpoint at `dir` as the DFlash2 drafter of `model`.
    pub fn dflash2(dir: &Path) -> Reply<Self> {
        Ok(Self::DFlash2(DFlash2Cfg::of_drafter(dir)?))
    }
    pub fn name(&self) -> &'static str {
        match self {
            Self::DSpine(_) => "DSpine",
            Self::DFlash2(_) => "DFlash2",
        }
    }
    /// Its name in reports.
    pub fn method(&self) -> &'static str {
        match self {
            Self::DSpine(_) => "dspine",
            Self::DFlash2(_) => "dflash2",
        }
    }
    /// Rows of its block: the anchor and the proposals.
    pub fn rows(&self) -> u32 {
        match self {
            Self::DSpine(d) => d.block as u32,
            Self::DFlash2(d) => d.block as u32,
        }
    }
    /// The proposals a verify step may check, widest first.
    // TODO(rusty-bends-overhaul): the widest width is the whole block, and a width and its anchor
    // are the rows of a verify program.
    pub fn widths(&self) -> &'static [u64] {
        match self {
            Self::DSpine(_) => &[15, 7],
            Self::DFlash2(_) => &[7],
        }
    }
    /// Rows of its context caches when they are rings (0: one row per position).
    pub fn ring(&self) -> u64 {
        match self {
            Self::DSpine(d) => d.ring,
            Self::DFlash2(d) => d.ring,
        }
    }
    /// Positions behind a proposal it reads.
    pub fn window(&self) -> u64 {
        match self {
            Self::DSpine(d) => d.window,
            Self::DFlash2(d) => d.window,
        }
    }
    /// The target's layers it reads.
    pub fn taps(&self) -> &[usize] {
        match self {
            Self::DSpine(d) => &d.taps,
            Self::DFlash2(d) => &d.taps,
        }
    }
    /// Whether its weights are FP8.
    pub fn fp8(&self) -> bool {
        matches!(self, Self::DSpine(d) if d.fp8)
    }
    pub fn check_target(&self, model: &ModelSpec) -> Reply<()> {
        match self {
            Self::DSpine(d) => d.check_target(model),
            Self::DFlash2(d) => d.check_target(model),
        }
    }

    // TODO(rusty-bends-overhaul): a ring retains the draft window, three
    // 512-row prefix marks, a pending prompt tile and the softmax guard.
    /// Plans its caches for the programs of a served context `n` (any whole number of pages: the
    /// memory plan decides whether it fits, the load whether paged attention reaches it).
    pub fn plan(&mut self, n: u64) -> Reply<()> {
        if !whole_pages(n) {
            return Err(format!("unsupported Direct Qwen3.8 context {n}: a multiple of {KV_CHUNK}"));
        }
        let n = program_context(n);
        let long = n > KV_CHUNK;
        match self {
            Self::DSpine(d) => {
                d.window = d.window.min(LOOK_BACK);
                d.plan_context(n, pass_rows(long), long);
            }
            Self::DFlash2(d) => {
                d.window = d.window.min(LOOK_BACK);
                d.plan_context(n, pass_rows(long), long);
            }
        }
        if long != (self.ring() > 0) || matches!(self, Self::DSpine(d) if long && (d.window, d.ring) != (LOOK_BACK, super::RING)) {
            return Err(format!("incompatible Direct {} window", self.name()));
        }
        Ok(())
    }

    /// The step that verifies `rows` rows and proposes the next block.
    pub fn step(&self, s: &ModelSpec, ctx: u64, rows: u64, slots: u64, kernels: &[(String, String)]) -> GraphBuilder {
        match self {
            Self::DSpine(d) => spec::build_spec_step_graph(s, ctx, 1, rows, slots, Some(d), kernels),
            Self::DFlash2(d) => spec::dflash2::build_step_graph(s, d, ctx, 1, rows, slots, kernels),
        }
    }

    /// Its context pass over the `rows` rows of a prompt tile, whose tapped layers are `hs`.
    #[allow(clippy::too_many_arguments)]
    pub fn context(
        &self,
        g: &mut GraphBuilder,
        hs: &[TensorId],
        rows: u64,
        cursor: TensorId,
        depth: TensorId,
        fix: TensorId,
        rope: [TensorId; 2],
        ctx: u64,
    ) {
        let [c, s] = rope;
        match self {
            Self::DSpine(d) => spec::dspine::append_ctx_pass(g, d, hs, rows, cursor, depth, fix, c, s, ctx),
            Self::DFlash2(d) => spec::dflash2::append_ctx_pass(g, d, hs, rows, cursor, depth, fix, c, s, ctx),
        }
    }
}
