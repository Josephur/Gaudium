//! BF16 Qwen4-35B-A3B point operations for two or four token rows in one
//! program. Every contract reuses the one-row kernel file and text pin. Only
//! the dense row dimension and the index space grow, so row `t` of every
//! output depends on row `t` of the inputs alone.
//!
//! The route producer, the compact plan and the expert gather keep their
//! one-row contracts here. Their multi-row forms belong to the route planner.
// Entered by the multi-row planner. Until it adopts them only tests call these.
#![cfg_attr(not(test), allow(dead_code))]
use super::super::{
    abi::{grid, Signature},
    Program,
};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::PacketError,
    tpc::{
        Element::{Bf16, Fp8_143, F32, I32},
        Operand::{Input, Output},
        Tensor,
    },
};

/// Token rows processed by one program. One row is the single-token path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::engine::qwen4::direct) struct Rows(u32);

impl Rows {
    pub(in crate::engine::qwen4::direct) const TWO: Self = Self(2);
    pub(in crate::engine::qwen4::direct) const FOUR: Self = Self(4);
    pub(in crate::engine::qwen4::direct) const EIGHT: Self = Self(8);
    pub(in crate::engine::qwen4::direct) const SIXTEEN: Self = Self(16);
    pub(in crate::engine::qwen4::direct) const THIRTY_TWO: Self = Self(32);
    pub(in crate::engine::qwen4::direct) const SIXTY_FOUR: Self = Self(64);
    pub(in crate::engine::qwen4::direct) const ALL: [Self; 6] = [
        Self::TWO,
        Self::FOUR,
        Self::EIGHT,
        Self::SIXTEEN,
        Self::THIRTY_TWO,
        Self::SIXTY_FOUR,
    ];

    // TODO(rusty-bends-overhaul): Only the admitted widths have a checked contract. Every other count is refused.
    pub(in crate::engine::qwen4::direct) fn new(rows: u64) -> Result<Self, String> {
        match rows {
            2 => Ok(Self::TWO),
            4 => Ok(Self::FOUR),
            8 => Ok(Self::EIGHT),
            16 => Ok(Self::SIXTEEN),
            32 => Ok(Self::THIRTY_TWO),
            64 => Ok(Self::SIXTY_FOUR),
            1 => Err("one row uses the single-token contracts".into()),
            _ => Err(format!("no direct contract for {rows} token rows")),
        }
    }

    pub(in crate::engine::qwen4::direct) const fn get(self) -> u32 {
        self.0
    }

    /// Bytes of `rows` dense rows of `elements` values of `width` bytes.
    pub(in crate::engine::qwen4::direct) const fn bytes(self, elements: u32, width: u64) -> u64 {
        self.0 as u64 * elements as u64 * width
    }
}

// The row program keeps the audited file and text digest. A contract with
// another operand list could bind a tensor to the wrong kernel slot.
fn derive(
    one: Program,
    abi: &'static Signature,
    validate: g2cf_exec::tpc::ValidateArgs,
) -> Option<Program> {
    let rows = abi.program(one.file, one.spec.text_sha384, validate);
    (rows.spec.operands == one.spec.operands && rows.scalars == one.scalars).then_some(rows)
}

macro_rules! rows {
    ($one:expr, $space:expr, $scalars:expr, $($op:expr => $dims:expr),+ $(,)?) => {{
        const ABI: Signature = Signature::new(&[$($op),+], &[$(&$dims),+], &$scalars, $space);
        derive($one, &ABI, |args, scalars, space| ABI.check(args, scalars, space))
    }};
}

/// The contract of a point kernel across `rows` token rows, or `None` when
/// the kernel has no multi-row form here.
///
/// * `silu_fwd_bf16` walks 128-value blocks along the first dimension only.
///   Its `[256, rows]` activation is bound as the flat `[256 * rows, 1]` view
///   of the same bytes, with one box per block.
/// * `gaudium_moe_act` and `argmax_fwd_bf16` take one index-space member per
///   row, so one TPC owns each row.
/// * `gather_fwd_bf16` reads a single token. Use [`embed`].
// TODO(rusty-bends-overhaul): Each row contract differs from the one-row contract only in the row extent and grid.
pub(in crate::engine::qwen4::direct) fn contract(guid: &str, rows: Rows) -> Option<Program> {
    let one = super::contract(guid)?;
    match (guid, rows.get()) {
        ("silu_fwd_bf16", 2) => rows!(
            one, grid([4, 1], 1), [],
            Input(Bf16) => [512, 1],
            Output(Bf16) => [512, 1],
        ),
        ("silu_fwd_bf16", 4) => rows!(
            one, grid([8, 1], 1), [],
            Input(Bf16) => [1024, 1],
            Output(Bf16) => [1024, 1],
        ),
        ("silu_fwd_bf16", 8) => rows!(
            one, grid([16, 1], 1), [],
            Input(Bf16) => [2048, 1],
            Output(Bf16) => [2048, 1],
        ),
        ("silu_fwd_bf16", 16) => rows!(
            one, grid([32, 1], 2), [],
            Input(Bf16) => [4096, 1],
            Output(Bf16) => [4096, 1],
        ),
        ("silu_fwd_bf16", 32) => rows!(
            one, grid([64, 1], 4), [],
            Input(Bf16) => [8192, 1],
            Output(Bf16) => [8192, 1],
        ),
        ("silu_fwd_bf16", 64) => rows!(
            one, grid([128, 1], 8), [],
            Input(Bf16) => [16384, 1],
            Output(Bf16) => [16384, 1],
        ),
        ("gaudium_moe_act", 2) => rows!(
            one, grid([1, 2], 1), [512, 256],
            Input(Bf16) => [512, 2],
            Input(Bf16) => [512, 2],
            Input(F32) => [192, 2, 2],
            Output(Bf16) => [512, 2],
        ),
        ("gaudium_moe_act", 4) => rows!(
            one, grid([1, 4], 1), [512, 256],
            Input(Bf16) => [512, 4],
            Input(Bf16) => [512, 4],
            Input(F32) => [192, 2, 4],
            Output(Bf16) => [512, 4],
        ),
        ("gaudium_moe_act", 8) => rows!(
            one, grid([1, 8], 1), [512, 256],
            Input(Bf16) => [512, 8],
            Input(Bf16) => [512, 8],
            Input(F32) => [192, 2, 8],
            Output(Bf16) => [512, 8],
        ),
        ("gaudium_moe_act", 16) => rows!(
            one, grid([1, 16], 1), [512, 256],
            Input(Bf16) => [512, 16],
            Input(Bf16) => [512, 16],
            Input(F32) => [192, 2, 16],
            Output(Bf16) => [512, 16],
        ),
        ("gaudium_moe_act", 32) => rows!(
            one, super::super::replay::boxes([1,32],[1,2]), [512, 256],
            Input(Bf16) => [512, 32],
            Input(Bf16) => [512, 32],
            Input(F32) => [192, 2, 32],
            Output(Bf16) => [512, 32],
        ),
        ("gaudium_moe_act", 64) => rows!(
            one, super::super::replay::boxes([1,64],[1,4]), [512, 256],
            Input(Bf16) => [512, 64],
            Input(Bf16) => [512, 64],
            Input(F32) => [192, 2, 64],
            Output(Bf16) => [512, 64],
        ),
        ("gaudium_moe_act_fp8", 2) => rows!(
            one, grid([1, 2], 1), [512, 256],
            Input(Bf16) => [512, 2],
            Input(Bf16) => [512, 2],
            Input(F32) => [192, 2, 2],
            Input(F32) => [512],
            Input(F32) => [512],
            Input(F32) => [1],
            Output(Fp8_143) => [512, 2],
        ),
        ("gaudium_moe_act_fp8", 4) => rows!(
            one, grid([1, 4], 1), [512, 256],
            Input(Bf16) => [512, 4],
            Input(Bf16) => [512, 4],
            Input(F32) => [192, 2, 4],
            Input(F32) => [512],
            Input(F32) => [512],
            Input(F32) => [1],
            Output(Fp8_143) => [512, 4],
        ),
        ("gaudium_moe_act_fp8", 8) => rows!(
            one, grid([1, 8], 1), [512, 256],
            Input(Bf16) => [512, 8],
            Input(Bf16) => [512, 8],
            Input(F32) => [192, 2, 8],
            Input(F32) => [512],
            Input(F32) => [512],
            Input(F32) => [1],
            Output(Fp8_143) => [512, 8],
        ),
        ("gaudium_moe_act_fp8", 16) => rows!(
            one, grid([1, 16], 1), [512, 256],
            Input(Bf16) => [512, 16],
            Input(Bf16) => [512, 16],
            Input(F32) => [192, 2, 16],
            Input(F32) => [512],
            Input(F32) => [512],
            Input(F32) => [1],
            Output(Fp8_143) => [512, 16],
        ),
        ("gaudium_moe_act_fp8", 32) => rows!(
            one, super::super::replay::boxes([1,32],[1,2]), [512, 256],
            Input(Bf16) => [512, 32],
            Input(Bf16) => [512, 32],
            Input(F32) => [192, 2, 32],
            Input(F32) => [512],
            Input(F32) => [512],
            Input(F32) => [1],
            Output(Fp8_143) => [512, 32],
        ),
        ("gaudium_moe_act_fp8", 64) => rows!(
            one, super::super::replay::boxes([1,64],[1,4]), [512, 256],
            Input(Bf16) => [512, 64],
            Input(Bf16) => [512, 64],
            Input(F32) => [192, 2, 64],
            Input(F32) => [512],
            Input(F32) => [512],
            Input(F32) => [1],
            Output(Fp8_143) => [512, 64],
        ),
        ("gaudium_hc_comb_norm_fp8", 2) => rows!(
            one, grid([4, 2], 1), [2048, 4],
            Input(Bf16) => [8192, 2],
            Input(Bf16) => [2048, 2],
            Input(Bf16) => [4, 2],
            Input(Bf16) => [2048, 4],
            Input(F32) => [2048],
            Output(Bf16) => [8192, 2],
            Output(Bf16) => [8192, 2],
        ),
        ("gaudium_hc_comb_norm_fp8", 4) => rows!(
            one, grid([4, 4], 1), [2048, 4],
            Input(Bf16) => [8192, 4],
            Input(Bf16) => [2048, 4],
            Input(Bf16) => [4, 4],
            Input(Bf16) => [2048, 4],
            Input(F32) => [2048],
            Output(Bf16) => [8192, 4],
            Output(Bf16) => [8192, 4],
        ),
        ("gaudium_hc_comb_norm_fp8", 8) => rows!(
            one, grid([4, 8], 2), [2048, 4],
            Input(Bf16) => [8192, 8],
            Input(Bf16) => [2048, 8],
            Input(Bf16) => [4, 8],
            Input(Bf16) => [2048, 4],
            Input(F32) => [2048],
            Output(Bf16) => [8192, 8],
            Output(Bf16) => [8192, 8],
        ),
        ("gaudium_hc_comb_norm_fp8", 16) => rows!(
            one, grid([4, 16], 4), [2048, 4],
            Input(Bf16) => [8192, 16],
            Input(Bf16) => [2048, 16],
            Input(Bf16) => [4, 16],
            Input(Bf16) => [2048, 4],
            Input(F32) => [2048],
            Output(Bf16) => [8192, 16],
            Output(Bf16) => [8192, 16],
        ),
        ("gaudium_hc_comb_norm_fp8", 32) => rows!(
            one, super::super::replay::boxes([4, 32], [4, 2]), [2048, 4],
            Input(Bf16) => [8192, 32],
            Input(Bf16) => [2048, 32],
            Input(Bf16) => [4, 32],
            Input(Bf16) => [2048, 4],
            Input(F32) => [2048],
            Output(Bf16) => [8192, 32],
            Output(Bf16) => [8192, 32],
        ),
        ("gaudium_hc_comb_norm_fp8", 64) => rows!(
            one, super::super::replay::boxes([4, 64], [4, 4]), [2048, 4],
            Input(Bf16) => [8192, 64],
            Input(Bf16) => [2048, 64],
            Input(Bf16) => [4, 64],
            Input(Bf16) => [2048, 4],
            Input(F32) => [2048],
            Output(Bf16) => [8192, 64],
            Output(Bf16) => [8192, 64],
        ),
        ("argmax_fwd_bf16", 2) => rows!(
            one, grid([2, 1], 1), [],
            Input(Bf16) => [248320, 2],
            Output(I32) => [1, 2],
        ),
        ("argmax_fwd_bf16", 4) => rows!(
            one, grid([4, 1], 1), [],
            Input(Bf16) => [248320, 4],
            Output(I32) => [1, 4],
        ),
        ("argmax_fwd_bf16", 8) => rows!(
            one, grid([8, 1], 1), [],
            Input(Bf16) => [248320, 8],
            Output(I32) => [1, 8],
        ),
        ("argmax_fwd_bf16", 16) => rows!(
            one, grid([16, 1], 1), [],
            Input(Bf16) => [248320, 16],
            Output(I32) => [1, 16],
        ),
        ("argmax_fwd_bf16", 32) => rows!(
            one, grid([32, 1], 2), [],
            Input(Bf16) => [248320, 32],
            Output(I32) => [1, 32],
        ),
        ("argmax_fwd_bf16", 64) => rows!(
            one, grid([64, 1], 4), [],
            Input(Bf16) => [248320, 64],
            Output(I32) => [1, 64],
        ),
        _ => None,
    }
}

/// Bytes of one residual row written by the embedding program.
pub(in crate::engine::qwen4::direct) const RESIDUAL_ROW: u64 = 2 * 8192;

/// The pinned embedding program reads one token and writes one residual row.
/// For `rows` tokens it is launched once per row on that row's views. The
/// launches share only the read-only table.
///
/// A tensor starts on a cache line, so every token ID owns the first word of
/// its own line in `ids`. `residual` is the dense `[8192, rows]` first
/// residual. Its rows are already whole cache lines.
// TODO(rusty-bends-overhaul): Row launches write pairwise disjoint residual rows and read pairwise disjoint token lines.
pub(in crate::engine::qwen4::direct) fn embed(
    rows: Rows,
    table: Span,
    ids: Span,
    residual: Span,
) -> Result<(Program, Vec<[Tensor; 3]>), PacketError> {
    embed_lines(u64::from(rows.get()), table, ids, residual)
}

pub(in crate::engine::qwen4::direct) fn embed_prompt(
    rows: u64,
    table: Span,
    ids: Span,
    residual: Span,
) -> Result<(Program, Vec<[Tensor; 3]>), PacketError> {
    if !super::super::wide_prompt::is_wide_rows(rows) {
        return Err(PacketError::Job);
    }
    embed_lines(rows, table, ids, residual)
}

// TODO(rusty-bends-overhaul): count comes from Rows or the single prompt width.
fn embed_lines(
    count: u64,
    table: Span,
    ids: Span,
    residual: Span,
) -> Result<(Program, Vec<[Tensor; 3]>), PacketError> {
    let one = super::contract("gather_fwd_bf16").ok_or(PacketError::Job)?;
    if ids.bytes() != count * CACHE_LINE || residual.bytes() != count * RESIDUAL_ROW {
        return Err(PacketError::Job);
    }
    let mut launches = Vec::new();
    for row in 0..count {
        let id = ids.subspan(row * CACHE_LINE, 4);
        let out = residual.subspan(row * RESIDUAL_ROW, RESIDUAL_ROW);
        let args = [
            Tensor::dense(table, &[2048, 248320])?,
            Tensor::dense(id.map_err(|_| PacketError::Address)?, &[1])?,
            Tensor::dense(out.map_err(|_| PacketError::Address)?, &[8192, 1])?,
        ];
        (one.spec.validate)(&args, one.scalars, &one.space)?;
        launches.push(args);
    }
    Ok((one, launches))
}

#[cfg(test)]
mod tests;
