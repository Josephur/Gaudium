//! Pinned Direct contracts of the drafter's own TPC programs (`gaudium_df_*`,
//! `gaudium_ds_*`) for Qwen4-35B-A3B-Dflash2: one lane, a block of 8 rows
//! (7 drafts), 2, 4 or 8 verify rows, plus 32 or 64 prompt rows. The
//! 4096-position linear cache and 2432-row rings have separate contracts.
//!
//! A node gets a program only when two readings of it agree:
//! - [`glue`] derives the object, the scalar words and the index space from
//!   the node's operands and attribute bytes by the rules of the graph
//!   compiler's glue (`kernels/glue/gdn_glue.cpp`, `st_glue.cpp`);
//! - [`select`] names the pinned launch: the release object's instruction
//!   digest, every operand as an exact dense view, the scalar words and the
//!   partition over the TPCs.
//!
//! Operands are in slot order, inputs before outputs, as the kernel's
//! `main` declares them. Shapes list the fastest axis first.
//!
//! A descriptor cannot check data. The step owner keeps these for every
//! launch (the reach test replays them against the kernel sources):
//! - `cursor` and `cursor_out` are in `0..=lmax`. With linear caches
//!   `cursor + rows <= 4096`: the context pass stores every verified row.
//! - `sp_depth[t] < 256`, so `cursor + sp_depth[t]` stays inside the
//!   rotation tables of `lmax + 256` rows.
//! - `a_out < rows`: the anchor is `tokens[0, a_out]`.
//! - `df_nofix` holds `{-1, -1}` (linear: no slot move) or `{floor, -1}`
//!   (rings, where a floor of 0 or below means every position below the
//!   cursor, so a zeroed pair is one without a bound). To linear caches a
//!   zeroed pair would admit slot 0 as a context key.
//! - `D*_kcache`, `D*_vcache`, `D*_kblk` and `D*_vblk` hold finite values
//!   from load on. The kernels store only the rows they own, and a zero
//!   probability times a stale non-finite value is not zero.
//!
//! Loads and stores that run past the fastest axis are part of these
//! contracts: a load returns the descriptor's padding value (zero here)
//! and a store is culled lane by lane (tier B, TPC Programming Model,
//! "TPC Program Inputs/Outputs").
use super::batch::{BatchGeometry, BATCH_LANES, K3_ROWS_PER_LANE};
use super::{Element as Kind, Geometry, Kernel, Operand as Slot, WIDTHS};
use crate::engine::qwen4::direct::{
    abi::grid,
    experts::ONE,
    Program,
};
use g2cf_exec::{
    arena::CACHE_LINE,
    packets::PacketError,
    tpc::{
        Element::{Bf16, F32, I32},
        IndexSpace, KernelSpec, Operand,
        Operand::{Input, Output},
        Tensor, ValidateArgs,
    },
};

type Result<T> = std::result::Result<T, String>;

/// Context allocation unit and extent of the linear-only programs.
const POSITIONS: u64 = 4096;
fn valid_limit(lmax: u64) -> bool {
    (POSITIONS..=1_048_576).contains(&lmax) && lmax.is_multiple_of(POSITIONS)
}

/// TPC cores one launch may partition its index space over.
const CORES: u32 = 24;

// The objects this drafter's launches pin, all of them in the module the engines share.
use crate::engine::direct_dflash2::{
    self as shared, ATTN_PREP_G2Q8 as ATTN_PREP, CONV, CONVB, CTX, CTX_RING, IDS, NEXT, POST_G2Q8 as POST, SCORE, SOFTMAX, SOFTMAX_RING,
    TOPK1, TOPK2, WALK,
};

/// One pinned launch.
#[derive(Clone, Copy, Debug)]
struct Pinned {
    file: &'static str,
    text: [u8; 48],
    operands: &'static [Operand],
    dims: &'static [&'static [u32]],
    scalars: &'static [u32],
    space: IndexSpace,
}

impl Pinned {
    // The SDK takes a plain function pointer, so every pinned launch
    // carries the one that checks its own constants.
    const fn with(self, validate: ValidateArgs) -> (Self, ValidateArgs) {
        assert!(self.operands.len() == self.dims.len());
        (self, validate)
    }

    // The two ring-path programs read a pair of FP32 rotation tables.
    // All other axes, operands, grids, objects and scalar words stay fixed.
    fn rotary(&self) -> Option<usize> {
        if self.file == ATTN_PREP.0 { Some(5) }
        else if self.file == CTX_RING.0 { Some(3) }
        else { None }
    }

    // TODO(rusty-bends-overhaul): the SDK sees two equally long, dense rotary
    // views including the entire depth guard. The graph checks the exact limit.
    fn check(
        &self,
        args: &[Tensor],
        scalars: &[u32],
        space: &IndexSpace,
    ) -> std::result::Result<(), PacketError> {
        if args.len() != self.operands.len() || scalars != self.scalars || *space != self.space {
            return Err(PacketError::Job);
        }
        let rotary = self.rotary();
        let extent = if let Some(first) = rotary {
            let bytes = args[first].buffer.bytes();
            let rows = bytes / (128 * 4);
            if !bytes.is_multiple_of(128 * 4) || !valid_limit(rows.saturating_sub(256))
                || bytes != args[first + 1].buffer.bytes()
            {
                return Err(PacketError::Job);
            }
            [128, rows as u32]
        } else {
            [0, 0]
        };
        for (i, ((arg, op), dims)) in args.iter().zip(self.operands).zip(self.dims).enumerate() {
            let dims = if rotary.is_some_and(|first| (first..=first+1).contains(&i)) { &extent[..] } else { *dims };
            let (Input(element) | Output(element)) = *op;
            let elements: u64 = dims.iter().copied().map(u64::from).product();
            if !arg.buffer.address().is_multiple_of(CACHE_LINE)
                || *arg != Tensor::dense(arg.buffer, dims)?
                || arg.buffer.bytes() != element.bytes() * elements
            {
                return Err(PacketError::Job);
            }
        }
        Ok(())
    }
}

macro_rules! pinned {
    ($object:expr, $space:expr, $scalars:expr, $($op:expr => $dims:expr),+ $(,)?) => {{
        const P: Pinned = Pinned {
            file: $object.0,
            text: $object.1,
            operands: &[$($op),+],
            dims: &[$(&$dims),+],
            scalars: &$scalars,
            space: $space,
        };
        P.with(|args, scalars, space| P.check(args, scalars, space))
    }};
}

// Operands and scalar words that name the verify rows are constants of a
// launch, so each width has its own.
macro_rules! per_width {
    ($rows:expr, |$t:ident| $launch:expr) => {
        match $rows {
            2 => {
                const $t: u32 = 2;
                $launch
            }
            4 => {
                const $t: u32 = 4;
                $launch
            }
            32 => {
                const $t: u32 = 32;
                $launch
            }
            64 => {
                const $t: u32 = 64;
                $launch
            }
            // `contract` admits no other width.
            _ => {
                const $t: u32 = 8;
                $launch
            }
        }
    };
}

fn is_custom(guid: &str) -> bool {
    guid.starts_with("gaudium_df_") || guid.starts_with("gaudium_ds_")
}

fn refuse(k: &Kernel, why: impl std::fmt::Display) -> String {
    format!("Direct DFlash2 drafter: {} ({}) {why}", k.node, k.guid)
}

fn word(n: u64) -> Result<u32> {
    u32::try_from(n).map_err(|_| format!("drafter dimension {n} exceeds 32 bits"))
}

/// What the graph compiler's glue instantiates for a node.
#[derive(Debug, PartialEq, Eq)]
struct Glue {
    file: &'static str,
    scalars: Vec<u32>,
    /// Points of the one-dimensional index space.
    points: u64,
}

// TODO(rusty-bends-overhaul): Object, scalar words and index space follow the glue's rules for exactly the node's operands and attribute bytes.
fn glue(k: &Kernel) -> Result<Glue> {
    let (words, rest) = k.params.as_chunks::<4>();
    let params: Vec<u32> = words.iter().map(|w| u32::from_le_bytes(*w)).collect();
    let dims = k.inputs.iter().chain(&k.outputs).map(|t| t.dims.iter().map(|&d| word(d)).collect()).collect::<Result<Vec<Vec<u32>>>>()?;
    let launch = shared::launch(&k.guid, &params, &dims.iter().map(|d| &d[..]).collect::<Vec<_>>())
        .filter(|_| rest.is_empty())
        .ok_or_else(|| refuse(k, format!("has parameters {params:?} or a shape {dims:?} its glue rejects")))?;
    let ops = k.inputs.iter().map(|t| Input(element(t))).chain(k.outputs.iter().map(|t| Output(element(t))));
    if !ops.eq(launch.ops.iter().copied()) {
        return Err(refuse(k, "has operands its glue rejects"));
    }
    // The 16-query, 2-key-head builds are the only pinned head geometry.
    if [shared::ATTN_PREP, shared::POST].contains(&launch.object) {
        return Err(refuse(k, "has 32 query and 8 key heads, not 16 and 2"));
    }
    Ok(Glue { file: launch.object.0, scalars: launch.scalars, points: launch.points.into() })
}

fn element(t: &Slot) -> g2cf_exec::tpc::Element {
    match t.element {
        Kind::Bf16 => Bf16,
        Kind::F32 => F32,
        Kind::I32 => I32,
    }
}

// TODO(rusty-bends-overhaul): Each kernel has one pinned launch per verify width, cache form and draft vocabulary; nothing else is selected.
fn select(k: &Kernel, read: &Glue, rows: u64) -> Result<(Pinned, ValidateArgs)> {
    // A variant the node does not match is refused by `agree`.
    Ok(match k.guid.as_str() {
        // x, coefficients, base kernel -> y. 16 blocks of 128 channels.
        // Scalars: rows, feature offset of the side, tap offset.
        "gaudium_df_conv" => {
            macro_rules! side {
                ($foff:literal) => {
                    pinned!(CONV, grid([16, 1], 1), [8, $foff, 128],
                        Input(Bf16) => [2048, 8],
                        Input(F32) => [512, 8],
                        Input(F32) => [2048, 2],
                        Output(Bf16) => [2048, 8],
                    )
                };
            }
            match read.scalars[1] {
                0 => side!(0),
                _ => side!(256),
            }
        }
        // q, k, v, q norm, k norm, cos, sin, cursor_out -> q rows per KV
        // head, block keys, block values. 16 query heads, then 2 key heads.
        "gaudium_df_attn_prep" => pinned!(ATTN_PREP, grid([18, 1], 1), [8],
            Input(Bf16) => [2048, 8],
            Input(Bf16) => [256, 8],
            Input(Bf16) => [256, 8],
            Input(F32) => [128],
            Input(F32) => [128],
            Input(F32) => [128, 4352],
            Input(F32) => [128, 4352],
            Input(I32) => [1],
            Output(Bf16) => [128, 64, 2],
            Output(Bf16) => [128, 128, 2],
            Output(Bf16) => [128, 128, 2],
        ),
        // k, v, k norm, cos, sin, cursor, depth, fix -> key and value
        // caches. Only the verified rows' slots are stored.
        "gaudium_df_ctx" => per_width!(rows, |T| pinned!(CTX, grid([2, 1], 1), [T],
            Input(Bf16) => [256, T],
            Input(Bf16) => [256, T],
            Input(F32) => [128],
            Input(F32) => [128, 4352],
            Input(F32) => [128, 4352],
            Input(I32) => [1],
            Input(I32) => [T],
            Input(I32) => [2],
            Output(Bf16) => [128, 4096, 2],
            Output(Bf16) => [128, 4096, 2],
        )),
        // The same pass into rings: slot = position mod 2432.
        "gaudium_ds_ctxr" => per_width!(rows, |T| pinned!(CTX_RING, grid([2, 1], 1), [T, 2432],
            Input(Bf16) => [256, T],
            Input(Bf16) => [256, T],
            Input(F32) => [128],
            Input(F32) => [128, 4352],
            Input(F32) => [128, 4352],
            Input(I32) => [1],
            Input(I32) => [T],
            Input(I32) => [2],
            Output(Bf16) => [128, 2432, 2],
            Output(Bf16) => [128, 2432, 2],
        )),
        // Context scores, block scores, cursor_out, fix -> context and
        // block probabilities. One point per query row and KV head.
        // Scalars: block rows, cache rows, window.
        "gaudium_ds_softmax" => pinned!(SOFTMAX, grid([128, 1], 8), [8, 4096, 2048],
            Input(F32) => [4096, 64, 2],
            Input(F32) => [128, 64, 2],
            Input(I32) => [1],
            Input(I32) => [2],
            Output(Bf16) => [4096, 64, 2],
            Output(Bf16) => [128, 64, 2],
        ),
        "gaudium_ds_softr" => pinned!(SOFTMAX_RING, grid([128, 1], 8), [8, 2432, 2048],
            Input(F32) => [2432, 64, 2],
            Input(F32) => [128, 64, 2],
            Input(I32) => [1],
            Input(I32) => [2],
            Output(Bf16) => [2432, 64, 2],
            Output(Bf16) => [128, 64, 2],
        ),
        // Attention rows per KV head -> one row of 16 heads per block row.
        "gaudium_df_post" => pinned!(POST, grid([16, 1], 1), [8],
            Input(Bf16) => [128, 64, 2],
            Output(Bf16) => [2048, 8],
        ),
        // Logits -> the top 16 of each of 32 chunks per row. One point per
        // chunk and row. Scalars: chunks, 128-wide vectors of a row.
        "gaudium_df_topk1" => {
            macro_rules! vocabulary {
                ($v:literal) => {
                    pinned!(TOPK1, grid([256, 1], 16), [32, $v / 128],
                        Input(Bf16) => [$v, 8],
                        Output(F32) => [64, 32, 8],
                        Output(I32) => [64, 32, 8],
                    )
                };
            }
            match read.scalars[1] {
                1940 => vocabulary!(248320),
                _ => vocabulary!(98304),
            }
        }
        // Chunk lists -> the top 16 ids and values of each row.
        "gaudium_df_topk2" => pinned!(TOPK2, grid([8, 1], 1), [32],
            Input(F32) => [64, 32, 8],
            Input(I32) => [64, 32, 8],
            Output(I32) => [16, 8],
            Output(F32) => [16, 8],
        ),
        // Candidates, their logits, projection, predecessor and successor
        // tables by token id, block ids -> pair scores of the 7 steps.
        "gaudium_df_score" => pinned!(SCORE, grid([7, 1], 1), [],
            Input(I32) => [16, 8],
            Input(F32) => [16, 8],
            Input(Bf16) => [256, 8],
            Input(Bf16) => [256, 248320],
            Input(Bf16) => [256, 248320],
            Input(I32) => [8],
            Output(F32) => [16, 16, 7],
        ),
        // Scores, candidates -> the 7 drafts and their two runners-up.
        "gaudium_df_walk" => pinned!(WALK, ONE, [],
            Input(F32) => [16, 16, 7],
            Input(I32) => [16, 8],
            Output(I32) => [7],
            Output(I32) => [7],
            Output(I32) => [7],
        ),
        // tokens, a_out -> the block's ids: the anchor, then 7 masks.
        // Scalar: the checkpoint's mask token.
        "gaudium_df_ids" => per_width!(rows, |T| pinned!(IDS, ONE, [248077],
            Input(I32) => [1, T],
            Input(I32) => [1],
            Output(I32) => [8],
        )),
        // tokens, a_out, drafts, runners-up -> the next step's 8 ids: the
        // anchor and the whole chain of 7. No runner-up is read.
        "gaudium_df_next" => per_width!(rows, |T| pinned!(NEXT, ONE, [7],
            Input(I32) => [1, T],
            Input(I32) => [1],
            Input(I32) => [7],
            Input(I32) => [7],
            Input(I32) => [7],
            Output(I32) => [8],
        )),
        _ => return Err(refuse(k, "has no pinned Direct program")),
    })
}

// TODO(rusty-bends-overhaul): A program is returned only when the node, its glue reading and the pinned launch agree in object, scalars, index space and every operand.
fn agree(k: &Kernel, read: &Glue, pinned: &Pinned, lmax: u64) -> Result<()> {
    let s = pinned.space;
    let whole = s.base == [0; 5]
        && s.first_tpc == 0
        && s.grid[1..] == [1; 4]
        && s.box_size[1..] == [1; 4]
        && s.box_size[0] > 0
        && s.grid[0].is_multiple_of(s.box_size[0])
        && s.grid[0] / s.box_size[0] <= CORES;
    if read.file != pinned.file
        || read.scalars != pinned.scalars
        || read.points != u64::from(s.grid[0])
        || !whole
    {
        return Err(refuse(
            k,
            format!(
                "is {} with scalars {:?} over {} points, pinned as {} with {:?} over {}",
                read.file, read.scalars, read.points, pinned.file, pinned.scalars, s.grid[0]
            ),
        ));
    }
    let have = k
        .inputs
        .iter()
        .map(|t| (true, t))
        .chain(k.outputs.iter().map(|t| (false, t)));
    if k.inputs.len() + k.outputs.len() != pinned.operands.len() {
        return Err(refuse(
            k,
            "has another operand count than its pinned program",
        ));
    }
    let extent = [128, (lmax + 256) as u32];
    for (i, (((input, t), op), dims)) in have.zip(pinned.operands).zip(pinned.dims).enumerate() {
        let dims = if pinned.rotary().is_some_and(|first| (first..=first+1).contains(&i)) { &extent[..] } else { *dims };
        let element = element(t);
        let want = if input {
            Input(element)
        } else {
            Output(element)
        };
        if want != *op
            || !t
                .dims
                .iter()
                .copied()
                .eq(dims.iter().copied().map(u64::from))
        {
            return Err(refuse(
                k,
                format!(
                    "binds {} as {:?} {:?}, pinned as {op:?} {dims:?}",
                    t.name, t.element, t.dims
                ),
            ));
        }
    }
    Ok(())
}

/// The pinned Direct program of one of the drafter's own kernels in a step
/// of `geometry`, `None` for any other kernel, or why this node is not
/// covered. Nothing is narrowed or defaulted.
///
/// Launches of one object may differ in scalar words and shapes
/// (`gaudium_df_conv` has two, the context pass and the ids one per
/// width), so the owner stages an object once and takes scalars and index
/// space from the program of each launch.
pub(in crate::engine::qwen4::direct) fn contract(
    kernel: &Kernel,
    geometry: Geometry,
) -> Result<Option<Program>> {
    if !is_custom(&kernel.guid) {
        return Ok(None);
    }
    if !WIDTHS.contains(&geometry.rows) || !valid_limit(geometry.lmax)
        || (geometry.lmax != POSITIONS && matches!(kernel.guid.as_str(), "gaudium_df_ctx" | "gaudium_ds_softmax"))
    {
        return Err(refuse(
            kernel,
            format!(
                "has unsupported Direct geometry {} at {}",
                geometry.rows, geometry.lmax
            ),
        ));
    }
    let read = glue(kernel)?;
    let (pinned, validate) = select(kernel, &read, geometry.rows)?;
    agree(kernel, &read, &pinned, geometry.lmax)?;
    Ok(Some(Program {
        file: pinned.file,
        spec: KernelSpec {
            text_sha384: pinned.text,
            operands: pinned.operands,
            scalar_words: pinned.scalars.len(),
            validate,
        },
        scalars: pinned.scalars,
        space: pinned.space,
    }))
}

/// Glue reading for B=2 batched custom kernels (`kernels/glue/sp_glue.cpp` for
/// `gaudium_df_convb`, plus existing glue rules for shared 16-row top-k and per-slot kernels).
// TODO(rusty-bends-overhaul): Batched convb must reset history every blk rows and never accept single-block conv across stacked lanes.
fn glue_batched(k: &Kernel) -> Result<Glue> {
    if k.guid == "gaudium_df_conv" {
        return Err(refuse(
            k,
            "single-block conv is forbidden in batched mode; require gaudium_df_convb",
        ));
    }
    glue(k)
}

// TODO(rusty-bends-overhaul): Batched B=2 selects only pinned 16-row convb/topk1/topk2 and 4-row per-slot kernels; nothing else is admitted.
fn select_batched(k: &Kernel, read: &Glue) -> Result<(Pinned, ValidateArgs)> {
    Ok(match k.guid.as_str() {
        "gaudium_df_convb" => {
            macro_rules! side {
                ($foff:literal) => {
                    pinned!(CONVB, grid([16, 1], 1), [16, $foff, 128, 8],
                        Input(Bf16) => [2048, 16],
                        Input(F32) => [512, 16],
                        Input(F32) => [2048, 2],
                        Output(Bf16) => [2048, 16],
                    )
                };
            }
            match read.scalars[1] {
                0 => side!(0),
                _ => side!(256),
            }
        }
        "gaudium_df_topk1" => {
            macro_rules! vocabulary {
                ($v:literal) => {
                    pinned!(TOPK1, grid([512, 1], 32), [32, $v / 128],
                        Input(Bf16) => [$v, 16],
                        Output(F32) => [64, 32, 16],
                        Output(I32) => [64, 32, 16],
                    )
                };
            }
            match read.scalars[1] {
                1940 => vocabulary!(248320),
                _ => vocabulary!(98304),
            }
        }
        "gaudium_df_topk2" => pinned!(TOPK2, grid([16, 1], 1), [32],
            Input(F32) => [64, 32, 16],
            Input(I32) => [64, 32, 16],
            Output(I32) => [16, 16],
            Output(F32) => [16, 16],
        ),
        "gaudium_df_conv" => {
            return Err(refuse(
                k,
                "single-block conv is forbidden in batched mode; require gaudium_df_convb",
            ));
        }
        _ => select(k, read, K3_ROWS_PER_LANE)?,
    })
}

/// Pinned Direct program of one custom drafter kernel for a shared-weight single-lane
/// or B=2 K=3 batched step. Single-lane delegates unchanged to [`contract`].
#[allow(dead_code)]
pub(in crate::engine::qwen4::direct) fn contract_batched(
    kernel: &Kernel,
    geometry: BatchGeometry,
) -> Result<Option<Program>> {
    if !is_custom(&kernel.guid) {
        return Ok(None);
    }
    if geometry.lanes == 1 {
        return contract(
            kernel,
            Geometry {
                rows: geometry.rows_per_lane,
                lmax: geometry.lmax,
            },
        );
    }
    if geometry.lanes != BATCH_LANES
        || geometry.rows_per_lane != K3_ROWS_PER_LANE
        || geometry.lmax != POSITIONS
    {
        return Err(refuse(
            kernel,
            format!(
                "is pinned for {BATCH_LANES} lanes x {K3_ROWS_PER_LANE} rows at {POSITIONS} positions, not {} x {} at {}",
                geometry.lanes, geometry.rows_per_lane, geometry.lmax
            ),
        ));
    }
    let read = glue_batched(kernel)?;
    let (pinned, validate) = select_batched(kernel, &read)?;
    agree(kernel, &read, &pinned, POSITIONS)?;
    Ok(Some(Program {
        file: pinned.file,
        spec: KernelSpec {
            text_sha384: pinned.text,
            operands: pinned.operands,
            scalar_words: pinned.scalars.len(),
            validate,
        },
        scalars: pinned.scalars,
        space: pinned.space,
    }))
}

#[cfg(test)]
mod tests;
