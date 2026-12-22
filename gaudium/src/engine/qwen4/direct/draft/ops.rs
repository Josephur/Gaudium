//! Pinned Direct TPC programs for the plain operations of the DFlash2 drafter.
//!
//! The drafter section of a speculative step ([`DraftPlan`]) names every TPC
//! launch by the graph's kernel. This module gives the launches that are not
//! Gaudium's own drafter kernels (`gaudium_*`, pinned elsewhere) a Direct
//! program each: the object, its text pin, the dense view it takes of every
//! operand and one whole distribution round.
//!
//! | Graph kernel | Object | Views (fastest axis first) | Points |
//! |---|---|---|---|
//! | `direct_df_fold_sum` | `direct_df_fold_sum` | five FP32 parts and the BF16 sum, flat `[2048 T]` | 128 elements |
//! | `rms_norm_fwd_bf16` | `ga_rmsnorm` | rows `[2048, R]`, weight `[2048]`, rows `[2048, R]` | one row |
//! | `gather_fwd_bf16` | `direct_df_embed` | table `[2048, 248320]`, tokens `[8]`, rows `[2048, 8]` | one token |
//! | `gather_fwd_i32` | `direct_df_dvmap` | table `[98304]`, rows `[128]`, tokens `[128]`, flat | one candidate |
//! | `cast_bf16_to_f32` | `direct_df_cast` | BF16 `[4096]` to FP32 `[4096]`, flat | 128 elements |
//! | `add_fwd_bf16` | `direct_df_add` | three BF16 `[16384]`, flat | 128 elements |
//! | `mult_fwd_bf16` | `direct_df_mul` | three BF16 `[49152]`, flat | 128 elements |
//! | `silu_fwd_bf16` | `direct_silu` | two BF16 `[49152]`, flat | 128 elements |
//!
//! `T` is the step's verified rows, `R` the rows of a norm (`T` for the
//! context, 8 for the block). An elementwise program reads its operands as one
//! run of elements, so the graph's `[2048, 8]` and `[128, 64, 2]` sums are the
//! same program. The norm's second graph output (the reciprocal norms) has no
//! reader in the section and is not produced ([`Launch::dropped`]).
//!
//! The row norm and the SiLU use special-function tables: their launches go
//! through the SDK owner that holds the verified H6 state. The others launch
//! with the large local memory.
//!
//! The drafter only proposes tokens. A program here need not repeat the
//! arithmetic of the kernel a speculative recipe runs for the same node: the
//! verify decides every token, so a difference changes acceptance, never the
//! reply.
#[cfg(test)]
mod tests;

use super::batch::{BatchGeometry, BatchedBindings, BatchedDraftPlan, BATCH_LANES, K3_ROWS_PER_LANE};
use super::{Bindings, DraftPlan, Element, Geometry, Kernel, Operand, FOLD_SUM, WIDTHS};
use crate::engine::qwen4::direct::{
    abi::{grid, pin, Signature},
    Program,
};
use g2cf_exec::tpc::{
    Element::{Bf16, F32, I32},
    Operand::{Input, Output},
    Tensor,
};

/// Channels of the drafter and of the target's embedding.
const HIDDEN: u64 = 2048;
/// Tokens of a drafted block.
const BLOCK: u64 = 8;
/// Rows of the target's embedding table.
const VOCAB: u64 = 248_320;
/// Rows of the pinned draft vocabulary.
const DRAFT_VOCAB: u64 = 98_304;
/// Candidates of a block: sixteen per position.
const CANDIDATES: u64 = 128;
/// Elements of a kernel-attention coefficient tensor (`[512, 8]`).
const COEFFICIENTS: u64 = 4096;
/// Elements of a residual sum (`[2048, 8]`, `[128, 64, 2]`).
const SUM: u64 = 16_384;
/// Elements of a SwiGLU branch (`[6144, 8]`).
const GATED: u64 = 49_152;
/// Elements one point of an elementwise program covers.
const LANES: u64 = 128;
/// 1e-6 as FP32 bits: the epsilon of every drafter norm.
const EPSILON: u32 = 0x3586_37bd;

const FOLD_SUM_PIN: &str = "d1799d9f281433d26f4f3ca1d7ffd7da0f91032c911f2b9246e6165d467d77e7d62e4b8d827ed98b1fab5d6eda828520";
const NORM_PIN: &str = "e7cdcda1e4e4f4e10512235a939cd204a83e28a9dbcd7a79ac88aa8305476d0ac884fbb3af7c0db25e74b8e9477c1161";
const EMBED_PIN: &str = "f5e4497ecdbf9f854aba49249b7def6875f543492c9fe7e78d2572926c99baae5e7eb730140df400e3a7dccfb1ff794f";
const DVMAP_PIN: &str = "8ce60d4fda3cacc86c493f3d6b2db3b58d94dcc0a49296387f9cda7f2e29ca36179bec1f69c4f4ae9f98b77fa4195313";
const CAST_PIN: &str = "5540fba62054fd1f16cd7fb8cc03d27d6f343749d32861dbf925220a96903fa8b2a03fdb884beb786b6f47c099735e6f";
const ADD_PIN: &str = "16d49ab0209ccb98965f7732fd15980c4c6d3b50bc68238f47372f47f5327671f83681b64b889e0bd1d24d9a91d90d3d";
const MUL_PIN: &str = "b6aabfe3c9ecaf8ebfa32402c4961d420252ca4c74b1f4ec4b34f5447bd631eb98f8421e606a32b1717f4992d1663cb9";
const SILU_PIN: &str = "22a0fb90dda7325eac362797a87549a84d97bf114720cea60118adac832b741ed73527abc9c6512e73d955ba8887e8e5";

// The SDK takes a plain function pointer. A local constant gives each
// program its own validator and keeps descriptors and checks in sync.
macro_rules! program {
    ($file:expr, $pin:expr, $space:expr, $scalars:expr, $($op:expr => $dims:expr),+ $(,)?) => {{
        const ABI: Signature = Signature::new(&[$($op),+], &[$(&$dims),+], &$scalars, $space);
        ABI.program($file, const { pin($pin) }, |args, scalars, space| {
            ABI.check(args, scalars, space)
        })
    }};
}

/// One operand of a program, in slot order: the plan's tensor and the dense
/// view the program takes of all its bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::engine::qwen4::direct) struct View {
    pub name: String,
    pub dims: Vec<u32>,
}

/// One kernel of the plan as a Direct launch.
#[derive(Clone)]
pub(in crate::engine::qwen4::direct) struct Launch {
    pub program: Program,
    /// The program's operands: inputs, then outputs.
    pub views: Vec<View>,
    /// Outputs of the graph's kernel the program does not write. Their bytes
    /// keep whatever they held, so nothing may read them ([`section`]).
    pub dropped: Vec<String>,
}

impl Launch {
    /// The program's tensors on the plan's buffers, checked by the
    /// program's own validator.
    pub(in crate::engine::qwen4::direct) fn tensors(
        &self,
        bindings: &Bindings<'_>,
    ) -> Result<Vec<Tensor>, String> {
        self.tensors_with(|name| bindings.tensor(name))
    }

    /// The program's tensors on a batched plan's buffers, checked by the
    /// program's own validator.
    #[allow(dead_code)]
    pub(in crate::engine::qwen4::direct) fn tensors_batched(
        &self,
        bindings: &BatchedBindings<'_>,
    ) -> Result<Vec<Tensor>, String> {
        self.tensors_with(|name| bindings.tensor(name))
    }

    fn tensors_with(
        &self,
        resolve: impl Fn(&str) -> Result<g2cf_exec::arena::Span, String>,
    ) -> Result<Vec<Tensor>, String> {
        let mut tensors = Vec::with_capacity(self.views.len());
        for view in &self.views {
            let tensor = Tensor::dense(resolve(&view.name)?, &view.dims)
                .map_err(|e| format!("drafter tensor {}: {e:?}", view.name))?;
            tensors.push(tensor);
        }
        (self.program.spec.validate)(&tensors, self.program.scalars, &self.program.space)
            .map_err(|e| format!("{} refuses the drafter's buffers: {e:?}", self.program.file))?;
        Ok(tensors)
    }
}

/// The Direct program of one kernel of a drafter plan. `None` is one of
/// Gaudium's own drafter kernels, which this module does not cover. A plain
/// operation in a shape without a pinned program is an error: nothing is
/// narrowed or skipped.
#[cfg(test)]
pub(in crate::engine::qwen4::direct) fn contract(
    kernel: &super::Kernel,
    geometry: super::Geometry,
) -> Result<Option<crate::engine::qwen4::direct::Program>, String> {
    Ok(launch(kernel, geometry)?.map(|l| l.program))
}

/// Check the pinned kernel and all views before binding.
pub(in crate::engine::qwen4::direct) fn launch(
    kernel: &Kernel,
    geometry: Geometry,
) -> Result<Option<Launch>, String> {
    if kernel.guid.starts_with("gaudium_") {
        return Ok(None);
    }
    if !WIDTHS.contains(&geometry.rows) {
        return Err(refuse(
            kernel,
            &format!("a step of {} rows is not covered", geometry.rows),
        ));
    }
    let (program, views, dropped) = match kernel.guid.as_str() {
        FOLD_SUM => fold_sum(kernel, geometry.rows)?,
        "rms_norm_fwd_bf16" => norm(kernel)?,
        "gather_fwd_bf16" => embed(kernel)?,
        "gather_fwd_i32" => draft_vocabulary(kernel)?,
        "cast_bf16_to_f32" => cast(kernel)?,
        "add_fwd_bf16" => {
            elementwise(kernel, 2, SUM)?;
            let p = program!(
                "direct_df_add_gaudi2.o", ADD_PIN, grid([128, 1], 8), [],
                Input(Bf16) => [16_384],
                Input(Bf16) => [16_384],
                Output(Bf16) => [16_384],
            );
            (p, flat(kernel, SUM), vec![])
        }
        "mult_fwd_bf16" => {
            elementwise(kernel, 2, GATED)?;
            let p = program!(
                "direct_df_mul_gaudi2.o", MUL_PIN, grid([384, 1], 16), [],
                Input(Bf16) => [49_152],
                Input(Bf16) => [49_152],
                Output(Bf16) => [49_152],
            );
            (p, flat(kernel, GATED), vec![])
        }
        // The BF16 exponential, denominator, reciprocal and product of the
        // one-token path's SiLU, at the width of a block.
        "silu_fwd_bf16" => {
            elementwise(kernel, 1, GATED)?;
            let p = program!(
                "direct_silu_gaudi2.o", SILU_PIN, grid([384, 1], 16), [],
                Input(Bf16) => [49_152],
                Output(Bf16) => [49_152],
            );
            (p, flat(kernel, GATED), vec![])
        }
        _ => return Err(refuse(kernel, "the operation has no Direct program")),
    };
    Ok(Some(Launch {
        program,
        views,
        dropped,
    }))
}

/// Every kernel of the plan in order: its launch, or `None` for one of
/// Gaudium's own drafter kernels.
// TODO(rusty-bends-overhaul): No product and no kernel of the section reads an output its program does not write, and each such output is scratch.
pub(in crate::engine::qwen4::direct) fn section(
    plan: &DraftPlan,
) -> Result<Vec<Option<Launch>>, String> {
    let launches = plan
        .kernels
        .iter()
        .map(|k| launch(k, plan.geometry))
        .collect::<Result<Vec<_>, _>>()?;
    for name in launches.iter().flatten().flat_map(|l| &l.dropped) {
        let read_by_kernel = plan
            .kernels
            .iter()
            .find(|k| k.inputs.iter().any(|t| t.name == *name))
            .map(|k| k.node.as_str());
        let read_by_product = plan
            .products
            .iter()
            .find(|p| p.a == *name || p.b == *name)
            .map(|p| p.node.as_str());
        if let Some(reader) = read_by_kernel.or(read_by_product) {
            return Err(format!(
                "Direct DFlash2 drafter: {reader} reads {name}, which no Direct program writes"
            ));
        }
        if !plan.scratch.contains_key(name) {
            return Err(format!(
                "Direct DFlash2 drafter: {name} outlives the step, but no Direct program writes it"
            ));
        }
    }
    Ok(launches)
}

/// Check the pinned plain kernel and all views for a shared-weight single-lane or B=2 K=3 step.
// TODO(rusty-bends-overhaul): Batched B=2 plain kernels reuse only row/element-independent pinned objects with exact 24-TPC-bounded index spaces.
#[allow(dead_code)]
pub(in crate::engine::qwen4::direct) fn launch_batched(
    kernel: &Kernel,
    geometry: BatchGeometry,
) -> Result<Option<Launch>, String> {
    if kernel.guid.starts_with("gaudium_") {
        return Ok(None);
    }
    if geometry.lanes == 1 {
        return launch(
            kernel,
            Geometry {
                rows: geometry.rows_per_lane,
                lmax: geometry.lmax,
            },
        );
    }
    if geometry.lanes != BATCH_LANES || geometry.rows_per_lane != K3_ROWS_PER_LANE {
        return Err(refuse(
            kernel,
            &format!(
                "batched step ({} lanes x {} rows) is not covered",
                geometry.lanes, geometry.rows_per_lane
            ),
        ));
    }
    let total_rows = geometry.total_rows();
    let (program, views, dropped) = match kernel.guid.as_str() {
        FOLD_SUM => fold_sum(kernel, total_rows)?,
        "rms_norm_fwd_bf16" => norm_batched(kernel)?,
        "gather_fwd_bf16" => embed(kernel)?,
        "gather_fwd_i32" => draft_vocabulary_batched(kernel)?,
        "cast_bf16_to_f32" => cast_batched(kernel)?,
        "add_fwd_bf16" => {
            const B2_SUM: u64 = 2 * SUM;
            let elements = kernel
                .outputs
                .first()
                .map(|o| o.dims.iter().product::<u64>())
                .unwrap_or(0);
            match elements {
                SUM => {
                    elementwise(kernel, 2, SUM)?;
                    let p = program!(
                        "direct_df_add_gaudi2.o", ADD_PIN, grid([128, 1], 8), [],
                        Input(Bf16) => [16_384],
                        Input(Bf16) => [16_384],
                        Output(Bf16) => [16_384],
                    );
                    (p, flat(kernel, SUM), vec![])
                }
                B2_SUM => {
                    elementwise(kernel, 2, B2_SUM)?;
                    let p = program!(
                        "direct_df_add_gaudi2.o", ADD_PIN, grid([256, 1], 16), [],
                        Input(Bf16) => [32_768],
                        Input(Bf16) => [32_768],
                        Output(Bf16) => [32_768],
                    );
                    (p, flat(kernel, B2_SUM), vec![])
                }
                _ => {
                    return Err(refuse(
                        kernel,
                        "batched add expects 16384 (per-slot attention) or 32768 (B=2 residual) BF16 elements",
                    ));
                }
            }
        }
        "mult_fwd_bf16" => {
            elementwise(kernel, 2, 2 * GATED)?;
            let p = program!(
                "direct_df_mul_gaudi2.o", MUL_PIN, grid([768, 1], 32), [],
                Input(Bf16) => [98_304],
                Input(Bf16) => [98_304],
                Output(Bf16) => [98_304],
            );
            (p, flat(kernel, 2 * GATED), vec![])
        }
        "silu_fwd_bf16" => {
            elementwise(kernel, 1, 2 * GATED)?;
            let p = program!(
                "direct_silu_gaudi2.o", SILU_PIN, grid([768, 1], 32), [],
                Input(Bf16) => [98_304],
                Output(Bf16) => [98_304],
            );
            (p, flat(kernel, 2 * GATED), vec![])
        }
        _ => return Err(refuse(kernel, "the operation has no batched Direct program")),
    };
    Ok(Some(Launch {
        program,
        views,
        dropped,
    }))
}

/// Every kernel of a [`BatchedDraftPlan`] in order: its plain Direct launch, or `None`
/// for one of Gaudium's custom drafter kernels.
// TODO(rusty-bends-overhaul): No product or kernel in the batched plan reads an omitted output, and every omitted output is scratch.
#[allow(dead_code)]
pub(in crate::engine::qwen4::direct) fn section_batched(
    plan: &BatchedDraftPlan,
) -> Result<Vec<Option<Launch>>, String> {
    let launches = plan
        .kernels
        .iter()
        .map(|k| launch_batched(k, plan.geometry))
        .collect::<Result<Vec<_>, _>>()?;
    for name in launches.iter().flatten().flat_map(|l| &l.dropped) {
        let read_by_kernel = plan
            .kernels
            .iter()
            .find(|k| k.inputs.iter().any(|t| t.name == *name))
            .map(|k| k.node.as_str());
        let read_by_product = plan
            .products
            .iter()
            .find(|p| p.a == *name || p.b == *name)
            .map(|p| p.node.as_str());
        if let Some(reader) = read_by_kernel.or(read_by_product) {
            return Err(format!(
                "Direct batched DFlash2 drafter: {reader} reads {name}, which no Direct program writes"
            ));
        }
        if !plan.scratch.contains_key(name) {
            return Err(format!(
                "Direct batched DFlash2 drafter: {name} outlives the step, but no Direct program writes it"
            ));
        }
    }
    Ok(launches)
}

fn refuse(kernel: &Kernel, why: &str) -> String {
    let list = |ts: &[Operand]| {
        ts.iter()
            .map(|t| format!("{:?}{:?}", t.element, t.dims))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "Direct DFlash2 drafter: {} ({}) [{}] -> [{}] has no pinned Direct program: {why}",
        kernel.guid,
        kernel.node,
        list(&kernel.inputs),
        list(&kernel.outputs)
    )
}

fn is(t: &Operand, element: Element, dims: &[u64]) -> bool {
    t.element == element && t.dims == dims
}

fn view(t: &Operand, dims: &[u64]) -> View {
    View {
        name: t.name.clone(),
        // Every length here is one of this module's constants.
        dims: dims.iter().map(|&d| d as u32).collect(),
    }
}

fn flat(kernel: &Kernel, elements: u64) -> Vec<View> {
    kernel
        .inputs
        .iter()
        .chain(&kernel.outputs)
        .map(|t| view(t, &[elements]))
        .collect()
}

// TODO(rusty-bends-overhaul): A flat view is taken only when every operand has the graph's shape of the output, BF16 elements and the program's element count, so no operand is broadcast.
fn elementwise(kernel: &Kernel, inputs: usize, elements: u64) -> Result<(), String> {
    let [out] = kernel.outputs.as_slice() else {
        return Err(refuse(kernel, "one output is expected"));
    };
    let same = |t: &Operand| t.element == Element::Bf16 && t.dims == out.dims;
    if kernel.inputs.len() != inputs
        || !kernel.inputs.iter().all(same)
        || !same(out)
        || out.dims.iter().product::<u64>() != elements
        || !kernel.params.is_empty()
    {
        return Err(refuse(
            kernel,
            &format!(
                "{inputs} BF16 operands of {elements} elements and no parameters are expected"
            ),
        ));
    }
    Ok(())
}

type Lowered = (Program, Vec<View>, Vec<String>);

// TODO(rusty-bends-overhaul): The five parts and the sum have 2048 T elements, and 16 T points of 128 elements cover them once.
fn fold_sum(kernel: &Kernel, rows: u64) -> Result<Lowered, String> {
    let shape = [HIDDEN, rows];
    let [out] = kernel.outputs.as_slice() else {
        return Err(refuse(kernel, "one output is expected"));
    };
    if kernel.inputs.len() != 5
        || !kernel.inputs.iter().all(|t| is(t, Element::F32, &shape))
        || !is(out, Element::Bf16, &shape)
        || !kernel.params.is_empty()
    {
        return Err(refuse(
            kernel,
            &format!("five FP32 parts of {shape:?} and a BF16 sum are expected"),
        ));
    }
    macro_rules! at {
        ($rows:literal) => {
            program!(
                "direct_df_fold_sum_gaudi2.o", FOLD_SUM_PIN, grid([16 * $rows, 1], $rows), [],
                Input(F32) => [2048 * $rows],
                Input(F32) => [2048 * $rows],
                Input(F32) => [2048 * $rows],
                Input(F32) => [2048 * $rows],
                Input(F32) => [2048 * $rows],
                Output(Bf16) => [2048 * $rows],
            )
        };
    }
    let program = match rows {
        2 => at!(2),
        4 => at!(4),
        8 => at!(8),
        32 => at!(32),
        64 => at!(64),
        _ => return Err(refuse(kernel, "the step width has no pinned partition")),
    };
    Ok((program, flat(kernel, HIDDEN * rows), vec![]))
}

// Gaudium's row norm: FP32 sums, one reciprocal square root per row and one
// rounding. One point is one row, so a row has one result whatever the pass
// width. The graph's second output is not produced.
// TODO(rusty-bends-overhaul): R points read and write R whole rows of 2048 channels, and the scalar is the node's epsilon.
fn norm(kernel: &Kernel) -> Result<Lowered, String> {
    let ([x, w], [y, reciprocals]) = (kernel.inputs.as_slice(), kernel.outputs.as_slice()) else {
        return Err(refuse(
            kernel,
            "rows, a weight and two outputs are expected",
        ));
    };
    let rows = x.dims.get(1).copied().unwrap_or(0);
    let shape = [HIDDEN, rows];
    // RmsNormV3: one normalised axis, epsilon, the fast-math and padding fields clear.
    let mut params = [0u8; 36];
    params[0] = 1;
    params[4..8].copy_from_slice(&EPSILON.to_le_bytes());
    if !is(x, Element::Bf16, &shape)
        || !is(w, Element::Bf16, &[HIDDEN])
        || !is(y, Element::Bf16, &shape)
        || !is(reciprocals, Element::F32, &[1, rows])
        || kernel.params != params
    {
        return Err(refuse(
            kernel,
            "BF16 rows of 2048 channels, a 2048-channel weight and epsilon 1e-6 over the channel axis are expected",
        ));
    }
    macro_rules! at {
        ($rows:literal) => {
            program!(
                "ga_rmsnorm_gaudi2.o", NORM_PIN, grid([$rows, 1], ($rows as u32).div_ceil(16)), [EPSILON],
                Input(Bf16) => [2048, $rows],
                Input(Bf16) => [2048],
                Output(Bf16) => [2048, $rows],
            )
        };
    }
    let program = match rows {
        2 => at!(2),
        4 => at!(4),
        8 => at!(8),
        32 => at!(32),
        64 => at!(64),
        _ => return Err(refuse(kernel, "the row count has no pinned partition")),
    };
    let views = vec![view(x, &shape), view(w, &[HIDDEN]), view(y, &shape)];
    Ok((program, views, vec![reciprocals.name.clone()]))
}

// TODO(rusty-bends-overhaul): Eight points copy eight whole rows of the table, and a token outside the table reads nothing.
fn embed(kernel: &Kernel) -> Result<Lowered, String> {
    let ([table, ids], [rows]) = (kernel.inputs.as_slice(), kernel.outputs.as_slice()) else {
        return Err(refuse(kernel, "a table, tokens and rows are expected"));
    };
    if !is(table, Element::Bf16, &[HIDDEN, VOCAB])
        || !is(ids, Element::I32, &[BLOCK])
        || !is(rows, Element::Bf16, &[HIDDEN, BLOCK])
        || kernel.params != 1u32.to_le_bytes()
    {
        return Err(refuse(
            kernel,
            "eight rows of the target's 2048 x 248320 embedding are expected",
        ));
    }
    let program = program!(
        "direct_df_embed_gaudi2.o", EMBED_PIN, grid([8, 1], 1), [],
        Input(Bf16) => [2048, 248_320],
        Input(I32) => [8],
        Output(Bf16) => [2048, 8],
    );
    let views = vec![
        view(table, &[HIDDEN, VOCAB]),
        view(ids, &[BLOCK]),
        view(rows, &[HIDDEN, BLOCK]),
    ];
    Ok((program, views, vec![]))
}

// TODO(rusty-bends-overhaul): 128 points map 128 candidates, and a row outside the 98304-row table reads nothing.
fn draft_vocabulary(kernel: &Kernel) -> Result<Lowered, String> {
    let ([table, rows], [ids]) = (kernel.inputs.as_slice(), kernel.outputs.as_slice()) else {
        return Err(refuse(kernel, "a table, rows and tokens are expected"));
    };
    if !is(table, Element::I32, &[1, DRAFT_VOCAB])
        || !is(rows, Element::I32, &[CANDIDATES])
        || !is(ids, Element::I32, &[1, CANDIDATES])
        || kernel.params != 1u32.to_le_bytes()
    {
        return Err(refuse(
            kernel,
            "128 candidates of a 98304-row draft vocabulary are expected",
        ));
    }
    let program = program!(
        "direct_df_dvmap_gaudi2.o", DVMAP_PIN, grid([128, 1], 16), [],
        Input(I32) => [98_304],
        Input(I32) => [128],
        Output(I32) => [128],
    );
    let views = vec![
        view(table, &[DRAFT_VOCAB]),
        view(rows, &[CANDIDATES]),
        view(ids, &[CANDIDATES]),
    ];
    Ok((program, views, vec![]))
}

// TODO(rusty-bends-overhaul): 32 points read 4096 BF16 elements and write 4096 FP32 elements, each from its own position.
fn cast(kernel: &Kernel) -> Result<Lowered, String> {
    let ([x], [y]) = (kernel.inputs.as_slice(), kernel.outputs.as_slice()) else {
        return Err(refuse(kernel, "one input and one output are expected"));
    };
    if x.element != Element::Bf16
        || y.element != Element::F32
        || x.dims != y.dims
        || x.dims.iter().product::<u64>() != COEFFICIENTS
        || kernel.params != [0; 4]
    {
        return Err(refuse(
            kernel,
            "4096 BF16 elements to FP32 with the default rounding field are expected",
        ));
    }
    debug_assert_eq!(COEFFICIENTS % LANES, 0);
    let program = program!(
        "direct_df_cast_gaudi2.o", CAST_PIN, grid([32, 1], 2), [],
        Input(Bf16) => [4096],
        Output(F32) => [4096],
    );
    Ok((program, flat(kernel, COEFFICIENTS), vec![]))
}

// TODO(rusty-bends-overhaul): Each point normalizes one whole 2048-channel row independently (8 context rows or 16 stacked block rows).
fn norm_batched(kernel: &Kernel) -> Result<Lowered, String> {
    let ([x, w], [y, reciprocals]) = (kernel.inputs.as_slice(), kernel.outputs.as_slice()) else {
        return Err(refuse(
            kernel,
            "rows, a weight and two outputs are expected",
        ));
    };
    let rows = x.dims.get(1).copied().unwrap_or(0);
    let shape = [HIDDEN, rows];
    let mut params = [0u8; 36];
    params[0] = 1;
    params[4..8].copy_from_slice(&EPSILON.to_le_bytes());
    if !is(x, Element::Bf16, &shape)
        || !is(w, Element::Bf16, &[HIDDEN])
        || !is(y, Element::Bf16, &shape)
        || !is(reciprocals, Element::F32, &[1, rows])
        || kernel.params != params
    {
        return Err(refuse(
            kernel,
            "BF16 rows of 2048 channels, a 2048-channel weight and epsilon 1e-6 over the channel axis are expected",
        ));
    }
    macro_rules! at {
        ($rows:literal) => {
            program!(
                "ga_rmsnorm_gaudi2.o", NORM_PIN, grid([$rows, 1], 1), [EPSILON],
                Input(Bf16) => [2048, $rows],
                Input(Bf16) => [2048],
                Output(Bf16) => [2048, $rows],
            )
        };
    }
    let program = match rows {
        8 => at!(8),
        16 => at!(16),
        _ => return Err(refuse(kernel, "batched norm expects 8 or 16 rows")),
    };
    let views = vec![view(x, &shape), view(w, &[HIDDEN]), view(y, &shape)];
    Ok((program, views, vec![reciprocals.name.clone()]))
}

// TODO(rusty-bends-overhaul): 256 points map 256 candidates (two 8-row blocks x top-16), bounds-checked per element.
fn draft_vocabulary_batched(kernel: &Kernel) -> Result<Lowered, String> {
    const B2_CANDIDATES: u64 = 2 * CANDIDATES;
    let ([table, rows], [ids]) = (kernel.inputs.as_slice(), kernel.outputs.as_slice()) else {
        return Err(refuse(kernel, "a table, rows and tokens are expected"));
    };
    if !is(table, Element::I32, &[1, DRAFT_VOCAB])
        || !is(rows, Element::I32, &[B2_CANDIDATES])
        || !is(ids, Element::I32, &[1, B2_CANDIDATES])
        || kernel.params != 1u32.to_le_bytes()
    {
        return Err(refuse(
            kernel,
            "256 candidates of a 98304-row draft vocabulary are expected",
        ));
    }
    let program = program!(
        "direct_df_dvmap_gaudi2.o", DVMAP_PIN, grid([256, 1], 16), [],
        Input(I32) => [98_304],
        Input(I32) => [256],
        Output(I32) => [256],
    );
    let views = vec![
        view(table, &[DRAFT_VOCAB]),
        view(rows, &[B2_CANDIDATES]),
        view(ids, &[B2_CANDIDATES]),
    ];
    Ok((program, views, vec![]))
}

// TODO(rusty-bends-overhaul): 64 points convert 8192 BF16 convolution coefficients to FP32 independently.
fn cast_batched(kernel: &Kernel) -> Result<Lowered, String> {
    const B2_COEFFICIENTS: u64 = 2 * COEFFICIENTS;
    let ([x], [y]) = (kernel.inputs.as_slice(), kernel.outputs.as_slice()) else {
        return Err(refuse(kernel, "one input and one output are expected"));
    };
    if x.element != Element::Bf16
        || y.element != Element::F32
        || x.dims != y.dims
        || x.dims.iter().product::<u64>() != B2_COEFFICIENTS
        || kernel.params != [0; 4]
    {
        return Err(refuse(
            kernel,
            "8192 BF16 elements to FP32 with the default rounding field are expected",
        ));
    }
    debug_assert_eq!(B2_COEFFICIENTS % LANES, 0);
    let program = program!(
        "direct_df_cast_gaudi2.o", CAST_PIN, grid([64, 1], 4), [],
        Input(Bf16) => [8192],
        Output(F32) => [8192],
    );
    Ok((program, flat(kernel, B2_COEFFICIENTS), vec![]))
}
