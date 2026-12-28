//! Graph sections of the Synapse (Wave) recipes that more than one family appends.

use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, TensorId};

/// Helper: BF16 linear projection `y {N, T} = W {K, N}^T . x {K, T}`.
pub(crate) fn add_linear_bf16(
    gb: &mut GraphBuilder,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
) -> TensorId {
    add_linear_bf16_as(gb, x, w_name, k, n, t, y_name, true)
}

/// Helper: BF16/FP8 linear projection whose output is a compiler-placed intermediate tensor.
pub(crate) fn add_linear_bf16_interm(
    gb: &mut GraphBuilder,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
) -> TensorId {
    add_linear_bf16_as(gb, x, w_name, k, n, t, y_name, false)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn add_linear_bf16_as(
    gb: &mut GraphBuilder,
    x: TensorId,
    w_name: &str,
    k: u64,
    n: u64,
    t: u64,
    y_name: &str,
    y_persistent: bool,
) -> TensorId {
    // [fp8 hook] the quantisable matrices of an FP8 graph: site cast + fp8_gemm (same names)
    if gb.fp8_matrix(w_name) {
        return if y_persistent {
            crate::engine::fp8_graph::add_linear_fp8(gb, x, w_name, k, n, t, y_name)
        } else {
            crate::engine::fp8_graph::add_linear_fp8_interm(gb, x, w_name, k, n, t, y_name)
        };
    }
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[k, n]);
    let y = if y_persistent {
        gb.add_persistent_tensor(y_name, SynDataType::Bf16, &[n, t])
    } else {
        gb.add_intermediate(y_name, SynDataType::Bf16, &[n, t])
    };
    gb.op_gemm(format!("{y_name}_gemm"), x, w, y, false, true);
    y
}
