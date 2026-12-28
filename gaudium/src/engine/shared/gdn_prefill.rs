//! The chunked Gated DeltaNet recurrence of a prefill tile, as a graph section.

use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, TensorId};
use crate::synapse::ops::{as_param_bytes, TransposeParams};

/// The chunked gated-delta recurrence of one layer from the matrix state `s0` over `nchk` chunks
/// of `c` rows: coefficients on the TPCs, inverse and products on the MME, then the serial state
/// chain. Returns `(X {128, 2c, hv, nchk}, state after the last chunk)`; rows `< c` of chunk `j`
/// of `X` are the outputs of rows `j*c ..`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_chunk_core(
    gb: &mut GraphBuilder,
    lpfx: &str,
    c: u64,
    nchk: u64,
    hv: u64,
    s0: TensorId,
    q: TensorId,
    k: TensorId,
    v: TensorId,
    gate: TensorId,
) -> (TensorId, TensorId) {
    const D: u64 = 128;
    let f32t = SynDataType::Float;
    let tp = c * nchk;
    let a = |gb: &mut GraphBuilder, n: &str, dims: &[u64]| {
        gb.add_intermediate(format!("{lpfx}{n}"), f32t, dims)
    };
    let cc = [c, c, hv, nchk];

    let gbt = a(gb, "gbT", &[tp, 128]);
    let tpar = TransposeParams {
        permutation: [1, 0, 0, 0, 0],
        tensor_dim: 2,
    };
    gb.add_node(
        "transpose",
        format!("{lpfx}gbT"),
        &[gate],
        &[gbt],
        as_param_bytes(&tpar),
    );
    let kk = a(gb, "KK", &cc);
    let qk = a(gb, "QK", &cc);
    gb.op_batch_gemm(format!("{lpfx}KK"), k, k, kk, false, true);
    gb.op_batch_gemm(format!("{lpfx}QK"), q, k, qk, false, true);

    let m3 = a(gb, "M3", &[c, 2 * c, hv, nchk]);
    let an = a(gb, "An", &cc);
    let gb2 = a(gb, "gb2", &[c, 2, hv, nchk]);
    let gq0 = a(gb, "GQ0", &[D, 2 * c, hv, nchk]);
    let ak = a(gb, "AK", &[D, 2 * c, hv, nchk]);
    let gl = a(gb, "gL", &[1, 1, hv, nchk]);
    gb.add_node(
        "gaudium_gdn_chunk",
        format!("{lpfx}chunk"),
        &[gbt, kk, qk, q, k],
        &[m3, an, gb2, gq0, ak, gl],
        &[],
    );

    // (I + A)^-1 diag(beta): 16x16 diagonal blocks on the TPC, the rest by the exact Neumann
    // series of the block-strictly-lower remainder on the MME
    let d0n = a(gb, "D0n", &cc);
    let dn = a(gb, "Dn", &cc);
    let dg = a(gb, "Dg", &cc);
    let lp = a(gb, "Lp", &cc);
    let id = a(gb, "Id", &cc);
    gb.add_node(
        "gaudium_gdn_solve",
        format!("{lpfx}solve"),
        &[an, gb2],
        &[d0n, dn, dg, lp, id],
        &[],
    );
    let gemm3 = |gb: &mut GraphBuilder,
                 n: String,
                 x: TensorId,
                 y: TensorId,
                 z: TensorId,
                 out: TensorId,
                 ta: bool| {
        let p = crate::synapse::ops::GemmParams::new(ta, false);
        gb.add_node("batch_gemm", n, &[x, y, z], &[out], as_param_bytes(&p));
    };
    let y = a(gb, "Y", &cc);
    gb.op_batch_gemm(format!("{lpfx}Y"), d0n, lp, y, false, false);
    let mut n = a(gb, "N1", &cc);
    gemm3(gb, format!("{lpfx}N1"), d0n, lp, id, n, false);
    for it in 2..(c / 16) {
        let n2 = a(gb, &format!("N{it}"), &cc);
        gemm3(gb, format!("{lpfx}N{it}"), y, n, id, n2, false);
        n = n2;
    }
    let mw = a(gb, "Mw", &cc);
    let mun = a(gb, "Mun", &cc);
    gb.op_batch_gemm(format!("{lpfx}Mun"), n, dn, mun, false, false);
    gb.op_batch_gemm(format!("{lpfx}Mw"), n, dg, mw, false, false);

    // chunk-batched products
    let m2 = a(gb, "M2", &[c, 2 * c, hv, nchk]);
    let un = a(gb, "Un", &[D, c, hv, nchk]);
    let cx = a(gb, "CX", &[D, 2 * c, hv, nchk]);
    let ax = a(gb, "AX", &[D, 2 * c, hv, nchk]);
    gb.op_batch_gemm(format!("{lpfx}M2"), m3, mw, m2, false, false);
    gb.op_batch_gemm(format!("{lpfx}Un"), mun, v, un, false, false);
    gb.op_batch_gemm(format!("{lpfx}CX"), m3, un, cx, false, false);
    gemm3(gb, format!("{lpfx}AX"), m2, k, gq0, ax, false);

    // per-chunk operands: views along the outermost axis (for a single chunk, use the tensor
    // directly without a degenerate 1-way split/concat)
    let split = |gb: &mut GraphBuilder, src: TensorId, n: &str, dims: &[u64]| -> Vec<TensorId> {
        if nchk == 1 {
            return vec![src];
        }
        let parts: Vec<TensorId> = (0..nchk)
            .map(|j| gb.add_intermediate(format!("{lpfx}{n}_{j}"), f32t, dims))
            .collect();
        gb.op_split(format!("{lpfx}{n}_split"), src, &parts, 3);
        parts
    };
    let axj = split(gb, ax, "AXj", &[D, 2 * c, hv, 1]);
    let cxj = split(gb, cx, "CXj", &[D, 2 * c, hv, 1]);
    let akj = split(gb, ak, "AKj", &[D, 2 * c, hv, 1]);
    let glj = split(gb, gl, "gLj", &[1, 1, hv, 1]);

    // the serial chain over chunks: three nodes per chunk
    let mut xs = Vec::with_capacity(nchk as usize);
    let mut s = s0;
    for j in 0..nchk as usize {
        let xj = gb.add_intermediate(format!("{lpfx}X_{j}"), f32t, &[D, 2 * c, hv, 1]);
        gemm3(gb, format!("{lpfx}X_{j}"), axj[j], s, cxj[j], xj, false);
        let sd = a(gb, &format!("mSd_{j}"), &[D, D, hv, 1]);
        gb.add_node(
            "mult_fwd_f32",
            format!("{lpfx}Sd_{j}"),
            &[s, glj[j]],
            &[sd],
            &[],
        );
        let sn = a(gb, &format!("mS{}", j + 1), &[D, D, hv, 1]);
        gemm3(gb, format!("{lpfx}Supd_{j}"), akj[j], xj, sd, sn, true);
        xs.push(xj);
        s = sn;
    }
    if nchk == 1 {
        return (xs[0], s);
    }
    let x_all = a(gb, "X", &[D, 2 * c, hv, nchk]);
    gb.op_concat(format!("{lpfx}Xcat"), &xs, x_all, 3);
    (x_all, s)
}
