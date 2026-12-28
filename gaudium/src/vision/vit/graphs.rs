use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, TensorId};
use crate::synapse::ops::{as_param_bytes, TransposeParams};
use crate::vision::VisionSpec;

use super::BLOCK_WEIGHTS;

/// `ns_LayerNormKernel::Params` (`layer_norm_fwd_bf16`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct LayerNormParams {
    eps_valid: u8,
    _pad: [u8; 3],
    eps: f32,
}

/// `ns_GeluKernel::Params` (`gelu_fwd_f32`): `approximation` selects the tanh form.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GeluParams {
    approximation: u8,
}

/// `ns_Softmax::Params` (`softmax_fwd_f32`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct SoftmaxParams {
    dim: i32,
}

/// `ns_CastKernel::Params` (`cast_bf16_to_f32`, `cast_f32_to_bf16`); 0 = round half to even.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CastParams {
    round_mode: u32,
}

const _: () = {
    assert!(std::mem::size_of::<LayerNormParams>() == 8);
    assert!(std::mem::offset_of!(LayerNormParams, eps) == 4);
    assert!(std::mem::size_of::<GeluParams>() == 1);
    assert!(std::mem::size_of::<SoftmaxParams>() == 4);
    assert!(std::mem::size_of::<CastParams>() == 4);
    assert!(cfg!(target_endian = "little"));
};

const LAYER_NORM_EPS: f32 = 1e-6;

pub(super) fn generic_block_weight(name: &str) -> Option<&str> {
    let kind = name.strip_prefix("vb_")?;
    BLOCK_WEIGHTS.contains(&kind).then_some(kind)
}

/// Graph construction helper for the tower's recipes.
struct Vb<'a> {
    gb: &'a mut GraphBuilder,
    vs: &'a VisionSpec,
    n: u64,
}

impl Vb<'_> {
    fn act(&mut self, name: impl Into<String>, dt: SynDataType, dims: &[u64]) -> TensorId {
        self.gb.add_persistent_tensor(name, dt, dims)
    }

    /// `y {nout, cols} = W {k, nout}^T . x {k, cols} + b {nout, 1}`.
    fn lin(&mut self, x: TensorId, w: &str, k: u64, nout: u64, cols: u64, y: &str) -> TensorId {
        let wt =
            self.gb
                .get_or_add_persistent_tensor(format!("{w}_W"), SynDataType::Bf16, &[k, nout]);
        let b =
            self.gb
                .get_or_add_persistent_tensor(format!("{w}_b"), SynDataType::Bf16, &[nout, 1]);
        let g = self.act(format!("{y}_mm"), SynDataType::Bf16, &[nout, cols]);
        let o = self.act(y, SynDataType::Bf16, &[nout, cols]);
        self.gb.op_gemm(format!("{y}_gemm"), x, wt, g, false, true);
        self.gb.op_add_bf16(format!("{y}_bias"), g, b, o);
        o
    }

    /// LayerNorm over the feature dimension (bias and weight in F32). The kernel takes 4-D
    /// `{C, cols, 1, 1}`, hence the reshape views around it.
    fn ln(&mut self, x: TensorId, w: &str, c: u64, cols: u64, y: &str) -> TensorId {
        let b = self
            .gb
            .get_or_add_persistent_tensor(format!("{w}_b"), SynDataType::Float, &[c]);
        let g = self
            .gb
            .get_or_add_persistent_tensor(format!("{w}_w"), SynDataType::Float, &[c]);
        let x4 = self
            .gb
            .add_intermediate(format!("{y}_x4"), SynDataType::Bf16, &[c, cols, 1, 1]);
        let y4 = self
            .gb
            .add_intermediate(format!("{y}_y4"), SynDataType::Bf16, &[c, cols, 1, 1]);
        let mean =
            self.gb
                .add_intermediate(format!("{y}_mean"), SynDataType::Float, &[1, cols, 1, 1]);
        let rstd =
            self.gb
                .add_intermediate(format!("{y}_rstd"), SynDataType::Float, &[1, cols, 1, 1]);
        let o = self.act(y, SynDataType::Bf16, &[c, cols]);
        self.gb.op_reshape(format!("{y}_r4"), x, x4);
        let p = LayerNormParams {
            eps_valid: 1,
            _pad: [0; 3],
            eps: LAYER_NORM_EPS,
        };
        self.gb.add_node(
            "layer_norm_fwd_bf16",
            format!("{y}_ln"),
            &[x4, b, g],
            &[y4, mean, rstd],
            as_param_bytes(&p),
        );
        self.gb.op_reshape(format!("{y}_r2"), y4, o);
        o
    }

    fn cast(&mut self, x: TensorId, to: SynDataType, dims: &[u64], y: &str) -> TensorId {
        let o = self.act(y, to, dims);
        let guid = if to == SynDataType::Float {
            "cast_bf16_to_f32"
        } else {
            "cast_f32_to_bf16"
        };
        let p = CastParams { round_mode: 0 };
        self.gb
            .add_node(guid, format!("{y}_cast"), &[x], &[o], as_param_bytes(&p));
        o
    }

    /// GELU evaluated in F32 (cast, `gelu_fwd_f32`, cast back): the BF16 kernel's tanh form
    /// costs about a percent of accuracy per block, the F32 one a few percent of tower time.
    /// `VisionSpec::gelu_bf16` selects the BF16 kernel instead.
    fn gelu(&mut self, x: TensorId, tanh_approx: bool, c: u64, cols: u64, y: &str) -> TensorId {
        if self.vs.gelu_bf16 {
            let o = self.act(y, SynDataType::Bf16, &[c, cols]);
            let aux = self.act(format!("{y}_aux"), SynDataType::Bf16, &[c, cols]);
            let p = GeluParams {
                approximation: u8::from(tanh_approx),
            };
            self.gb.add_node(
                "gelu_fwd_bf16",
                format!("{y}_gelu"),
                &[x],
                &[o, aux],
                as_param_bytes(&p),
            );
            return o;
        }
        let xf = self.cast(x, SynDataType::Float, &[c, cols], &format!("{y}_xf"));
        let of = self.act(format!("{y}_of"), SynDataType::Float, &[c, cols]);
        let aux = self.act(format!("{y}_aux"), SynDataType::Float, &[c, cols]);
        let p = GeluParams {
            approximation: u8::from(tanh_approx),
        };
        self.gb.add_node(
            "gelu_fwd_f32",
            format!("{y}_gelu"),
            &[xf],
            &[of, aux],
            as_param_bytes(&p),
        );
        self.cast(of, SynDataType::Bf16, &[c, cols], y)
    }

    fn add(
        &mut self,
        a: TensorId,
        b: TensorId,
        dt: SynDataType,
        dims: &[u64],
        y: &str,
    ) -> TensorId {
        let o = self.act(y, dt, dims);
        let guid = if dt == SynDataType::Bf16 {
            "add_fwd_bf16"
        } else {
            "add_fwd_f32"
        };
        self.gb
            .add_node(guid, format!("{y}_add"), &[a, b], &[o], &[]);
        o
    }

    fn swap_heads_params() -> TransposeParams {
        TransposeParams {
            permutation: [0, 2, 1, 0, 0],
            tensor_dim: 3,
        }
    }

    /// `{H, N}` -> `{dh, nh, N}` -> `{dh, N, nh}`: heads become the batch dimension.
    fn heads(&mut self, x: TensorId, y: &str) -> TensorId {
        let (dh, nh, n) = (self.vs.head_dim(), self.vs.n_heads, self.n);
        let r = self.act(format!("{y}_r3"), SynDataType::Bf16, &[dh, nh, n]);
        self.gb.op_reshape(format!("{y}_reshape"), x, r);
        let t = self.act(format!("{y}_h"), SynDataType::Bf16, &[dh, n, nh]);
        let p = Self::swap_heads_params();
        self.gb.add_node(
            "transpose",
            format!("{y}_transpose"),
            &[r],
            &[t],
            as_param_bytes(&p),
        );
        t
    }

    /// `{dh, N, nh}` -> `{dh, nh, N}` -> `{H, N}`.
    fn unheads(&mut self, t: TensorId, y: &str) -> TensorId {
        let (dh, nh, n, h) = (self.vs.head_dim(), self.vs.n_heads, self.n, self.vs.hidden);
        let r = self.act(format!("{y}_t3"), SynDataType::Bf16, &[dh, nh, n]);
        let p = Self::swap_heads_params();
        self.gb.add_node(
            "transpose",
            format!("{y}_transpose"),
            &[t],
            &[r],
            as_param_bytes(&p),
        );
        let o = self.act(y, SynDataType::Bf16, &[h, n]);
        self.gb.op_reshape(format!("{y}_reshape"), r, o);
        o
    }

    /// Rotary product in F32 on `{H, N}`: `e = x * cos + rotate_half(x) * sin`, where
    /// `rotate_half(x)` comes from the folded weight rows; then BF16 and heads to the batch dim.
    fn rope_heads(
        &mut self,
        x: TensorId,
        xr: TensorId,
        cs: TensorId,
        sn: TensorId,
        y: &str,
    ) -> TensorId {
        let dims = [self.vs.hidden, self.n];
        let xf = self.cast(x, SynDataType::Float, &dims, &format!("{y}_f"));
        let xrf = self.cast(xr, SynDataType::Float, &dims, &format!("{y}_rf"));
        let a = self.act(format!("{y}_xc"), SynDataType::Float, &dims);
        let b = self.act(format!("{y}_xs"), SynDataType::Float, &dims);
        self.gb
            .add_node("mult_fwd_f32", format!("{y}_mc"), &[xf, cs], &[a], &[]);
        self.gb
            .add_node("mult_fwd_f32", format!("{y}_ms"), &[xrf, sn], &[b], &[]);
        let e = self.add(a, b, SynDataType::Float, &dims, &format!("{y}_e"));
        let eb = self.cast(e, SynDataType::Bf16, &dims, &format!("{y}_eb"));
        self.heads(eb, y)
    }
}

/// `g_vit_patch_N{n}`: patch rows -> patch embeddings + position rows.
pub fn build_vit_patch_graph(vs: &VisionSpec, n: u64) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_vit_patch_N{n}"));
    let (h, row) = (vs.hidden, vs.patch_row());
    let mut b = Vb { gb: &mut gb, vs, n };
    let pix = b.act("v_pix", SynDataType::Bf16, &[row, n]);
    let pos = b.act("v_pos", SynDataType::Bf16, &[h, n]);
    let x = b.lin(pix, "V_patch", row, h, n, "v_pe");
    b.add(x, pos, SynDataType::Bf16, &[h, n], "v_x0");
    gb
}

/// `g_vit_block_N{n}`: one generic pre-norm transformer block with 2-D rotary attention.
pub fn build_vit_block_graph(vs: &VisionSpec, n: u64) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_vit_block_N{n}"));
    let (h, inter, nh, dh) = (vs.hidden, vs.intermediate, vs.n_heads, vs.head_dim());
    let mut b = Vb { gb: &mut gb, vs, n };
    let x = b.act("vb_x_in", SynDataType::Bf16, &[h, n]);
    let cq = b.act("v_cq", SynDataType::Float, &[h, n]);
    let sq = b.act("v_sq", SynDataType::Float, &[h, n]);
    let ck = b.act("v_ck", SynDataType::Float, &[h, n]);
    let sk = b.act("v_sk", SynDataType::Float, &[h, n]);

    let h1 = b.ln(x, "vb_n1", h, n, "vb_h1");
    let q = b.lin(h1, "vb_q", h, h, n, "vb_q");
    let k = b.lin(h1, "vb_k", h, h, n, "vb_k");
    let v = b.lin(h1, "vb_v", h, h, n, "vb_v");
    let qr = b.lin(h1, "vb_qr", h, h, n, "vb_qr");
    let kr = b.lin(h1, "vb_kr", h, h, n, "vb_kr");
    let qh = b.rope_heads(q, qr, cq, sq, "vb_qe");
    let kh = b.rope_heads(k, kr, ck, sk, "vb_ke");
    let vh = b.heads(v, "vb_vh");

    let scores = b.act("vb_scores", SynDataType::Float, &[n, n, nh]);
    b.gb.op_batch_gemm("vb_qk", qh, kh, scores, false, true);
    let pf = b.act("vb_pf", SynDataType::Float, &[n, n, nh]);
    let sp = SoftmaxParams { dim: 0 };
    b.gb.add_node(
        "softmax_fwd_f32",
        "vb_softmax",
        &[scores],
        &[pf],
        as_param_bytes(&sp),
    );
    let pb = b.cast(pf, SynDataType::Bf16, &[n, n, nh], "vb_pb");
    let ao = b.act("vb_ao", SynDataType::Bf16, &[dh, n, nh]);
    b.gb.op_batch_gemm("vb_pv", pb, vh, ao, false, false);
    let a = b.unheads(ao, "vb_attn");
    let o = b.lin(a, "vb_o", h, h, n, "vb_o");
    let x2 = b.add(x, o, SynDataType::Bf16, &[h, n], "vb_x2");

    let h2 = b.ln(x2, "vb_n2", h, n, "vb_h2");
    let f1 = b.lin(h2, "vb_fc1", h, inter, n, "vb_f1");
    let g = b.gelu(f1, vs.gelu_tanh, inter, n, "vb_g");
    let f2 = b.lin(g, "vb_fc2", inter, h, n, "vb_f2");
    b.add(x2, f2, SynDataType::Bf16, &[h, n], "vb_x_out");
    gb
}

/// `g_vit_merge_N{n}`: LayerNorm, 2x2 merge view, MLP to the decoder width.
pub fn build_vit_merge_graph(vs: &VisionSpec, n: u64) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_vit_merge_N{n}"));
    let (h, mw, cols) = (vs.hidden, vs.merged_width(), n / vs.patches_per_token());
    let mut b = Vb { gb: &mut gb, vs, n };
    let x = b.act("vm_x_in", SynDataType::Bf16, &[h, n]);
    let hn = b.ln(x, "V_m_n", h, n, "vm_h");
    let r = b.act("vm_r", SynDataType::Bf16, &[mw, cols]);
    b.gb.op_reshape("vm_reshape", hn, r);
    let f1 = b.lin(r, "V_m_fc1", mw, mw, cols, "vm_f1");
    let g = b.gelu(f1, false, mw, cols, "vm_g");
    b.lin(g, "V_m_fc2", mw, vs.out_hidden, cols, "v_merged");
    gb
}
