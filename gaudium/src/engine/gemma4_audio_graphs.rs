//! Graphs of the Gemma 4 audio encoder: three recipes per clip size (`rows` soft tokens).
//!
//! - `g_g4a_sub_R<rows>`: both subsampling stages and the first linear layer. Stage 1 is one GEMM
//!   over the host's tap rows `a_im {9, P0 + 1}`; stage 2 gathers its neighbours' rows of stage 1
//!   by the host's table `a_idx {9 P1}` and is one GEMM of `{9 C0, P1}`. A LayerNorm over the
//!   channels and a ReLU follow each (`gaudium_ga_lnrelu`). Output `a_x0 {H, rows}`.
//! - `g_g4a_blk_R<rows>`: one generic encoder layer `ab_x_in -> ab_x_out`, bound at launch to
//!   layer `l`'s weights (`ab_*` -> `A<l>_*`):
//!
//!   ```text
//!   x1 = x + 0.5 norm(W2 silu(W1 norm(x)))                feed-forward 1
//!   x2 = x1 + norm(W_post attn(norm(x1)))                 gaudium_ga_relattn: a frame and the band before it
//!   x3 = x2 + W_e silu(norm(dwconv(glu(W_s norm(x2)))))   causal depthwise convolution over time
//!   out = norm(x3 + 0.5 norm(W2' silu(W1' norm(x3))))     feed-forward 2, the layer's last norm
//!   ```
//!
//!   Every projection clamps its input and output by four stored scalars when the encoder has
//!   clamped linears. The residual weight 0.5 is folded into the feed-forward blocks' last norm
//!   weights (a power of two: exact).
//! - `g_g4a_out_R<rows>`: the output projection with its bias (f32 sum, one rounding), the
//!   embedder's weightless norm and its projection to the decoder's width, written straight into
//!   the feature buffer at the clip's column (`a_feat`).
//!
//! The numbers are rounded where the reference rounds them: the norms in f32 with one rounding
//! (`gaudium_ga_rmsnorm`), the attention in f32 with one rounding of its output, the activations as
//! their formula in f32. Not applied: the reference's clamps to +-`gradient_clipping` (1e10), which
//! no finite activation reaches.

use super::{G4aDims, G4aKind, RAW_ROWS, TAPS};
use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, TensorId};
use crate::synapse::ops::as_param_bytes;
use crate::verified::{g4a_s2_positions, g4a_tap_vals};

/// Kernel ELFs the encoder's recipes may be handed (kept apart from the text recipes'
/// fingerprints, so a load without audio keys its recipes exactly as before).
pub const G4A_ELFS: &[&str] = &[
    "GAUDIUM_GARMSNORM_ELF",
    "GAUDIUM_GACLAMP_ELF",
    "GAUDIUM_GACOPY_ELF",
    "GAUDIUM_GARELATTN_ELF",
    "GAUDIUM_GAACT_ELF",
    "GAUDIUM_GADWCONV_ELF",
    "GAUDIUM_GALNRELU_ELF",
];

/// The key scale of the attention: ln(1 + e) / ln 2 (the reference's `k_scale`).
pub fn key_scale() -> f32 {
    ((1.0f64 + std::f64::consts::E).ln() / std::f64::consts::LN_2) as f32
}

/// Weight kinds of one encoder layer: `ab_<kind>` in the generic recipe, `A<l>_<kind>` on the
/// card. Norm weights are BF16 (`f1_post_w` / `f2_post_w` carry the residual weight), the
/// distance table `rel` and the query scale `qs` f32 in the kernel's lane order.
pub const LAYER_WEIGHTS: &[&str] = &[
    "f1_pre_w", "f1a_W", "f1b_W", "f1_post_w", "npre_w", "q_W", "k_W", "v_W", "rel", "qs", "post_W", "npost_w",
    "lpre_w", "ls_W", "dw_W", "cn_w", "le_W", "f2_pre_w", "f2a_W", "f2b_W", "f2_post_w", "nout_w",
];
/// The clamped projections of a layer, and the four bounds of each.
pub const CLAMPED: &[&str] = &["f1a", "f1b", "q", "k", "v", "post", "ls", "le", "f2a", "f2b"];
pub const BOUNDS: &[&str] = &["imin", "imax", "omin", "omax"];

/// Tensors bound per launch to the chain's buffers or the feature buffer (never planned by name).
pub const CHAIN_TENSORS: &[&str] = &["a_x0", "ab_x_in", "ab_x_out", "ao_x_in", "a_feat"];

/// Whether a tensor of the encoder's recipes is a weight (uploaded once at load).
pub fn is_weight(name: &str) -> bool {
    if name.starts_with("A_") {
        return true;
    }
    match name.strip_prefix("ab_") {
        Some(k) => LAYER_WEIGHTS.contains(&k) || (BOUNDS.iter().any(|b| k.ends_with(b)) && k.contains('_')),
        None => false,
    }
}

/// Whether a device tensor of the engine's plan is an audio-encoder weight (`A_*`, `A<l>_*`).
pub fn is_audio_weight_name(name: &str) -> bool {
    name.starts_with("A_") || (name.starts_with('A') && name[1..].starts_with(|c: char| c.is_ascii_digit()))
}

/// `ns_CastKernel::Params`; 0 = round half to even.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CastParams {
    round_mode: u32,
}

const _: () = assert!(std::mem::size_of::<CastParams>() == 4);

struct Ab<'a> {
    gb: &'a mut GraphBuilder,
    d: &'a G4aDims,
    n: u64,
}

impl Ab<'_> {
    fn act(&mut self, name: impl Into<String>, dt: SynDataType, dims: &[u64]) -> TensorId {
        self.gb.add_persistent_tensor(name, dt, dims)
    }

    fn w(&mut self, name: impl Into<String>, dt: SynDataType, dims: &[u64]) -> TensorId {
        self.gb.get_or_add_persistent_tensor(name, dt, dims)
    }

    fn view(&mut self, x: TensorId, dims: &[u64], dt: SynDataType, y: &str) -> TensorId {
        let v = self.gb.add_intermediate(y, dt, dims);
        self.gb.op_reshape(format!("{y}_rs"), x, v);
        v
    }

    fn bin(&mut self, guid: &str, a: TensorId, b: TensorId, dt: SynDataType, dims: &[u64], y: &str) -> TensorId {
        let o = self.act(y, dt, dims);
        self.gb
            .add_node(guid, format!("{y}_{guid}"), &[a, b], &[o], &[]);
        o
    }

    /// f32 -> BF16 where the model rounds: the cast, then a copy the compiler cannot see through.
    fn round(&mut self, x: TensorId, dims: &[u64], y: &str) -> TensorId {
        let r = self.act(format!("{y}_r"), SynDataType::Bf16, dims);
        let p = CastParams { round_mode: 0 };
        self.gb
            .add_node("cast_f32_to_bf16", format!("{y}_cast"), &[x], &[r], as_param_bytes(&p));
        let o = self.act(y, SynDataType::Bf16, dims);
        self.gb
            .add_node("gaudium_ga_copy", format!("{y}_fix"), &[r], &[o], &[]);
        o
    }

    /// `bf16(x rsqrt(mean(x^2) + eps) w)` over the `c` channels of each column, one rounding.
    fn norm(&mut self, x: TensorId, w: &str, c: u64, cols: u64, y: &str) -> TensorId {
        let wt = self.w(w, SynDataType::Bf16, &[c]);
        let o = self.act(y, SynDataType::Bf16, &[c, cols]);
        self.gb.add_node(
            "gaudium_ga_rmsnorm",
            format!("{y}_norm"),
            &[x, wt],
            &[o],
            &self.d.eps.to_le_bytes(),
        );
        o
    }

    fn clamp(&mut self, x: TensorId, w: &str, io: &str, dims: &[u64], y: &str) -> TensorId {
        let l = self.w(format!("{w}_{io}min"), SynDataType::Bf16, &[128]);
        let h = self.w(format!("{w}_{io}max"), SynDataType::Bf16, &[128]);
        let o = self.act(y, SynDataType::Bf16, dims);
        self.gb
            .add_node("gaudium_ga_clamp", format!("{y}_clamp"), &[x, l, h], &[o], &[]);
        o
    }

    /// `y {nout, cols} = W {k, nout}^T . x {k, cols}`, no bias; a layer's projections (`ab_*`)
    /// clamp their input and output when the encoder has clamped linears.
    fn lin(&mut self, x: TensorId, w: &str, k: u64, nout: u64, cols: u64, y: &str) -> TensorId {
        let clamped = self.d.clipped && w.starts_with("ab_");
        let xin = if clamped {
            self.clamp(x, w, "i", &[k, cols], &format!("{y}_ci"))
        } else {
            x
        };
        let wt = self.w(format!("{w}_W"), SynDataType::Bf16, &[k, nout]);
        let raw = if clamped { format!("{y}_raw") } else { y.to_string() };
        let o = self.act(raw, SynDataType::Bf16, &[nout, cols]);
        self.gb.op_gemm(format!("{y}_gemm"), xin, wt, o, false, true);
        if clamped {
            self.clamp(o, w, "o", &[nout, cols], y)
        } else {
            o
        }
    }

    /// SiLU of `{c, n}` (mode 0) or GLU of `{2 c, n}` (mode 1), the formula in f32.
    fn activ(&mut self, x: TensorId, c: u64, mode: u32, y: &str) -> TensorId {
        let o = self.act(y, SynDataType::Bf16, &[c, self.n]);
        self.gb
            .add_node("gaudium_ga_act", format!("{y}_act"), &[x], &[o], &mode.to_le_bytes());
        o
    }

    /// LayerNorm over the `c` channels of each position (weight `g` f32 in lane order, no bias),
    /// then ReLU.
    fn lnrelu(&mut self, x: TensorId, g: &str, c: u64, cols: u64, y: &str) -> TensorId {
        let gw = self.w(g, SynDataType::Float, &[128]);
        let o = self.act(y, SynDataType::Bf16, &[c, cols]);
        self.gb.add_node(
            "gaudium_ga_lnrelu",
            format!("{y}_ln"),
            &[x, gw],
            &[o],
            &self.d.eps.to_le_bytes(),
        );
        o
    }

    /// `x + norm_post(W2 silu(W1 norm_pre(x)))` (the residual weight inside `<p>_post_w`).
    fn ffn(&mut self, x: TensorId, p: &str, y: &str) -> TensorId {
        let (h, n) = (self.d.hid, self.n);
        let ff = 4 * h;
        let pre = self.norm(x, &format!("{p}_pre_w"), h, n, &format!("{y}_h"));
        let a = self.lin(pre, &format!("{p}a"), h, ff, n, &format!("{y}_a"));
        let s = self.activ(a, ff, 0, &format!("{y}_s"));
        let b = self.lin(s, &format!("{p}b"), ff, h, n, &format!("{y}_b"));
        let post = self.norm(b, &format!("{p}_post_w"), h, n, &format!("{y}_n"));
        self.bin("add_fwd_bf16", x, post, SynDataType::Bf16, &[h, n], y)
    }
}

fn new_graph(name: String, elf_hashes: &[(String, String)]) -> GraphBuilder {
    let mut gb = GraphBuilder::new(name);
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    gb
}

/// `g_g4a_sub_R<rows>`: the tap rows `a_im {9, P0 + 1}` and the gather table `a_idx {9 P1}` ->
/// `a_x0 {H, rows}`.
pub fn build_sub_graph(d: &G4aDims, rows: u64, elf: &[(String, String)]) -> GraphBuilder {
    let mut gb = new_graph(format!("g_g4a_sub_R{rows}"), elf);
    let (bf, i32t) = (SynDataType::Bf16, SynDataType::Int32);
    // the host's tables have the same lengths (`encoder_inputs`)
    let p0 = g4a_tap_vals(d.stage1_positions(rows), TAPS) / TAPS;
    let p1 = d.stage2_positions(rows);
    let nbs = g4a_s2_positions(p1, TAPS);
    let mut b = Ab { gb: &mut gb, d, n: rows };
    let im = b.act("a_im", bf, &[TAPS, p0]);
    let idx = b.act("a_idx", i32t, &[nbs]);
    let c0 = b.lin(im, "A_c0", TAPS, d.c0, p0, "as_c0");
    let s0 = b.lnrelu(c0, "A_c0_g", d.c0, p0, "as_s0");
    let nb = b.act("as_nb", bf, &[d.c0, nbs]);
    b.gb.op_gather_bf16("as_gather", s0, idx, nb, 1);
    let nbv = b.view(nb, &[TAPS * d.c0, p1], bf, "as_nbv");
    let c1 = b.lin(nbv, "A_c1", TAPS * d.c0, d.c1, p1, "as_c1");
    let s1 = b.lnrelu(c1, "A_c1_g", d.c1, p1, "as_s1");
    let s1v = b.view(s1, &[d.in_width(), rows], bf, "as_s1v");
    b.lin(s1v, "A_inproj", d.in_width(), d.hid, rows, "a_x0");
    gb
}

/// `g_g4a_blk_R<rows>`: one generic encoder layer `ab_x_in -> ab_x_out`.
pub fn build_block_graph(d: &G4aDims, rows: u64, elf: &[(String, String)]) -> GraphBuilder {
    let mut gb = new_graph(format!("g_g4a_blk_R{rows}"), elf);
    let (bf, f) = (SynDataType::Bf16, SynDataType::Float);
    let (h, n) = (d.hid, rows);
    let mut b = Ab { gb: &mut gb, d, n };
    let x = b.act("ab_x_in", bf, &[h, n]);
    let x1 = b.ffn(x, "ab_f1", "ab_x1");
    let hn = b.norm(x1, "ab_npre_w", h, n, "ab_h");
    let q = b.lin(hn, "ab_q", h, h, n, "ab_q");
    let k = b.lin(hn, "ab_k", h, h, n, "ab_k");
    let v = b.lin(hn, "ab_v", h, h, n, "ab_v");
    let rel = b.w("ab_rel", f, &[h, d.band]);
    let qs = b.w("ab_qs", f, &[128]);
    let at = b.act("ab_attn", bf, &[h, n]);
    let mut prm = d.cap.to_le_bytes().to_vec();
    prm.extend_from_slice(&key_scale().to_le_bytes());
    b.gb
        .add_node("gaudium_ga_relattn", "ab_relattn", &[q, k, v, rel, qs], &[at], &prm);
    let po = b.lin(at, "ab_post", h, h, n, "ab_po");
    let pn = b.norm(po, "ab_npost_w", h, n, "ab_pn");
    let x2 = b.bin("add_fwd_bf16", x1, pn, bf, &[h, n], "ab_x2");
    let lh = b.norm(x2, "ab_lpre_w", h, n, "ab_lh");
    let ls = b.lin(lh, "ab_ls", h, 2 * h, n, "ab_ls");
    let g = b.activ(ls, h, 1, "ab_glu");
    let dww = b.w("ab_dw_W", bf, &[h, d.kw]);
    let dw = b.act("ab_dw", bf, &[h, n]);
    b.gb.add_node("gaudium_ga_dwconv", "ab_dwconv", &[g, dww], &[dw], &[]);
    let cn = b.norm(dw, "ab_cn_w", h, n, "ab_cn");
    let cs = b.activ(cn, h, 0, "ab_cs");
    let le = b.lin(cs, "ab_le", h, h, n, "ab_le");
    let x3 = b.bin("add_fwd_bf16", x2, le, bf, &[h, n], "ab_x3");
    let x4 = b.ffn(x3, "ab_f2", "ab_x4");
    b.norm(x4, "ab_nout_w", h, n, "ab_x_out");
    gb
}

/// `g_g4a_out_R<rows>`: `ao_x_in {H, rows}` -> the soft tokens `a_feat {decoder width, rows}`.
pub fn build_out_graph(d: &G4aDims, rows: u64, elf: &[(String, String)]) -> GraphBuilder {
    let mut gb = new_graph(format!("g_g4a_out_R{rows}"), elf);
    let (bf, f) = (SynDataType::Bf16, SynDataType::Float);
    let (h, o, n) = (d.hid, d.out, rows);
    let mut b = Ab { gb: &mut gb, d, n };
    let x = b.act("ao_x_in", bf, &[h, n]);
    // W x + b in f32, one rounding (the reference's BF16 linear with a bias adds the bias to its
    // f32 sums before it rounds)
    let wo = b.w("A_out_W", bf, &[h, o]);
    let s = b.act("ao_sum", f, &[o, n]);
    b.gb.op_gemm("ao_gemm", x, wo, s, false, true);
    let bias = b.w("A_out_b", f, &[o, 1]);
    let sb = b.bin("add_fwd_f32", s, bias, f, &[o, n], "ao_sb");
    let y = b.round(sb, &[o, n], "ao_y");
    let nrm = b.norm(y, "A_oneo_w", o, n, "ao_n");
    let wp = b.w("A_proj_W", bf, &[o, d.dec_hid]);
    let out = b.act("a_feat", bf, &[d.dec_hid, n]);
    b.gb.op_gemm("ao_proj_gemm", nrm, wp, out, false, true);
    gb
}

/// `g_g4a_raw_R<r>`: the raw form (the 12B): `r` frames of samples `a_raw {spt, r}` -> the soft
/// tokens `a_feat {decoder width, r}`: a weightless RMS norm (f32, one rounding) and the embedder's
/// projection.
pub fn build_raw_graph(d: &G4aDims, r: u64, elf: &[(String, String)]) -> GraphBuilder {
    let mut gb = new_graph(format!("g_g4a_raw_R{r}"), elf);
    let bf = SynDataType::Bf16;
    let mut b = Ab { gb: &mut gb, d, n: r };
    let x = b.act("a_raw", bf, &[d.spt, r]);
    let nrm = b.norm(x, "A_raw_one", d.spt, r, "ar_n");
    let wp = b.w("A_rawproj_W", bf, &[d.spt, d.dec_hid]);
    let out = b.act("a_feat", bf, &[d.dec_hid, r]);
    b.gb.op_gemm("ar_proj_gemm", nrm, wp, out, false, true);
    gb
}

/// The recipes of a clip size, in launch order: the encoder's three, or the raw form's one
/// recipe of `RAW_ROWS` rows (whatever the clip).
pub fn graphs(d: &G4aDims, rows: u64, elf: &[(String, String)]) -> Vec<GraphBuilder> {
    match d.kind {
        G4aKind::Encoder => vec![
            build_sub_graph(d, rows, elf),
            build_block_graph(d, rows, elf),
            build_out_graph(d, rows, elf),
        ],
        G4aKind::Raw => vec![build_raw_graph(d, RAW_ROWS, elf)],
    }
}
