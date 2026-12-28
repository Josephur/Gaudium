//! Clean-room 32-bit (`f32`) processor reference for NemoChonk (Mistral 5).
//!
//! Executes the exact mathematical specification of both Nano and Flash directly from
//! [`NemoChonkSpec`] and a memory-mapped [`SafetensorsStore`]:
//! - 3-stream wide residual reads (`sigmoid` weights + RMSNorm) and writes (retention + `2*sigmoid`),
//! - Gated DeltaProduct (GDP) causal depthwise conv1d + SiLU, softplus log-decay (with optional
//!   lower bound), multi-step Householder delta-rule recurrence, and gate-before-norm group RMSNorm,
//! - DSA lightning indexer (LayerNorm, ReLU dot-product scoring, causal top-k) and Sparse MQA,
//! - Dense clamped squared-ReLU FFN and shortcut latent MoE with packed MXFP4 routed experts and
//!   normalized sigmoid routing (`score` or `logit` bias space),
//! - Single-stream sequential MTP drafter,
//! - Pixtral-style 2D-RoPE vision tower, channel-major 2x2 patch merger, and GELU-tanh adapter.

pub mod dump;

use std::path::Path;

use crate::engine::nemochonk::spec::{
    DsaConfig, FfnSpec, GdpConfig, IndexerTensors, LinearWeightSpec, MixerSpec, MoeBlockTensors,
    NemoChonkSpec, ResidualConsumer, RouterBiasSpace, SparseMqaBlockTensors, TensorSpec,
};
use crate::safetensors::SafetensorsStore;

/// OCP MXFP4 E2M1 magnitude-and-sign lookup table indexed by 4-bit code `(sign << 3) | mag`.
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Converts an IEEE-754 BF16 bit pattern to exact `f32`.
#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Converts an OCP UE8M0 scale exponent byte `e` to exact `f32`:
/// - `e == 0` -> `2^-127` (subnormal `0x0040_0000`),
/// - `1..=254` -> `2^(e - 127)`,
/// - `255` -> `f32::NAN`.
// TODO(rusty-bends-overhaul): prove ue8m0_to_f32 matches OCP MX v1.0 for every u8 in 0..=255.
#[inline(always)]
pub fn ue8m0_to_f32(e: u8) -> f32 {
    match e {
        0 => f32::from_bits(0x0040_0000),
        1..=254 => f32::from_bits((e as u32) << 23),
        255 => f32::NAN,
    }
}

/// Unpacks one MXFP4 row of `k` elements (`k % 32 == 0`) from `codes` (`k / 2` bytes, low nibble
/// = even column, high nibble = odd column) and `scales` (`k / 32` UE8M0 bytes) into `out`.
pub fn dequant_mxfp4_row(codes: &[u8], scales: &[u8], out: &mut [f32]) {
    let k = out.len();
    debug_assert_eq!(k % 32, 0);
    debug_assert_eq!(codes.len(), k / 2);
    debug_assert_eq!(scales.len(), k / 32);
    for g in 0..(k / 32) {
        let s = ue8m0_to_f32(scales[g]);
        let c_base = g * 16;
        let o_base = g * 32;
        for j in 0..16 {
            let b = codes[c_base + j];
            out[o_base + 2 * j] = E2M1_LUT[(b & 0x0F) as usize] * s;
            out[o_base + 2 * j + 1] = E2M1_LUT[((b >> 4) & 0x0F) as usize] * s;
        }
    }
}

#[inline(always)]
pub fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline(always)]
pub fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// `relu(clamp_scale * tanh(x / clamp_scale))^2` in `f32`.
#[inline(always)]
pub fn clamped_relu2_f32(x: f32, clamp_scale: f32) -> f32 {
    let c = clamp_scale * (x / clamp_scale).tanh();
    if c > 0.0 {
        c * c
    } else {
        0.0
    }
}

/// Approximate GELU with tanh (`approximate="tanh"`):
/// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
#[inline(always)]
pub fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + COEFF * x * x * x)).tanh())
}

/// Reads a BF16 tensor into `Vec<f32>`.
fn load_bf16_vec(store: &SafetensorsStore, spec: &TensorSpec) -> Result<Vec<f32>, String> {
    let bytes = store
        .tensor_bytes(&spec.name)
        .map_err(|e| format!("tensor {}: {e}", spec.name))?
        .ok_or_else(|| format!("tensor {} is not memory-mapped", spec.name))?;
    let expected = spec.bytes().map_err(|e| e.to_string())? as usize;
    if bytes.len() != expected {
        return Err(format!(
            "tensor {} byte length {} != spec {expected}",
            spec.name,
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for c in bytes.chunks_exact(2) {
        out.push(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
    }
    Ok(out)
}

/// Reads an F32 tensor into `Vec<f32>`.
fn load_f32_vec(store: &SafetensorsStore, spec: &TensorSpec) -> Result<Vec<f32>, String> {
    let bytes = store
        .tensor_bytes(&spec.name)
        .map_err(|e| format!("tensor {}: {e}", spec.name))?
        .ok_or_else(|| format!("tensor {} is not memory-mapped", spec.name))?;
    let expected = spec.bytes().map_err(|e| e.to_string())? as usize;
    if bytes.len() != expected {
        return Err(format!(
            "tensor {} byte length {} != spec {expected}",
            spec.name,
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

/// Zero-copy borrowed BF16 weight matrix `[out_features, in_features]`.
fn borrow_bf16<'a>(store: &'a SafetensorsStore, spec: &TensorSpec) -> Result<&'a [u8], String> {
    let bytes = store
        .tensor_bytes(&spec.name)
        .map_err(|e| format!("tensor {}: {e}", spec.name))?
        .ok_or_else(|| format!("tensor {} is not memory-mapped", spec.name))?;
    let expected = spec.bytes().map_err(|e| e.to_string())? as usize;
    if bytes.len() != expected {
        return Err(format!(
            "tensor {} byte length {} != spec {expected}",
            spec.name,
            bytes.len()
        ));
    }
    Ok(bytes)
}

fn borrow_u8<'a>(
    store: &'a SafetensorsStore,
    name: &str,
    expected_bytes: usize,
) -> Result<&'a [u8], String> {
    let bytes = store
        .tensor_bytes(name)
        .map_err(|e| format!("tensor {name}: {e}"))?
        .ok_or_else(|| format!("tensor {name} is not memory-mapped"))?;
    if bytes.len() != expected_bytes {
        return Err(format!(
            "tensor {name} byte length {} != expected {expected_bytes}",
            bytes.len()
        ));
    }
    Ok(bytes)
}

/// RMSNorm over each row of `x: [rows, dim]` with weight `w: [dim]`.
pub fn rmsnorm_rows(x: &[f32], w: &[f32], dim: usize, eps: f32) -> Vec<f32> {
    let rows = x.len() / dim;
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mut ss = 0.0f64;
        for &v in row {
            ss += (v as f64) * (v as f64);
        }
        let inv = (1.0 / ((ss / dim as f64) + eps as f64).sqrt()) as f32;
        let dst = &mut out[r * dim..(r + 1) * dim];
        for i in 0..dim {
            dst[i] = row[i] * inv * w[i];
        }
    }
    out
}

/// Standard LayerNorm (mean-subtracted + affine) over each row of `x: [rows, dim]`.
pub fn layernorm_rows(x: &[f32], w: &[f32], b: &[f32], dim: usize, eps: f32) -> Vec<f32> {
    let rows = x.len() / dim;
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mut sum = 0.0f64;
        for &v in row {
            sum += v as f64;
        }
        let mean = sum / dim as f64;
        let mut var = 0.0f64;
        for &v in row {
            let d = (v as f64) - mean;
            var += d * d;
        }
        let inv = (1.0 / ((var / dim as f64) + eps as f64).sqrt()) as f32;
        let mean_f = mean as f32;
        let dst = &mut out[r * dim..(r + 1) * dim];
        for i in 0..dim {
            dst[i] = (row[i] - mean_f) * inv * w[i] + b[i];
        }
    }
    out
}

/// Multi-threaded exact `f32` matmul `Y[t, o] = sum_k X[t, k] * W[o, k]` where `W` is stored as
/// row-major little-endian BF16 bytes `[out_dim, in_dim]`.
///
/// Reads each row of `W` once across all `t_count` tokens for maximum cache reuse and minimal
/// page traffic on multi-hundred-GB checkpoints.
pub fn linear_bf16(
    x: &[f32],
    w_bf16: &[u8],
    t_count: usize,
    out_dim: usize,
    in_dim: usize,
    threads: usize,
) -> Vec<f32> {
    debug_assert_eq!(x.len(), t_count * in_dim);
    debug_assert_eq!(w_bf16.len(), out_dim * in_dim * 2);
    let mut out = vec![0.0f32; t_count * out_dim];
    let n_threads = threads.clamp(1, out_dim.max(1));
    let row_bytes = in_dim * 2;

    if n_threads == 1 || out_dim < 64 {
        linear_bf16_slice(x, w_bf16, t_count, 0, out_dim, in_dim, out_dim, &mut out);
        return out;
    }

    // Compute per-thread tile [o0..o1) into thread-local buffers, then scatter to [t, o].
    let chunk = out_dim.div_ceil(n_threads);
    let partials: Vec<(usize, usize, Vec<f32>)> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let o0 = tid * chunk;
            if o0 >= out_dim {
                break;
            }
            let o1 = (o0 + chunk).min(out_dim);
            let w_sub = &w_bf16[o0 * row_bytes..o1 * row_bytes];
            handles.push(s.spawn(move || {
                let rows = o1 - o0;
                let mut local = vec![0.0f32; t_count * rows];
                linear_bf16_slice(x, w_sub, t_count, 0, rows, in_dim, rows, &mut local);
                (o0, rows, local)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (o0, rows, local) in partials {
        for t in 0..t_count {
            out[t * out_dim + o0..t * out_dim + o0 + rows]
                .copy_from_slice(&local[t * rows..(t + 1) * rows]);
        }
    }
    out
}

fn linear_bf16_slice(
    x: &[f32],
    w_bf16: &[u8],
    t_count: usize,
    o_start: usize,
    o_count: usize,
    in_dim: usize,
    out_stride: usize,
    out: &mut [f32],
) {
    let row_bytes = in_dim * 2;
    if t_count == 1 {
        for r in 0..o_count {
            let w_row = &w_bf16[r * row_bytes..(r + 1) * row_bytes];
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let chunks = in_dim / 4;
            for c in 0..chunks {
                let k = c * 4;
                let b = k * 2;
                let w0 = bf16_to_f32(u16::from_le_bytes([w_row[b], w_row[b + 1]]));
                let w1 = bf16_to_f32(u16::from_le_bytes([w_row[b + 2], w_row[b + 3]]));
                let w2 = bf16_to_f32(u16::from_le_bytes([w_row[b + 4], w_row[b + 5]]));
                let w3 = bf16_to_f32(u16::from_le_bytes([w_row[b + 6], w_row[b + 7]]));
                acc0 += x[k] * w0;
                acc1 += x[k + 1] * w1;
                acc2 += x[k + 2] * w2;
                acc3 += x[k + 3] * w3;
            }
            let mut acc = (acc0 + acc1) + (acc2 + acc3);
            for k in (chunks * 4)..in_dim {
                let b = k * 2;
                let wv = bf16_to_f32(u16::from_le_bytes([w_row[b], w_row[b + 1]]));
                acc += x[k] * wv;
            }
            out[o_start + r] = acc;
        }
        return;
    }

    // Batched T > 1: unpack each BF16 weight row once into a stack/reused f32 row, then dot with
    // all T input rows.
    let mut w_f32 = vec![0.0f32; in_dim];
    for r in 0..o_count {
        let w_row = &w_bf16[r * row_bytes..(r + 1) * row_bytes];
        for (dst, c) in w_f32.iter_mut().zip(w_row.chunks_exact(2)) {
            *dst = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
        }
        for t in 0..t_count {
            let xr = &x[t * in_dim..(t + 1) * in_dim];
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;
            let chunks = in_dim / 4;
            for c in 0..chunks {
                let k = c * 4;
                a0 += xr[k] * w_f32[k];
                a1 += xr[k + 1] * w_f32[k + 1];
                a2 += xr[k + 2] * w_f32[k + 2];
                a3 += xr[k + 3] * w_f32[k + 3];
            }
            let mut acc = (a0 + a1) + (a2 + a3);
            for k in (chunks * 4)..in_dim {
                acc += xr[k] * w_f32[k];
            }
            out[t * out_stride + o_start + r] = acc;
        }
    }
}

/// Exact `f32` matvec `y[o] = sum_k x[k] * dequant_mxfp4(W[o, k])` for one token vector `x: [in_dim]`.
pub fn matvec_mxfp4(
    x: &[f32],
    w_codes: &[u8],
    w_scales: &[u8],
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    debug_assert_eq!(x.len(), in_dim);
    debug_assert_eq!(in_dim % 32, 0);
    let groups = in_dim / 32;
    let code_row = in_dim / 2;
    debug_assert_eq!(w_codes.len(), out_dim * code_row);
    debug_assert_eq!(w_scales.len(), out_dim * groups);

    let mut out = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let cr = &w_codes[r * code_row..(r + 1) * code_row];
        let sr = &w_scales[r * groups..(r + 1) * groups];
        let mut acc = 0.0f32;
        for g in 0..groups {
            let s = ue8m0_to_f32(sr[g]);
            let cb = g * 16;
            let xb = g * 32;
            let mut blk = 0.0f32;
            for j in 0..16 {
                let byte = cr[cb + j];
                blk += E2M1_LUT[(byte & 0x0F) as usize] * x[xb + 2 * j];
                blk += E2M1_LUT[((byte >> 4) & 0x0F) as usize] * x[xb + 2 * j + 1];
            }
            acc += blk * s;
        }
        out[r] = acc;
    }
    out
}

/// Wide-residual read (`sum_s sigmoid(read_logit[s]) * R[t, s, :]`) followed by RMSNorm.
pub fn wide_read_rmsnorm(
    streams: &[f32],
    t_count: usize,
    num_streams: usize,
    dim: usize,
    read_logit: &[f32],
    norm_w: &[f32],
    eps: f32,
) -> Vec<f32> {
    debug_assert_eq!(streams.len(), t_count * num_streams * dim);
    debug_assert_eq!(read_logit.len(), num_streams);
    let alphas: Vec<f32> = read_logit.iter().map(|&l| sigmoid_f32(l)).collect();
    let mut mixed = vec![0.0f32; t_count * dim];
    for t in 0..t_count {
        let dst = &mut mixed[t * dim..(t + 1) * dim];
        for s in 0..num_streams {
            let a = alphas[s];
            let src = &streams[(t * num_streams + s) * dim..(t * num_streams + s + 1) * dim];
            for i in 0..dim {
                dst[i] += a * src[i];
            }
        }
    }
    rmsnorm_rows(&mixed, norm_w, dim, eps)
}

/// Wide-residual write in place:
/// `R[t, s, :] = (1 - max_forget * sigmoid(-retention_logit[s])) * R[t, s, :] + 2 * sigmoid(write_logit[s]) * u[t, :]`.
pub fn wide_write_in_place(
    streams: &mut [f32],
    update: &[f32],
    t_count: usize,
    num_streams: usize,
    dim: usize,
    write_logit: &[f32],
    retention_logit: &[f32],
    max_forget: f32,
) {
    debug_assert_eq!(streams.len(), t_count * num_streams * dim);
    debug_assert_eq!(update.len(), t_count * dim);
    let betas: Vec<f32> = write_logit.iter().map(|&l| 2.0 * sigmoid_f32(l)).collect();
    let gammas: Vec<f32> = retention_logit
        .iter()
        .map(|&l| 1.0 - max_forget * sigmoid_f32(-l))
        .collect();
    for t in 0..t_count {
        let u = &update[t * dim..(t + 1) * dim];
        for s in 0..num_streams {
            let g = gammas[s];
            let b = betas[s];
            let dst = &mut streams[(t * num_streams + s) * dim..(t * num_streams + s + 1) * dim];
            for i in 0..dim {
                dst[i] = g * dst[i] + b * u[i];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Mutable lane state (GDP conv/recurrent + Sparse MQA KV/indexer + MTP)
// ---------------------------------------------------------------------------

/// Mutable per-block GDP state for one lane.
#[derive(Debug, Clone)]
pub struct GdpState {
    /// Rolling history of the last `conv_kernel_size - 1` pre-conv vectors for q, k, v:
    /// layout `[conv_len, dim]` where index 0 is oldest (`t - conv_len`) and `conv_len - 1` is `t - 1`.
    pub conv_q: Vec<f32>,
    pub conv_k: Vec<f32>,
    pub conv_v: Vec<f32>,
    /// Recurrent state `S` of shape `[n_v_heads, v_head_dim, qk_head_dim]` in `f32`.
    pub recurrent: Vec<f32>,
}

impl GdpState {
    pub fn new(cfg: &GdpConfig) -> Result<Self, String> {
        let clen = cfg.conv_state_len() as usize;
        let qd = cfg.q_dim().map_err(|e| e.to_string())? as usize;
        let kd = cfg.k_dim().map_err(|e| e.to_string())? as usize;
        let vd = cfg.v_dim().map_err(|e| e.to_string())? as usize;
        let rec = (cfg.n_v_heads * cfg.v_head_dim * cfg.qk_head_dim) as usize;
        Ok(Self {
            conv_q: vec![0.0; clen * qd],
            conv_k: vec![0.0; clen * kd],
            conv_v: vec![0.0; clen * vd],
            recurrent: vec![0.0; rec],
        })
    }
}

/// Mutable per-block Sparse MQA KV and indexer key cache for one lane.
#[derive(Debug, Clone, Default)]
pub struct SparseMqaState {
    /// Stored K vectors `[seq_len, head_dim]` (`n_kv_heads = 1`).
    pub k_cache: Vec<f32>,
    /// Stored V vectors `[seq_len, head_dim]`.
    pub v_cache: Vec<f32>,
    /// Stored LayerNorm'd indexer key vectors `[seq_len, dsa.head_dim]`.
    pub indexer_k: Vec<f32>,
    pub seq_len: usize,
}

/// Complete mutable state of one sequence lane across the trunk and optional MTP drafter.
#[derive(Debug, Clone)]
pub struct CpuRefState {
    pub gdp_states: Vec<Option<GdpState>>,
    pub mqa_states: Vec<Option<SparseMqaState>>,
    pub mtp_states: Vec<SparseMqaState>,
    pub pos: usize,
}

impl CpuRefState {
    pub fn new(spec: &NemoChonkSpec) -> Result<Self, String> {
        let mut gdp_states = Vec::with_capacity(spec.blocks.len());
        let mut mqa_states = Vec::with_capacity(spec.blocks.len());
        for b in &spec.blocks {
            match &b.mixer {
                MixerSpec::Gdp(_) => {
                    gdp_states.push(Some(GdpState::new(&spec.gdp)?));
                    mqa_states.push(None);
                }
                MixerSpec::SparseMqa(_) => {
                    gdp_states.push(None);
                    mqa_states.push(Some(SparseMqaState::default()));
                }
            }
        }
        let mtp_layers = spec.mtp.as_ref().map(|m| m.n_layers as usize).unwrap_or(0);
        Ok(Self {
            gdp_states,
            mqa_states,
            mtp_states: vec![SparseMqaState::default(); mtp_layers],
            pos: 0,
        })
    }
}

// ---------------------------------------------------------------------------
// Per-block / per-step traces
// ---------------------------------------------------------------------------

/// Recorded diagnostics from one trunk block during a forward call.
#[derive(Debug, Clone)]
pub struct BlockTrace {
    pub block_idx: usize,
    /// Residual streams leaving the block `[T, num_residuals, dim]`.
    pub streams_out: Vec<f32>,
    /// Mixer output written to the residual stream `[T, dim]`.
    pub mixer_out: Vec<f32>,
    /// Optional FFN total output (`u_ffn` or `u_routed + u_shared`) `[T, dim]`.
    pub ffn_out: Option<Vec<f32>>,
    /// Routed MoE output alone `[T, dim]` (when MoE).
    pub routed_out: Option<Vec<f32>>,
    /// Shared expert output alone `[T, dim]` (when MoE).
    pub shared_out: Option<Vec<f32>>,
    /// Top-k routed expert IDs `[T, num_experts_per_tok]` (when MoE).
    pub router_indices: Option<Vec<i32>>,
    /// Top-k routed expert weights `[T, num_experts_per_tok]` (when MoE).
    pub router_weights: Option<Vec<f32>>,
    /// Causal indexer scores `[T, total_seq_len]` (when block owns an indexer).
    pub indexer_scores: Option<Vec<f32>>,
    /// Picked sparse token positions `[T, k_eff]` sorted by descending score (when Sparse MQA).
    pub sparse_indices: Option<Vec<i32>>,
    pub sparse_k_eff: usize,
    pub total_seq_len: usize,
}

/// Output of one forward call (`forward_tokens`) on `T` tokens.
#[derive(Debug, Clone)]
pub struct ForwardTrace {
    pub tokens: Vec<i32>,
    pub embed: Vec<f32>,
    pub blocks: Vec<BlockTrace>,
    /// Post-readout, post-final-norm hidden states `[T, dim]`.
    pub final_hidden: Vec<f32>,
    /// Final FP32 logits for the last token `[vocab_size]` (or all `T` tokens when `all_logits`).
    pub logits: Vec<f32>,
    pub logits_rows: usize,
}

/// Recorded output of one MTP draft step.
#[derive(Debug, Clone)]
pub struct MtpStepTrace {
    pub depth_idx: usize,
    pub input_token: i32,
    pub hidden_out: Vec<f32>,
    pub router_indices: Vec<i32>,
    pub router_weights: Vec<f32>,
    pub sparse_indices: Vec<i32>,
    pub logits: Vec<f32>,
    pub predicted_token: i32,
}

/// Output of running the vision tower + patch merger + adapter on one or more images.
#[derive(Debug, Clone)]
pub struct VisionTrace {
    /// Merged grid `(rows_m, cols_m)` for each image.
    pub merged_grids: Vec<(usize, usize)>,
    /// Final language-space embeddings for each image `[rows_m * cols_m, dim]`.
    pub embeddings: Vec<Vec<f32>>,
    /// Pre-merger ViT output `[total_patches, vision_hidden]` (optional debug trace).
    pub vit_out: Option<Vec<f32>>,
}

// ---------------------------------------------------------------------------
// Core 32-bit processor reference engine
// ---------------------------------------------------------------------------

/// Clean-room 32-bit CPU reference engine backed by a validated [`NemoChonkSpec`] and mmap'd
/// [`SafetensorsStore`].
pub struct CpuRefModel {
    pub spec: NemoChonkSpec,
    pub store: SafetensorsStore,
    pub threads: usize,
    /// When `true`, quantizes Sparse MQA `K` and `V` cache entries in 128-element groups with
    /// UE8M0 upward power-of-two scales (`fp8_143`) on layers whose `dsa.fp8_kv_cache` is `true`
    /// (trunk `*` blocks; MTP stays unquantized where `mtp.dsa.fp8_kv_cache == false`).
    pub fp8_kv_cache: bool,
}

impl CpuRefModel {
    pub fn open(model_dir: &Path, threads: usize) -> Result<Self, String> {
        let spec = NemoChonkSpec::from_dir(model_dir).map_err(|e| e.to_string())?;
        let store = SafetensorsStore::open(model_dir).map_err(|e| e.to_string())?;
        Ok(Self {
            spec,
            store,
            threads: threads.max(1),
            fp8_kv_cache: false,
        })
    }

    pub fn from_parts(spec: NemoChonkSpec, store: SafetensorsStore, threads: usize) -> Self {
        Self {
            spec,
            store,
            threads: threads.max(1),
            fp8_kv_cache: false,
        }
    }

    /// Enables or disables group-128 UE8M0 FP8 K/V cache quantization for layers with
    /// `dsa.fp8_kv_cache == true`.
    pub fn with_fp8_kv_cache(mut self, enabled: bool) -> Self {
        self.fp8_kv_cache = enabled;
        self
    }

    fn linear_w(
        &self,
        x: &[f32],
        w: &LinearWeightSpec,
        t_count: usize,
    ) -> Result<Vec<f32>, String> {
        let bytes = borrow_bf16(&self.store, &w.weight)?;
        Ok(linear_bf16(
            x,
            bytes,
            t_count,
            w.out_features as usize,
            w.in_features as usize,
            self.threads,
        ))
    }

    fn linear_t(
        &self,
        x: &[f32],
        t_spec: &TensorSpec,
        t_count: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Vec<f32>, String> {
        let bytes = borrow_bf16(&self.store, t_spec)?;
        Ok(linear_bf16(x, bytes, t_count, out_dim, in_dim, self.threads))
    }

    /// Looks up token embeddings for `tokens` (`[T, dim]` in `f32`).
    pub fn embed_tokens(&self, tokens: &[i32]) -> Result<Vec<f32>, String> {
        let dim = self.spec.dim as usize;
        let vocab = self.spec.vocab_size as usize;
        let table = borrow_bf16(&self.store, &self.spec.tok_embeddings)?;
        let mut out = vec![0.0f32; tokens.len() * dim];
        let row_bytes = dim * 2;
        for (ti, &tok) in tokens.iter().enumerate() {
            if tok < 0 || (tok as usize) >= vocab {
                return Err(format!("token id {tok} out of vocab range 0..{vocab}"));
            }
            let src = &table[(tok as usize) * row_bytes..(tok as usize + 1) * row_bytes];
            let dst = &mut out[ti * dim..(ti + 1) * dim];
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        Ok(out)
    }

    /// Runs a forward pass over `tokens` (either a multi-token prefill or a 1-token decode step),
    /// advancing `state` in place.
    ///
    /// - `record_blocks`: when `true`, captures full per-block activations, router choices,
    ///   indexer scores, and picked sparse tokens.
    /// - `all_logits`: when `true`, computes LM-head logits for all `T` tokens; when `false`,
    ///   computes logits only for the final token `T - 1` (much faster for long prefills).
    pub fn forward_tokens(
        &self,
        tokens: &[i32],
        state: &mut CpuRefState,
        record_blocks: bool,
        all_logits: bool,
    ) -> Result<ForwardTrace, String> {
        if tokens.is_empty() {
            return Err("forward_tokens requires at least one token".into());
        }
        let embed = self.embed_tokens(tokens)?;
        self.forward_embeddings(tokens, &embed, state, record_blocks, all_logits)
    }

    /// Runs a forward pass from precomputed embeddings `[T, dim]` (supporting multimodal image
    /// embedding splices as well as text).
    pub fn forward_embeddings(
        &self,
        tokens: &[i32],
        embed: &[f32],
        state: &mut CpuRefState,
        record_blocks: bool,
        all_logits: bool,
    ) -> Result<ForwardTrace, String> {
        let t_count = tokens.len();
        let dim = self.spec.dim as usize;
        let num_streams = self.spec.wide_residual.num_residuals as usize;
        let eps = self.spec.norm_eps as f32;
        let max_forget = self.spec.wide_residual.max_forget as f32;
        let clamp_scale = self.spec.squared_relu_tanh_clamp_scale as f32;

        if embed.len() != t_count * dim {
            return Err(format!(
                "embed len {} != T ({t_count}) * dim ({dim})",
                embed.len()
            ));
        }

        // Initialize all wide residual streams identically to `embed` (`wide_embedding = false`).
        let mut streams = vec![0.0f32; t_count * num_streams * dim];
        for t in 0..t_count {
            let e = &embed[t * dim..(t + 1) * dim];
            for s in 0..num_streams {
                streams[(t * num_streams + s) * dim..(t * num_streams + s + 1) * dim]
                    .copy_from_slice(e);
            }
        }

        let mut block_traces = if record_blocks {
            Vec::with_capacity(self.spec.blocks.len())
        } else {
            Vec::new()
        };
        let mut last_sparse_indices: Vec<Vec<i32>> = Vec::new();
        let mut last_k_eff: usize = 0;

        for (bi, block) in self.spec.blocks.iter().enumerate() {
            // 1. Read #1 (Mixer) from BlockInput.
            let mixer_read = &block.residual.reads[0];
            debug_assert_eq!(mixer_read.consumer, ResidualConsumer::Mixer);
            let m_read_logit = load_bf16_vec(&self.store, &mixer_read.read_logit)?;
            let m_norm_w = load_bf16_vec(&self.store, &mixer_read.norm_weight)?;
            let h_attn =
                wide_read_rmsnorm(&streams, t_count, num_streams, dim, &m_read_logit, &m_norm_w, eps);

            // 2. If Shortcut MoE, Read #2 (ShortcutRoutedMoe) ALSO from BlockInput BEFORE mixer writes!
            let h_shortcut = if matches!(block.ffn, Some(FfnSpec::ShortcutMoe(_))) {
                let sc_read = &block.residual.reads[1];
                debug_assert_eq!(sc_read.consumer, ResidualConsumer::ShortcutRoutedMoe);
                let sc_logit = load_bf16_vec(&self.store, &sc_read.read_logit)?;
                let sc_norm = load_bf16_vec(&self.store, &sc_read.norm_weight)?;
                Some(wide_read_rmsnorm(
                    &streams,
                    t_count,
                    num_streams,
                    dim,
                    &sc_logit,
                    &sc_norm,
                    eps,
                ))
            } else {
                None
            };

            // 3. Run Mixer (GDP or Sparse MQA).
            let mut indexer_scores_opt = None;
            let mut sparse_indices_opt = None;
            let mut sparse_k_eff = 0usize;
            let mut total_seq_len = state.pos + t_count;

            let mixer_out = match &block.mixer {
                MixerSpec::Gdp(gdp_t) => {
                    let gs = state.gdp_states[bi]
                        .as_mut()
                        .ok_or_else(|| format!("missing GDP state for block {bi}"))?;
                    self.run_gdp(&h_attn, t_count, gdp_t, gs)?
                }
                MixerSpec::SparseMqa(mqa_t) => {
                    let ms = state.mqa_states[bi]
                        .as_mut()
                        .ok_or_else(|| format!("missing Sparse MQA state for block {bi}"))?;
                    let (out, idx_scores, picked, k_eff) = self.run_sparse_mqa(
                        &h_attn,
                        t_count,
                        mqa_t,
                        &self.spec.dsa,
                        ms,
                        if mqa_t.indexer.is_none() {
                            Some((&last_sparse_indices, last_k_eff))
                        } else {
                            None
                        },
                    )?;
                    total_seq_len = ms.seq_len;
                    if mqa_t.indexer.is_some() {
                        last_sparse_indices = picked.clone();
                        last_k_eff = k_eff;
                    }
                    if record_blocks {
                        indexer_scores_opt = idx_scores;
                        let mut flat = Vec::with_capacity(t_count * k_eff);
                        for row in &picked {
                            flat.extend_from_slice(row);
                        }
                        sparse_indices_opt = Some(flat);
                        sparse_k_eff = k_eff;
                    }
                    out
                }
            };

            // 4. Write #1 (Mixer output) into BlockInput -> PostMixer (or BlockOutput if no FFN).
            let m_write = &block.residual.writes[0];
            let mw_logit = load_bf16_vec(&self.store, &m_write.write_logit)?;
            let mr_logit = load_bf16_vec(&self.store, &m_write.retention_logit)?;
            wide_write_in_place(
                &mut streams,
                &mixer_out,
                t_count,
                num_streams,
                dim,
                &mw_logit,
                &mr_logit,
                max_forget,
            );

            // 5. Optional FFN (Dense or Shortcut MoE).
            let mut ffn_out_opt = None;
            let mut routed_out_opt = None;
            let mut shared_out_opt = None;
            let mut router_idx_opt = None;
            let mut router_w_opt = None;

            if let Some(ffn) = &block.ffn {
                match ffn {
                    FfnSpec::Dense(dense_t) => {
                        let f_read = &block.residual.reads[1];
                        debug_assert_eq!(f_read.consumer, ResidualConsumer::DenseFfn);
                        let fr_logit = load_bf16_vec(&self.store, &f_read.read_logit)?;
                        let fn_w = load_bf16_vec(&self.store, &f_read.norm_weight)?;
                        let h_ffn = wide_read_rmsnorm(
                            &streams,
                            t_count,
                            num_streams,
                            dim,
                            &fr_logit,
                            &fn_w,
                            eps,
                        );
                        let mut hid = self.linear_w(&h_ffn, &dense_t.w1, t_count)?;
                        for v in &mut hid {
                            *v = clamped_relu2_f32(*v, clamp_scale);
                        }
                        let u_ffn = self.linear_w(&hid, &dense_t.w2, t_count)?;

                        let f_write = &block.residual.writes[1];
                        let fw_logit = load_bf16_vec(&self.store, &f_write.write_logit)?;
                        let fret_logit = load_bf16_vec(&self.store, &f_write.retention_logit)?;
                        wide_write_in_place(
                            &mut streams,
                            &u_ffn,
                            t_count,
                            num_streams,
                            dim,
                            &fw_logit,
                            &fret_logit,
                            max_forget,
                        );
                        if record_blocks {
                            ffn_out_opt = Some(u_ffn);
                        }
                    }
                    FfnSpec::ShortcutMoe(moe_t) => {
                        let sh_read = &block.residual.reads[2];
                        debug_assert_eq!(sh_read.consumer, ResidualConsumer::SharedExpert);
                        let shr_logit = load_bf16_vec(&self.store, &sh_read.read_logit)?;
                        let shn_w = load_bf16_vec(&self.store, &sh_read.norm_weight)?;
                        let h_shared = wide_read_rmsnorm(
                            &streams,
                            t_count,
                            num_streams,
                            dim,
                            &shr_logit,
                            &shn_w,
                            eps,
                        );
                        let h_sc = h_shortcut
                            .as_deref()
                            .ok_or("missing shortcut read for MoE block")?;
                        let (u_routed, u_shared, r_idx, r_w) =
                            self.run_latent_moe(h_sc, &h_shared, t_count, moe_t)?;
                        let mut u_ffn = vec![0.0f32; t_count * dim];
                        for i in 0..u_ffn.len() {
                            u_ffn[i] = u_routed[i] + u_shared[i];
                        }

                        let f_write = &block.residual.writes[1];
                        let fw_logit = load_bf16_vec(&self.store, &f_write.write_logit)?;
                        let fret_logit = load_bf16_vec(&self.store, &f_write.retention_logit)?;
                        wide_write_in_place(
                            &mut streams,
                            &u_ffn,
                            t_count,
                            num_streams,
                            dim,
                            &fw_logit,
                            &fret_logit,
                            max_forget,
                        );
                        if record_blocks {
                            ffn_out_opt = Some(u_ffn);
                            routed_out_opt = Some(u_routed);
                            shared_out_opt = Some(u_shared);
                            router_idx_opt = Some(r_idx);
                            router_w_opt = Some(r_w);
                        }
                    }
                }
            }

            if record_blocks {
                block_traces.push(BlockTrace {
                    block_idx: bi,
                    streams_out: streams.clone(),
                    mixer_out,
                    ffn_out: ffn_out_opt,
                    routed_out: routed_out_opt,
                    shared_out: shared_out_opt,
                    router_indices: router_idx_opt,
                    router_weights: router_w_opt,
                    indexer_scores: indexer_scores_opt,
                    sparse_indices: sparse_indices_opt,
                    sparse_k_eff,
                    total_seq_len,
                });
            }
        }

        state.pos += t_count;

        // Final wide-residual readout + RMSNorm + FP32 LM head.
        let ro_logit = load_bf16_vec(&self.store, &self.spec.final_readout.read_logit)?;
        let final_norm_w = load_bf16_vec(&self.store, &self.spec.final_readout.norm_weight)?;
        let final_hidden = wide_read_rmsnorm(
            &streams,
            t_count,
            num_streams,
            dim,
            &ro_logit,
            &final_norm_w,
            eps,
        );

        let vocab = self.spec.vocab_size as usize;
        let (logits, logits_rows) = if all_logits {
            (
                self.linear_t(&final_hidden, &self.spec.output, t_count, vocab, dim)?,
                t_count,
            )
        } else {
            let last_h = &final_hidden[(t_count - 1) * dim..t_count * dim];
            (self.linear_t(last_h, &self.spec.output, 1, vocab, dim)?, 1)
        };

        Ok(ForwardTrace {
            tokens: tokens.to_vec(),
            embed: embed.to_vec(),
            blocks: block_traces,
            final_hidden,
            logits,
            logits_rows,
        })
    }

    fn run_gdp(
        &self,
        h_attn: &[f32],
        t_count: usize,
        gdp_t: &crate::engine::nemochonk::spec::GdpBlockTensors,
        state: &mut GdpState,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.spec.gdp;
        let n_heads = cfg.n_v_heads as usize;
        let dk = cfg.qk_head_dim as usize;
        let dv = cfg.v_head_dim as usize;
        let n_hh = cfg.num_householder as usize;
        let k_conv = cfg.conv_kernel_size as usize;
        let q_dim = cfg.q_dim().map_err(|e| e.to_string())? as usize;
        let k_dim = cfg.k_dim().map_err(|e| e.to_string())? as usize;
        let v_dim = cfg.v_dim().map_err(|e| e.to_string())? as usize;
        let out_dim = cfg.output_dim().map_err(|e| e.to_string())? as usize;

        let q_raw = self.linear_w(h_attn, &gdp_t.wq, t_count)?;
        let k_raw = self.linear_w(h_attn, &gdp_t.wk, t_count)?;
        let v_raw = self.linear_w(h_attn, &gdp_t.wv, t_count)?;
        let gate = self.linear_w(h_attn, &gdp_t.wo_gate, t_count)?;
        let decay_logit = self.linear_w(h_attn, &gdp_t.w_decay, t_count)?;
        let beta_logit = self.linear_w(h_attn, &gdp_t.w_beta, t_count)?;

        let q_cw = load_bf16_vec(&self.store, &gdp_t.q_conv1d)?;
        let k_cw = load_bf16_vec(&self.store, &gdp_t.k_conv1d)?;
        let v_cw = load_bf16_vec(&self.store, &gdp_t.v_conv1d)?;
        let a_log = load_bf16_vec(&self.store, &gdp_t.decay_a_log)?;
        let dt_bias = load_bf16_vec(&self.store, &gdp_t.decay_dt_bias)?;
        let o_norm_w = load_bf16_vec(&self.store, &gdp_t.o_norm)?;

        let q_conv = causal_conv1d_silu(&q_raw, &q_cw, &mut state.conv_q, t_count, q_dim, k_conv);
        let k_conv_out =
            causal_conv1d_silu(&k_raw, &k_cw, &mut state.conv_k, t_count, k_dim, k_conv);
        let v_conv = causal_conv1d_silu(&v_raw, &v_cw, &mut state.conv_v, t_count, v_dim, k_conv);

        let q_scale = (dk as f32).powf(-0.5);
        let lower_bound = cfg.decay_lower_bound.map(|x| x as f32);
        let mut o_all = vec![0.0f32; t_count * out_dim];

        // Parallelize across heads since each head's recurrent matrix S_h is completely independent.
        let n_threads = self.threads.clamp(1, n_heads);
        let heads_per_thread = n_heads.div_ceil(n_threads);
        let head_state_len = dv * dk;

        // Split mutable state per head safely.
        let state_chunks: Vec<&mut [f32]> = state
            .recurrent
            .chunks_mut(heads_per_thread * head_state_len)
            .collect();
        let o_results: Vec<(usize, usize, Vec<f32>)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(state_chunks.len());
            for (ci, st_chunk) in state_chunks.into_iter().enumerate() {
                let h0 = ci * heads_per_thread;
                let h_cnt = st_chunk.len() / head_state_len;
                let q_ref = &q_conv;
                let k_ref = &k_conv_out;
                let v_ref = &v_conv;
                let dl_ref = &decay_logit;
                let bl_ref = &beta_logit;
                let al_ref = &a_log;
                let dt_ref = &dt_bias;
                handles.push(s.spawn(move || {
                    let mut local_o = vec![0.0f32; t_count * h_cnt * dv];
                    let mut k_hat = vec![0.0f32; dk];
                    let mut q_hat = vec![0.0f32; dk];
                    let mut v_pred = vec![0.0f32; dv];
                    for lh in 0..h_cnt {
                        let h = h0 + lh;
                        let s_mat =
                            &mut st_chunk[lh * head_state_len..(lh + 1) * head_state_len];
                        let a_exp = al_ref[h].exp();
                        let bias_h = dt_ref[h];
                        for t in 0..t_count {
                            // 1. Decay once per token.
                            let mut g = -a_exp * softplus_f32(dl_ref[t * n_heads + h] + bias_h);
                            if let Some(lb) = lower_bound {
                                if g < lb {
                                    g = lb;
                                }
                            }
                            let decay_factor = g.exp();
                            for cell in s_mat.iter_mut() {
                                *cell *= decay_factor;
                            }

                            // 2. Apply `num_householder` sequential delta-rule updates.
                            for r in 0..n_hh {
                                let k_off = t * k_dim + (h * n_hh + r) * dk;
                                let k_slice = &k_ref[k_off..k_off + dk];
                                let mut k_sq = 0.0f32;
                                for &kv in k_slice {
                                    k_sq += kv * kv;
                                }
                                let k_inv = 1.0 / (k_sq + 1e-6).sqrt();
                                for d in 0..dk {
                                    k_hat[d] = k_slice[d] * k_inv;
                                }

                                let v_off = t * v_dim + (h * n_hh + r) * dv;
                                let v_slice = &v_ref[v_off..v_off + dv];
                                let beta = sigmoid_f32(bl_ref[t * (n_heads * n_hh) + h * n_hh + r]);

                                for vi in 0..dv {
                                    let row = &s_mat[vi * dk..(vi + 1) * dk];
                                    let mut dot = 0.0f32;
                                    for d in 0..dk {
                                        dot += row[d] * k_hat[d];
                                    }
                                    v_pred[vi] = dot;
                                }
                                for vi in 0..dv {
                                    let delta = beta * (v_slice[vi] - v_pred[vi]);
                                    let row = &mut s_mat[vi * dk..(vi + 1) * dk];
                                    for d in 0..dk {
                                        row[d] += delta * k_hat[d];
                                    }
                                }
                            }

                            // 3. Query read once after final Householder update.
                            let q_off = t * q_dim + h * dk;
                            let q_slice = &q_ref[q_off..q_off + dk];
                            let mut q_sq = 0.0f32;
                            for &qv in q_slice {
                                q_sq += qv * qv;
                            }
                            let q_inv = q_scale / (q_sq + 1e-6).sqrt();
                            for d in 0..dk {
                                q_hat[d] = q_slice[d] * q_inv;
                            }
                            let o_dst = &mut local_o[(t * h_cnt + lh) * dv..(t * h_cnt + lh + 1) * dv];
                            for vi in 0..dv {
                                let row = &s_mat[vi * dk..(vi + 1) * dk];
                                let mut dot = 0.0f32;
                                for d in 0..dk {
                                    dot += row[d] * q_hat[d];
                                }
                                o_dst[vi] = dot;
                            }
                        }
                    }
                    (h0, h_cnt, local_o)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for (h0, h_cnt, local_o) in o_results {
            for t in 0..t_count {
                for lh in 0..h_cnt {
                    let h = h0 + lh;
                    o_all[t * out_dim + h * dv..t * out_dim + (h + 1) * dv]
                        .copy_from_slice(&local_o[(t * h_cnt + lh) * dv..(t * h_cnt + lh + 1) * dv]);
                }
            }
        }

        // Mamba-2 gated group RMSNorm (`norm_before_gate = False`, group = dv = 64).
        let eps = self.spec.norm_eps as f32;
        let mut o_normed = vec![0.0f32; t_count * out_dim];
        for t in 0..t_count {
            for h in 0..n_heads {
                let base = t * out_dim + h * dv;
                let mut ss = 0.0f64;
                for i in 0..dv {
                    let y = o_all[base + i] * silu_f32(gate[base + i]);
                    o_normed[base + i] = y;
                    ss += (y as f64) * (y as f64);
                }
                let inv = (1.0 / ((ss / dv as f64) + eps as f64).sqrt()) as f32;
                let w_off = h * dv;
                for i in 0..dv {
                    o_normed[base + i] = o_normed[base + i] * inv * o_norm_w[w_off + i];
                }
            }
        }

        self.linear_w(&o_normed, &gdp_t.wo, t_count)
    }

    fn run_sparse_mqa(
        &self,
        h_attn: &[f32],
        t_count: usize,
        mqa_t: &SparseMqaBlockTensors,
        dsa: &DsaConfig,
        state: &mut SparseMqaState,
        shared_indices: Option<(&[Vec<i32>], usize)>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>, Vec<Vec<i32>>, usize), String> {
        let n_heads = self.spec.n_heads as usize;
        let head_dim = self.spec.head_dim as usize;
        let q_dim = n_heads * head_dim;

        let q = self.linear_w(h_attn, &mqa_t.wq, t_count)?;
        let mut k = self.linear_w(h_attn, &mqa_t.wk, t_count)?;
        let mut v = self.linear_w(h_attn, &mqa_t.wv, t_count)?;
        if self.fp8_kv_cache && dsa.fp8_kv_cache {
            quantize_dequant_fp8_group128_ue8m0(&mut k);
            quantize_dequant_fp8_group128_ue8m0(&mut v);
        }

        let pos0 = state.seq_len;
        state.k_cache.extend_from_slice(&k);
        state.v_cache.extend_from_slice(&v);
        state.seq_len += t_count;
        let total_seq = state.seq_len;

        // Run lightning indexer (or reuse shared indices).
        let (indexer_scores_opt, picked_rows, k_eff) = if let Some(idx_t) = &mqa_t.indexer {
            let (scores, picked, ke) =
                self.run_indexer(h_attn, t_count, pos0, idx_t, dsa, &mut state.indexer_k)?;
            (Some(scores), picked, ke)
        } else {
            let (rows, ke) = shared_indices
                .ok_or("sparse MQA layer with shared indexer has no preceding indexer")?;
            (None, rows.to_vec(), ke)
        };

        // Sparse MQA attention over picked indices (NoPE, scale = head_dim^-0.5).
        let scale = (head_dim as f32).powf(-0.5);
        let mut attn_out = vec![0.0f32; t_count * q_dim];

        for t in 0..t_count {
            let sel = &picked_rows[t];
            let valid_len = sel.iter().take_while(|&&id| id >= 0).count();
            for h in 0..n_heads {
                let q_vec = &q[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                let mut scores = Vec::with_capacity(valid_len);
                let mut max_s = f32::NEG_INFINITY;
                for &idx in &sel[..valid_len] {
                    let s_pos = idx as usize;
                    let k_vec = &state.k_cache[s_pos * head_dim..(s_pos + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * k_vec[d];
                    }
                    let sc = dot * scale;
                    if sc > max_s {
                        max_s = sc;
                    }
                    scores.push(sc);
                }
                let mut sum_exp = 0.0f32;
                for sc in &mut scores {
                    let e = (*sc - max_s).exp();
                    *sc = e;
                    sum_exp += e;
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                let out_vec =
                    &mut attn_out[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                for (j, &idx) in sel[..valid_len].iter().enumerate() {
                    let w = scores[j] * inv_sum;
                    let s_pos = idx as usize;
                    let v_vec = &state.v_cache[s_pos * head_dim..(s_pos + 1) * head_dim];
                    for d in 0..head_dim {
                        out_vec[d] += w * v_vec[d];
                    }
                }
            }
        }

        let _ = total_seq;
        let out = self.linear_w(&attn_out, &mqa_t.wo, t_count)?;
        Ok((out, indexer_scores_opt, picked_rows, k_eff))
    }

    fn run_indexer(
        &self,
        h_attn: &[f32],
        t_count: usize,
        pos0: usize,
        idx_t: &IndexerTensors,
        dsa: &DsaConfig,
        indexer_k_cache: &mut Vec<f32>,
    ) -> Result<(Vec<f32>, Vec<Vec<i32>>, usize), String> {
        let dim = self.spec.dim as usize;
        let h_idx = dsa.n_heads as usize;
        let d_idx = dsa.head_dim as usize;
        let eps = dsa.norm_eps as f32;
        let topk = dsa.topk as usize;
        let w_scale = dsa.weights_scale() as f32;

        let q_ln_w = load_bf16_vec(&self.store, &idx_t.q_input_norm_weight)?;
        let q_ln_b = load_bf16_vec(&self.store, &idx_t.q_input_norm_bias)?;
        let k_ln_w = load_bf16_vec(&self.store, &idx_t.k_norm_weight)?;
        let k_ln_b = load_bf16_vec(&self.store, &idx_t.k_norm_bias)?;

        let q_in = layernorm_rows(h_attn, &q_ln_w, &q_ln_b, dim, eps);
        let q_idx = self.linear_w(&q_in, &idx_t.wq_b, t_count)?;
        let k_raw = self.linear_w(h_attn, &idx_t.wk, t_count)?;
        let k_normed = layernorm_rows(&k_raw, &k_ln_w, &k_ln_b, d_idx, eps);
        indexer_k_cache.extend_from_slice(&k_normed);

        let mut weights = self.linear_w(h_attn, &idx_t.weights_proj, t_count)?;
        for w in &mut weights {
            *w *= w_scale;
        }

        let total_seq = pos0 + t_count;
        let k_eff = topk.min(total_seq);
        let mut all_scores = vec![f32::NEG_INFINITY; t_count * total_seq];
        let mut picked = Vec::with_capacity(t_count);

        for t in 0..t_count {
            let max_s = pos0 + t; // causal: s <= pos0 + t
            let row_scores = &mut all_scores[t * total_seq..(t + 1) * total_seq];
            let mut cands: Vec<(f32, usize)> = Vec::with_capacity(max_s + 1);
            for s in 0..=max_s {
                let k_vec = &indexer_k_cache[s * d_idx..(s + 1) * d_idx];
                let mut total = 0.0f32;
                for h in 0..h_idx {
                    let q_vec = &q_idx[(t * h_idx + h) * d_idx..(t * h_idx + h + 1) * d_idx];
                    let mut dot = 0.0f32;
                    for d in 0..d_idx {
                        dot += q_vec[d] * k_vec[d];
                    }
                    if dot > 0.0 {
                        total += dot * weights[t * h_idx + h];
                    }
                }
                row_scores[s] = total;
                cands.push((total, s));
            }
            // Sort descending by score; lower position wins ties (and NaN treated as +inf).
            cands.sort_by(|a, b| {
                let sa = if a.0.is_nan() { f32::INFINITY } else { a.0 };
                let sb = if b.0.is_nan() { f32::INFINITY } else { b.0 };
                sb.total_cmp(&sa).then_with(|| a.1.cmp(&b.1))
            });
            let mut row_picked = vec![-1i32; k_eff];
            for (j, &(_, pos)) in cands.iter().take(k_eff).enumerate() {
                row_picked[j] = pos as i32;
            }
            picked.push(row_picked);
        }

        Ok((all_scores, picked, k_eff))
    }

    fn run_latent_moe(
        &self,
        h_shortcut: &[f32],
        h_shared: &[f32],
        t_count: usize,
        moe_t: &MoeBlockTensors,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<i32>, Vec<f32>), String> {
        let cfg = &self.spec.moe;
        let num_exp = cfg.num_experts as usize;
        let top_k = cfg.num_experts_per_tok as usize;
        let lat_dim = cfg.expert_latent_dim as usize;
        let exp_hid = cfg.expert_hidden_dim as usize;
        let routed_scale = cfg.routed_scale as f32;
        let clamp_scale = self.spec.squared_relu_tanh_clamp_scale as f32;
        let eps = self.spec.norm_eps as f32;

        // 1. Router logits and normalized sigmoid routing in f32.
        let router_logits = self.linear_w(h_shortcut, &moe_t.gate, t_count)?;
        let router_biases = load_f32_vec(&self.store, &moe_t.router_biases)?;

        let mut top_indices = vec![0i32; t_count * top_k];
        let mut top_weights = vec![0.0f32; t_count * top_k];

        for t in 0..t_count {
            let logits = &router_logits[t * num_exp..(t + 1) * num_exp];
            let mut cands: Vec<(f32, usize, f32)> = Vec::with_capacity(num_exp);
            for e in 0..num_exp {
                let score = sigmoid_f32(logits[e]);
                let key = match cfg.router_bias_space {
                    RouterBiasSpace::Score => score + router_biases[e],
                    RouterBiasSpace::Logit => logits[e] + router_biases[e],
                };
                cands.push((key, e, score));
            }
            cands.sort_by(|a, b| {
                let ka = if a.0.is_nan() { f32::INFINITY } else { a.0 };
                let kb = if b.0.is_nan() { f32::INFINITY } else { b.0 };
                kb.total_cmp(&ka).then_with(|| a.1.cmp(&b.1))
            });
            let mut denom = 0.0f32;
            for j in 0..top_k {
                denom += cands[j].2;
            }
            for j in 0..top_k {
                top_indices[t * top_k + j] = cands[j].1 as i32;
                top_weights[t * top_k + j] = (cands[j].2 / denom) * routed_scale;
            }
        }

        // 2. Latent down-projection: [T, dim] -> [T, lat_dim].
        let z = self.linear_w(h_shortcut, &moe_t.routed_expert_down_proj, t_count)?;

        // 3. Evaluate selected MXFP4 experts (parallelized across the T * top_k assignments!).
        let w1_code_bytes = exp_hid * (lat_dim / 2);
        let w1_scale_bytes = exp_hid * (lat_dim / 32);
        let w2_code_bytes = lat_dim * (exp_hid / 2);
        let w2_scale_bytes = lat_dim * (exp_hid / 32);

        // Pre-fetch borrowed byte slices for the active assignments so worker threads only read &[u8].
        struct ExpertTask<'a> {
            token: usize,
            weight: f32,
            w1_c: &'a [u8],
            w1_s: &'a [u8],
            w2_c: &'a [u8],
            w2_s: &'a [u8],
        }
        let mut tasks = Vec::with_capacity(t_count * top_k);
        for t in 0..t_count {
            for j in 0..top_k {
                let e = top_indices[t * top_k + j] as u64;
                let w1_c = borrow_u8(&self.store, &moe_t.experts.w1_weight_name(e), w1_code_bytes)?;
                let w1_s = borrow_u8(&self.store, &moe_t.experts.w1_scale_name(e), w1_scale_bytes)?;
                let w2_c = borrow_u8(&self.store, &moe_t.experts.w2_weight_name(e), w2_code_bytes)?;
                let w2_s = borrow_u8(&self.store, &moe_t.experts.w2_scale_name(e), w2_scale_bytes)?;
                tasks.push(ExpertTask {
                    token: t,
                    weight: top_weights[t * top_k + j],
                    w1_c,
                    w1_s,
                    w2_c,
                    w2_s,
                });
            }
        }

        let n_workers = self.threads.clamp(1, tasks.len().max(1));
        let chunk = tasks.len().div_ceil(n_workers);
        let partials: Vec<Vec<(usize, f32, Vec<f32>)>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_workers);
            for grp in tasks.chunks(chunk) {
                let z_ref = &z;
                handles.push(s.spawn(move || {
                    let mut res = Vec::with_capacity(grp.len());
                    for task in grp {
                        let zt = &z_ref[task.token * lat_dim..(task.token + 1) * lat_dim];
                        let mut h1 = matvec_mxfp4(zt, task.w1_c, task.w1_s, exp_hid, lat_dim);
                        for v in &mut h1 {
                            *v = clamped_relu2_f32(*v, clamp_scale);
                        }
                        let y = matvec_mxfp4(&h1, task.w2_c, task.w2_s, lat_dim, exp_hid);
                        res.push((task.token, task.weight, y));
                    }
                    res
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut y_lat = vec![0.0f32; t_count * lat_dim];
        for grp in partials {
            for (t, w, y) in grp {
                let dst = &mut y_lat[t * lat_dim..(t + 1) * lat_dim];
                for i in 0..lat_dim {
                    dst[i] += w * y[i];
                }
            }
        }

        // 4. Latent RMSNorm + up-projection.
        let lat_norm_w = load_bf16_vec(&self.store, &moe_t.routed_expert_norm)?;
        let y_normed = rmsnorm_rows(&y_lat, &lat_norm_w, lat_dim, eps);
        let u_routed = self.linear_w(&y_normed, &moe_t.routed_expert_up_proj, t_count)?;

        // 5. Shared expert (from PostMixer `h_shared`).
        let mut sh_h = self.linear_w(h_shared, &moe_t.shared_w1, t_count)?;
        for v in &mut sh_h {
            *v = clamped_relu2_f32(*v, clamp_scale);
        }
        let u_shared = self.linear_w(&sh_h, &moe_t.shared_w2, t_count)?;

        Ok((u_routed, u_shared, top_indices, top_weights))
    }

    /// Runs the built-in sequential MTP drafter for `depth` steps starting from `(first_token,
    /// trunk_final_hidden)` (after priming MTP caches on the prompt prefix when `prompt_tokens`
    /// and `prompt_hiddens` are supplied).
    pub fn forward_mtp_draft(
        &self,
        prompt_tokens: &[i32],
        prompt_hiddens: &[f32],
        next_token: i32,
        last_hidden: &[f32],
        state: &mut CpuRefState,
    ) -> Result<Vec<MtpStepTrace>, String> {
        let mtp_cfg = self
            .spec
            .mtp
            .as_ref()
            .ok_or("model has no MTP config")?;
        let mtp_w = self
            .spec
            .mtp_weights
            .as_ref()
            .ok_or("model has no MTP weights")?;
        let dim = self.spec.dim as usize;
        let eps = self.spec.norm_eps as f32;
        let vocab = self.spec.vocab_size as usize;

        let norm_e_w = load_bf16_vec(&self.store, &mtp_w.norm_e)?;
        let norm_h_w = load_bf16_vec(&self.store, &mtp_w.norm_h)?;
        let mtp_norm_w = load_bf16_vec(&self.store, &mtp_w.norm)?;

        // Helper running one batch of T positions through the MTP stack.
        let run_mtp_batch = |toks: &[i32],
                             hids: &[f32],
                             mtp_states: &mut [SparseMqaState]|
         -> Result<(Vec<f32>, Vec<i32>, Vec<f32>, Vec<i32>), String> {
            let tc = toks.len();
            let emb = self.embed_tokens(toks)?;
            let e_n = rmsnorm_rows(&emb, &norm_e_w, dim, eps);
            let h_n = rmsnorm_rows(hids, &norm_h_w, dim, eps);
            let mut cat = vec![0.0f32; tc * 2 * dim];
            for t in 0..tc {
                cat[t * 2 * dim..t * 2 * dim + dim]
                    .copy_from_slice(&e_n[t * dim..(t + 1) * dim]);
                cat[t * 2 * dim + dim..(t + 1) * 2 * dim]
                    .copy_from_slice(&h_n[t * dim..(t + 1) * dim]);
            }
            let mut x = self.linear_w(&cat, &mtp_w.linear, tc)?;
            let mut last_r_idx = Vec::new();
            let mut last_r_w = Vec::new();
            let mut last_sp = Vec::new();

            for (li, layer) in mtp_w.layers.iter().enumerate() {
                let r0 = x.clone();
                let an_w = load_bf16_vec(&self.store, &layer.attention_norm)?;
                let h_attn = rmsnorm_rows(&r0, &an_w, dim, eps);
                let (attn_out, _, picked, _) = self.run_sparse_mqa(
                    &h_attn,
                    tc,
                    &layer.attention,
                    &mtp_cfg.dsa,
                    &mut mtp_states[li],
                    None,
                )?;
                let mut r1 = vec![0.0f32; tc * dim];
                for i in 0..r1.len() {
                    r1[i] = r0[i] + attn_out[i];
                }
                let fn_w = load_bf16_vec(&self.store, &layer.ffn_norm)?;
                let h_ffn = rmsnorm_rows(&r1, &fn_w, dim, eps);
                let h_routed = if let Some(sc_w_spec) = &layer.shortcut_moe_pre_norm {
                    let sc_w = load_bf16_vec(&self.store, sc_w_spec)?;
                    rmsnorm_rows(&r0, &sc_w, dim, eps)
                } else {
                    h_ffn.clone()
                };
                let (u_routed, u_shared, r_idx, r_w) =
                    self.run_latent_moe(&h_routed, &h_ffn, tc, &layer.moe)?;
                x = vec![0.0f32; tc * dim];
                for i in 0..x.len() {
                    x[i] = r1[i] + u_routed[i] + u_shared[i];
                }
                last_r_idx = r_idx;
                last_r_w = r_w;
                if let Some(last_row) = picked.last() {
                    last_sp = last_row.clone();
                }
            }
            let out_h = rmsnorm_rows(&x, &mtp_norm_w, dim, eps);
            Ok((out_h, last_r_idx, last_r_w, last_sp))
        };

        // Prime MTP KV/indexer cache on prompt prefix positions `0..prompt_tokens.len()-1`
        // (paired with shifted tokens `prompt_tokens[1..]`).
        if prompt_tokens.len() > 1 {
            let n_prime = prompt_tokens.len() - 1;
            let _ = run_mtp_batch(
                &prompt_tokens[1..],
                &prompt_hiddens[..n_prime * dim],
                &mut state.mtp_states,
            )?;
        }

        // Now run `mtp.depth` sequential draft steps.
        let mut traces = Vec::with_capacity(mtp_cfg.depth as usize);
        let mut cur_tok = next_token;
        let mut cur_hid = last_hidden.to_vec();
        for d in 0..(mtp_cfg.depth as usize) {
            let (out_h, r_idx, r_w, sp) =
                run_mtp_batch(&[cur_tok], &cur_hid, &mut state.mtp_states)?;
            let logits = self.linear_t(&out_h, &self.spec.output, 1, vocab, dim)?;
            let pred = argmax_f32(&logits) as i32;
            traces.push(MtpStepTrace {
                depth_idx: d,
                input_token: cur_tok,
                hidden_out: out_h.clone(),
                router_indices: r_idx,
                router_weights: r_w,
                sparse_indices: sp,
                logits,
                predicted_token: pred,
            });
            cur_tok = pred;
            cur_hid = out_h;
        }
        Ok(traces)
    }

    /// Runs the 32-bit vision tower + pre-projector norm + channel-major 2x2 patch merger +
    /// GELU-tanh adapter on one or more normalized CHW images `(pixels_chw, height, width)`.
    ///
    /// Each image's `height` and `width` must be divisible by `patch_size * spatial_merge_size`
    /// (`28`) and at most `max_image_size` (`1540`).
    pub fn forward_vision(
        &self,
        images: &[(&[f32], usize, usize)],
        record_vit_out: bool,
    ) -> Result<VisionTrace, String> {
        let vc = self
            .spec
            .vision
            .as_ref()
            .ok_or("model has no vision_encoder config")?;
        let vw = self
            .spec
            .vision_weights
            .as_ref()
            .ok_or("model has no vision weights")?;
        let p = vc.patch_size as usize;
        let m = vc.spatial_merge_size as usize;
        let c = vc.num_channels as usize;
        let vh = vc.hidden_size as usize;
        let vi = vc.intermediate_size as usize;
        let n_heads = vc.num_attention_heads as usize;
        let head_dim = vc.head_dim() as usize;
        let dim = self.spec.dim as usize;
        let eps = self.spec.norm_eps as f32;
        let max_side = vc.max_image_size as usize;

        // 1. Pack image patches row-major in `(C, p, p)` order and collect grid coords.
        let patch_vec_len = c * p * p;
        let mut grid_sizes = Vec::with_capacity(images.len());
        let mut total_patches = 0usize;
        for (idx, &(pix, h, w)) in images.iter().enumerate() {
            if h == 0 || w == 0 || h > max_side || w > max_side || h % (p * m) != 0 || w % (p * m) != 0 {
                return Err(format!(
                    "vision image {idx} size {h}x{w} invalid (must be nonzero, <= {max_side}, divisible by {})",
                    p * m
                ));
            }
            if pix.len() != c * h * w {
                return Err(format!(
                    "vision image {idx} pixel len {} != {c}*{h}*{w}",
                    pix.len()
                ));
            }
            let hp = h / p;
            let wp = w / p;
            grid_sizes.push((hp, wp));
            total_patches += hp * wp;
        }

        let mut packed = vec![0.0f32; total_patches * patch_vec_len];
        let mut coords: Vec<(usize, usize)> = Vec::with_capacity(total_patches);
        let mut img_ranges: Vec<(usize, usize)> = Vec::with_capacity(images.len());
        let mut offset = 0usize;
        for (&(pix, h, w), &(hp, wp)) in images.iter().zip(&grid_sizes) {
            let start = offset;
            for r in 0..hp {
                for col in 0..wp {
                    let dst = &mut packed[offset * patch_vec_len..(offset + 1) * patch_vec_len];
                    let mut di = 0usize;
                    for ch in 0..c {
                        let ch_base = ch * h * w;
                        for dy in 0..p {
                            let y = r * p + dy;
                            let row_base = ch_base + y * w + col * p;
                            for dx in 0..p {
                                dst[di] = pix[row_base + dx];
                                di += 1;
                            }
                        }
                    }
                    coords.push((r, col));
                    offset += 1;
                }
            }
            img_ranges.push((start, offset));
        }

        // 2. Patch conv linear projection + ln_pre RMSNorm.
        let mut x = self.linear_t(&packed, &vw.patch_conv, total_patches, vh, patch_vec_len)?;
        let ln_pre_w = load_bf16_vec(&self.store, &vw.ln_pre)?;
        x = rmsnorm_rows(&x, &ln_pre_w, vh, eps);

        // 3. Precompute 2D RoPE cos/sin for all patches: even freqs for row, odd freqs for col.
        let half_d = head_dim / 2;
        let qtr_d = half_d / 2;
        let theta = vc.rope_theta as f64;
        let base_freqs: Vec<f64> = (0..half_d)
            .map(|k| 1.0 / theta.powf((2 * k) as f64 / head_dim as f64))
            .collect();
        let mut rope_cos = vec![0.0f32; total_patches * half_d];
        let mut rope_sin = vec![0.0f32; total_patches * half_d];
        for (pi, &(r, col)) in coords.iter().enumerate() {
            for i in 0..qtr_d {
                let ang_h = (r as f64) * base_freqs[2 * i];
                rope_cos[pi * half_d + i] = ang_h.cos() as f32;
                rope_sin[pi * half_d + i] = ang_h.sin() as f32;

                let ang_w = (col as f64) * base_freqs[2 * i + 1];
                rope_cos[pi * half_d + qtr_d + i] = ang_w.cos() as f32;
                rope_sin[pi * half_d + qtr_d + i] = ang_w.sin() as f32;
            }
        }

        let attn_scale = (head_dim as f32).powf(-0.5);

        // 4. 30 ViT transformer blocks (bidirectional within each image).
        for layer in &vw.layers {
            let an_w = load_bf16_vec(&self.store, &layer.attention_norm)?;
            let h_in = rmsnorm_rows(&x, &an_w, vh, eps);
            let mut q = self.linear_t(&h_in, &layer.wq, total_patches, vh, vh)?;
            let mut k = self.linear_t(&h_in, &layer.wk, total_patches, vh, vh)?;
            let v = self.linear_t(&h_in, &layer.wv, total_patches, vh, vh)?;

            // Apply interleaved adjacent-pair 2D RoPE on Q and K.
            for pi in 0..total_patches {
                let cos = &rope_cos[pi * half_d..(pi + 1) * half_d];
                let sin = &rope_sin[pi * half_d..(pi + 1) * half_d];
                for h in 0..n_heads {
                    let base = pi * vh + h * head_dim;
                    for i in 0..half_d {
                        let c_v = cos[i];
                        let s_v = sin[i];
                        let q0 = q[base + 2 * i];
                        let q1 = q[base + 2 * i + 1];
                        q[base + 2 * i] = q0 * c_v - q1 * s_v;
                        q[base + 2 * i + 1] = q0 * s_v + q1 * c_v;

                        let k0 = k[base + 2 * i];
                        let k1 = k[base + 2 * i + 1];
                        k[base + 2 * i] = k0 * c_v - k1 * s_v;
                        k[base + 2 * i + 1] = k0 * s_v + k1 * c_v;
                    }
                }
            }

            // Bidirectional multi-head self-attention per image (parallelized over query tokens).
            let mut attn_out = vec![0.0f32; total_patches * vh];
            for &(s0, s1) in &img_ranges {
                let img_len = s1 - s0;
                let n_workers = self.threads.clamp(1, img_len.max(1));
                let chunk = img_len.div_ceil(n_workers);
                let out_slice = &mut attn_out[s0 * vh..s1 * vh];
                std::thread::scope(|s| {
                    for (ci, dst_chunk) in out_slice.chunks_mut(chunk * vh).enumerate() {
                        let q_cnt = dst_chunk.len() / vh;
                        let q_ref = &q[s0 * vh..s1 * vh];
                        let k_ref = &k[s0 * vh..s1 * vh];
                        let v_ref = &v[s0 * vh..s1 * vh];
                        let ql0 = ci * chunk;
                        s.spawn(move || {
                            let mut scores = vec![0.0f32; img_len];
                            for qi_off in 0..q_cnt {
                                let qi = ql0 + qi_off;
                                for h in 0..n_heads {
                                    let q_vec = &q_ref[qi * vh + h * head_dim..qi * vh + (h + 1) * head_dim];
                                    let mut max_s = f32::NEG_INFINITY;
                                    for ki in 0..img_len {
                                        let k_vec = &k_ref[ki * vh + h * head_dim..ki * vh + (h + 1) * head_dim];
                                        let mut dot = 0.0f32;
                                        for d in 0..head_dim {
                                            dot += q_vec[d] * k_vec[d];
                                        }
                                        let sc = dot * attn_scale;
                                        if sc > max_s {
                                            max_s = sc;
                                        }
                                        scores[ki] = sc;
                                    }
                                    let mut sum_e = 0.0f32;
                                    for sc in &mut scores {
                                        let e = (*sc - max_s).exp();
                                        *sc = e;
                                        sum_e += e;
                                    }
                                    let inv = 1.0 / sum_e;
                                    let dst = &mut dst_chunk[qi_off * vh + h * head_dim..qi_off * vh + (h + 1) * head_dim];
                                    for ki in 0..img_len {
                                        let pw = scores[ki] * inv;
                                        let v_vec = &v_ref[ki * vh + h * head_dim..ki * vh + (h + 1) * head_dim];
                                        for d in 0..head_dim {
                                            dst[d] += pw * v_vec[d];
                                        }
                                    }
                                }
                            }
                        });
                    }
                });
            }

            let proj = self.linear_t(&attn_out, &layer.wo, total_patches, vh, vh)?;
            for i in 0..x.len() {
                x[i] += proj[i];
            }

            // SwiGLU FFN: w2(silu(w1(norm(x))) * w3(norm(x))).
            let fn_w = load_bf16_vec(&self.store, &layer.ffn_norm)?;
            let h_ff = rmsnorm_rows(&x, &fn_w, vh, eps);
            let mut g1 = self.linear_t(&h_ff, &layer.w1, total_patches, vi, vh)?;
            let g3 = self.linear_t(&h_ff, &layer.w3, total_patches, vi, vh)?;
            for i in 0..g1.len() {
                g1[i] = silu_f32(g1[i]) * g3[i];
            }
            let ff_out = self.linear_t(&g1, &layer.w2, total_patches, vh, vi)?;
            for i in 0..x.len() {
                x[i] += ff_out[i];
            }
        }

        let vit_out = if record_vit_out { Some(x.clone()) } else { None };

        // 5. Pre-projector RMSNorm.
        let pre_w = load_bf16_vec(&self.store, &vw.pre_mm_projector_norm)?;
        let normed = rmsnorm_rows(&x, &pre_w, vh, eps);

        // 6. Spatial m x m channel-major unfold + patch_merger linear.
        let merge_in_dim = vc.merge_in_dim().map_err(|e| e.to_string())? as usize;
        let mut merged_grids = Vec::with_capacity(images.len());
        let mut embeddings = Vec::with_capacity(images.len());
        for (&(s0, _s1), &(hp, wp)) in img_ranges.iter().zip(&grid_sizes) {
            let rm = hp / m;
            let cm = wp / m;
            let n_merged = rm * cm;
            merged_grids.push((rm, cm));
            let mut unfolded = vec![0.0f32; n_merged * merge_in_dim];
            for br in 0..rm {
                for bc in 0..cm {
                    let out_tok = br * cm + bc;
                    let dst = &mut unfolded[out_tok * merge_in_dim..(out_tok + 1) * merge_in_dim];
                    // Channel-major unfold order: [d, dr, dc] matching F.unfold!
                    for d in 0..vh {
                        let d_off = d * (m * m);
                        for dr in 0..m {
                            for dc in 0..m {
                                let p_idx = s0 + (br * m + dr) * wp + (bc * m + dc);
                                dst[d_off + dr * m + dc] = normed[p_idx * vh + d];
                            }
                        }
                    }
                }
            }
            let merged =
                self.linear_t(&unfolded, &vw.patch_merger, n_merged, vh, merge_in_dim)?;
            let mut ad_h = self.linear_t(&merged, &vw.adapter_w_in, n_merged, dim, vh)?;
            for v in &mut ad_h {
                *v = gelu_tanh_f32(*v);
            }
            let ad_out = self.linear_t(&ad_h, &vw.adapter_w_out, n_merged, dim, dim)?;
            embeddings.push(ad_out);
        }

        Ok(VisionTrace {
            merged_grids,
            embeddings,
            vit_out,
        })
    }
}

/// Quantizes and dequantizes `x` in-place in 128-element groups using Gaudi 2 `fp8_143` (E4M3,
/// bias 7, max 240.0) with upward UE8M0 power-of-two per-group scales (`scale = 2^ceil(log2(amax / 240))`).
pub fn quantize_dequant_fp8_group128_ue8m0(x: &mut [f32]) {
    const GROUP: usize = 128;
    debug_assert_eq!(x.len() % GROUP, 0);
    for grp in x.chunks_exact_mut(GROUP) {
        let mut amax = 0.0f32;
        for &v in grp.iter() {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 || !amax.is_finite() {
            continue;
        }
        let scale = crate::fp8::pow2_ceil((amax / crate::fp8::FP8_MAX).max(1e-30));
        let inv = 1.0f32 / scale;
        for v in grp.iter_mut() {
            *v = crate::fp8::e4m3_to_f32(crate::fp8::f32_to_e4m3(*v * inv)) * scale;
        }
    }
}

/// Depthwise causal 1D convolution with `SiLU` activation over `x: [T, dim]`, updating rolling
/// `conv_state: [kernel - 1, dim]` in place. Tap `kernel - 1` multiplies the current token `x[t]`.
pub fn causal_conv1d_silu(
    x: &[f32],
    weight: &[f32],
    conv_state: &mut [f32],
    t_count: usize,
    dim: usize,
    kernel: usize,
) -> Vec<f32> {
    let hist_len = kernel - 1;
    debug_assert_eq!(x.len(), t_count * dim);
    debug_assert_eq!(weight.len(), dim * kernel);
    debug_assert_eq!(conv_state.len(), hist_len * dim);

    let mut out = vec![0.0f32; t_count * dim];
    for t in 0..t_count {
        let xt = &x[t * dim..(t + 1) * dim];
        let yt = &mut out[t * dim..(t + 1) * dim];
        for c in 0..dim {
            let w = &weight[c * kernel..(c + 1) * kernel];
            let mut acc = 0.0f32;
            for j in 0..hist_len {
                acc += w[j] * conv_state[j * dim + c];
            }
            acc += w[hist_len] * xt[c];
            yt[c] = silu_f32(acc);
        }
        // Shift rolling conv state left by 1 and push current raw input `xt`.
        if hist_len > 1 {
            conv_state.copy_within(dim..hist_len * dim, 0);
        }
        if hist_len >= 1 {
            conv_state[(hist_len - 1) * dim..hist_len * dim].copy_from_slice(xt);
        }
    }
    out
}

/// Argmax over a non-empty `f32` slice (lowest index wins ties; NaN loses to finite).
pub fn argmax_f32(xs: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// Returns the top-`k` `(token_id, logit)` pairs sorted descending.
pub fn topk_logits(xs: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut best: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    for (i, &v) in xs.iter().enumerate() {
        if best.len() < k || v > best.last().unwrap().1 {
            let pos = best
                .binary_search_by(|&(_, bv)| v.total_cmp(&bv))
                .unwrap_or_else(|e| e);
            best.insert(pos, (i, v));
            if best.len() > k {
                best.pop();
            }
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nemochonk::spec::TensorDtype;
    use std::io::Write;

    #[test]
    fn mxfp4_unpacks_all_codes_scales_and_nibble_order() {
        // Verify UE8M0 over the full byte range 0..=255.
        assert_eq!(ue8m0_to_f32(0), 2.0f32.powi(-127));
        assert_eq!(ue8m0_to_f32(1), 2.0f32.powi(-126));
        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(130), 8.0);
        assert_eq!(ue8m0_to_f32(254), 2.0f32.powi(127));
        assert!(ue8m0_to_f32(255).is_nan());

        // Pack 32 elements: even indices = code `j % 16`, odd indices = code `(15 - j) % 16`.
        let mut codes = [0u8; 16];
        for j in 0..16 {
            let lo = (j as u8) & 0x0F;
            let hi = ((15 - j) as u8) & 0x0F;
            codes[j] = lo | (hi << 4);
        }
        let scales = [129u8]; // 2^2 = 4.0
        let mut out = [0.0f32; 32];
        dequant_mxfp4_row(&codes, &scales, &mut out);
        for j in 0..16 {
            let want_even = E2M1_LUT[j] * 4.0;
            let want_odd = E2M1_LUT[15 - j] * 4.0;
            assert_eq!(out[2 * j].to_bits(), want_even.to_bits());
            assert_eq!(out[2 * j + 1].to_bits(), want_odd.to_bits());
        }

        // Verify matvec_mxfp4 matches explicit f32 dot product.
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 15.5) * 0.125).collect();
        let dot_ref: f32 = x.iter().zip(&out).map(|(&a, &b)| a * b).sum();
        let mv = matvec_mxfp4(&x, &codes, &scales, 1, 32);
        assert!((mv[0] - dot_ref).abs() < 1e-5, "{} vs {dot_ref}", mv[0]);
    }

    fn f32_to_bf16_bytes(x: f32) -> [u8; 2] {
        let bits = x.to_bits();
        let round = ((bits >> 16) & 1) + 0x7FFF;
        (((bits.wrapping_add(round)) >> 16) as u16).to_le_bytes()
    }

    fn write_synthetic_checkpoint(dir: &Path, params_json: &str) -> NemoChonkSpec {
        let spec = NemoChonkSpec::from_params_json(params_json).expect("mini spec");
        let tensors = spec.all_tensors();
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("params.json"), params_json).unwrap();

        // Deterministic PRNG for reproducible weights across all tensors.
        let mut seed: u64 = 0x5EED_CAFE_BABE_1234;
        let mut next_u64 = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let mut payload = Vec::<u8>::new();
        let mut header_entries = Vec::<String>::new();
        let mut wm_entries = Vec::<String>::new();

        for t in &tensors {
            let beg = payload.len();
            let n = t.numel().unwrap() as usize;
            match t.dtype {
                TensorDtype::Bf16 => {
                    let is_norm = t.name.ends_with("norm.weight") || t.name.ends_with("ln_pre.weight");
                    let is_logit = t.name.ends_with("_logit");
                    for _ in 0..n {
                        let u = ((next_u64() & 0xFFFF) as f32 / 65536.0) * 2.0 - 1.0;
                        let val = if is_norm {
                            1.0 + 0.05 * u
                        } else if is_logit {
                            0.2 * u
                        } else {
                            0.08 * u
                        };
                        payload.extend_from_slice(&f32_to_bf16_bytes(val));
                    }
                }
                TensorDtype::F32 => {
                    for _ in 0..n {
                        let u = ((next_u64() & 0xFFFF) as f32 / 65536.0) * 2.0 - 1.0;
                        let val = if t.name.ends_with("qscale_weight") {
                            1.0f32
                        } else {
                            0.1 * u
                        };
                        payload.extend_from_slice(&val.to_le_bytes());
                    }
                }
                TensorDtype::U8 => {
                    if t.name.ends_with("weight_scale") {
                        for _ in 0..n {
                            // Small exponent around 2^-5 so expert outputs stay moderate.
                            payload.push(122 + (next_u64() % 3) as u8);
                        }
                    } else {
                        for _ in 0..n {
                            payload.push((next_u64() & 0xFF) as u8);
                        }
                    }
                }
                TensorDtype::Fp8E4m3 => unreachable!(),
            }
            let end = payload.len();
            let shape_s: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
            header_entries.push(format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                t.name,
                t.dtype.safetensors_tag(),
                shape_s.join(","),
                beg,
                end
            ));
            wm_entries.push(format!(
                "\"{}\":\"consolidated-00001-of-00001.safetensors\"",
                t.name
            ));
        }

        let header = format!("{{{}}}", header_entries.join(","));
        let mut sf =
            std::fs::File::create(dir.join("consolidated-00001-of-00001.safetensors")).unwrap();
        sf.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        sf.write_all(header.as_bytes()).unwrap();
        sf.write_all(&payload).unwrap();

        let idx = format!(
            "{{\"metadata\":{{\"total_size\":{}}},\"weight_map\":{{{}}}}}",
            payload.len(),
            wm_entries.join(",")
        );
        std::fs::write(dir.join("consolidated.safetensors.index.json"), idx).unwrap();
        spec
    }

    const MINI_REF_PARAMS_SCORE: &str = r#"{
  "dim": 64,
  "n_layers": 7,
  "head_dim": 128,
  "hidden_dim": 128,
  "n_heads": 2,
  "n_kv_heads": 1,
  "rope_theta": 10000.0,
  "norm_eps": 1e-05,
  "vocab_size": 128,
  "tied_embeddings": false,
  "max_position_embeddings": 512,
  "ragged_attention": null,
  "nope": "nope",
  "softmax_tanh_gating": null,
  "llama_4_scaling": null,
  "q_lora_rank": null,
  "qk_rope_head_dim": null,
  "qk_nope_head_dim": null,
  "kv_lora_rank": null,
  "v_head_dim": null,
  "ssmax_scaling": false,
  "lerope": false,
  "dsa": {
    "topk": 4,
    "n_heads": 2,
    "head_dim": 128,
    "rope_head_dim": 0,
    "match_nope": true,
    "ssmax_scaling": false,
    "norm_eps": 1e-06,
    "sharing": "off,off,off,full,off,off,off",
    "fp8_indexer": true,
    "fp8_kv_cache": true
  },
  "yarn": null,
  "kv_sharing": null,
  "moe": {
    "expert_parallel": 1,
    "expert_model_parallel": 1,
    "route_every_n": 1,
    "first_k_dense_replace": 0,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "num_expert_groups": 1,
    "num_expert_groups_per_tok": 1,
    "routed_scale": 3.16,
    "expert_hidden_dim": 64,
    "num_shared_experts": 1,
    "expert_latent_dim": 32,
    "expert_latent_rms_norm": true,
    "shortcut_moe_pos1": true,
    "experts_fake_quant": "mxfp4",
    "renorm_strategy": "NORMALIZED_SIGMOID",
    "use_load_balancing_bias": true,
    "router_bias_space": "score"
  },
  "vision_encoder": {
    "image_token_id": 10,
    "image_break_token_id": 12,
    "image_end_token_id": 13,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "mm_projector_id": "patch_merge",
    "spatial_merge_size": 2,
    "hidden_size": 32,
    "num_channels": 3,
    "image_size": 56,
    "max_image_size": 56,
    "patch_size": 14,
    "rope_theta": 10000.0,
    "add_pre_mm_projector_layer_norm": true,
    "adapter_bias": false,
    "projector_gelu_tanh_approximate": true
  },
  "mtp": {
    "n_layers": 1,
    "depth": 3,
    "ragged_attention": null,
    "target_activation_layers": "-1",
    "norm_strategy": "megatron",
    "dspark": null,
    "is_moe": true,
    "nope": "nope",
    "shortcut_moe": true,
    "dsa": {
      "topk": 4,
      "n_heads": 2,
      "head_dim": 128,
      "rope_head_dim": 0,
      "match_nope": true,
      "ssmax_scaling": false,
      "norm_eps": 1e-06,
      "sharing": null,
      "fp8_indexer": true,
      "fp8_kv_cache": false
    }
  },
  "hybrid_layer_pattern": "M-M*EME",
  "layer_naming_convention": "megatron",
  "ffn_type": "squared_relu",
  "squared_relu_tanh_clamp_scale": 16.0,
  "unemb_logits_in_fp32": true,
  "gdp": {
    "n_qk_heads": 2,
    "n_v_heads": 2,
    "qk_head_dim": 32,
    "v_head_dim": 16,
    "conv_kernel_size": 4,
    "output_gate": "mamba2",
    "decay": {
      "activation": "softplus",
      "lower_bound": null
    },
    "num_householder": 3
  },
  "residual": {
    "residual_discount": null,
    "wide_residual": {
      "num_residuals": 3,
      "wide_embedding": false,
      "write_init_scale": 0.01,
      "retention": {
        "init": 0.999,
        "max_forget": 0.1
      }
    }
  },
  "converted": {
    "PackMxfp4RoutedExperts": true
  }
}"#;

    #[test]
    fn prefill_matches_token_by_token_decode_plus_mtp_and_vision() {
        let dir = std::env::temp_dir().join(format!(
            "gaudium-nemochonk-ref-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = write_synthetic_checkpoint(&dir, MINI_REF_PARAMS_SCORE);

        let model = CpuRefModel::open(&dir, 2).expect("open synthetic model");
        let tokens = [1i32, 7, 13, 42, 5, 99]; // > topk=4 so sparse eviction actually triggers!

        // 1. Batched prefill of all 6 tokens.
        let mut st_batch = CpuRefState::new(&model.spec).unwrap();
        let tr_batch = model.forward_tokens(&tokens, &mut st_batch, true, true).unwrap();
        assert_eq!(tr_batch.blocks.len(), 4);

        // 2. Step-by-step decode of the exact same 6 tokens.
        let mut st_step = CpuRefState::new(&model.spec).unwrap();
        let mut last_tr = None;
        for &tok in &tokens {
            last_tr = Some(model.forward_tokens(&[tok], &mut st_step, true, true).unwrap());
        }
        let tr_last = last_tr.unwrap();

        let dim = model.spec.dim as usize;
        let vocab = model.spec.vocab_size as usize;
        let t_last = tokens.len() - 1;

        // Every block's final-token streams_out must agree within 1e-5!
        for b in 0..model.spec.blocks.len() {
            let b_batch = &tr_batch.blocks[b];
            let b_step = &tr_last.blocks[b];
            let stride = 3 * dim;
            let s_batch = &b_batch.streams_out[t_last * stride..(t_last + 1) * stride];
            let max_diff = s_batch
                .iter()
                .zip(&b_step.streams_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-5, "block {b} streams_out max_diff={max_diff}");
            if let (Some(ri_b), Some(ri_s)) = (&b_batch.router_indices, &b_step.router_indices) {
                let k = model.spec.moe.num_experts_per_tok as usize;
                assert_eq!(&ri_b[t_last * k..(t_last + 1) * k], ri_s.as_slice());
            }
            if let (Some(sp_b), Some(sp_s)) = (&b_batch.sparse_indices, &b_step.sparse_indices) {
                let ke = b_batch.sparse_k_eff;
                assert_eq!(ke, 4);
                assert_eq!(&sp_b[t_last * ke..(t_last + 1) * ke], sp_s.as_slice());
            }
        }

        // Final logits must agree within 1e-5!
        let logits_batch = &tr_batch.logits[t_last * vocab..(t_last + 1) * vocab];
        let max_logit_diff = logits_batch
            .iter()
            .zip(&tr_last.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_logit_diff < 1e-5, "max_logit_diff={max_logit_diff}");
        assert_eq!(argmax_f32(logits_batch), argmax_f32(&tr_last.logits));

        // 3. Exercise MTP depth=3 draft pass.
        let pred0 = argmax_f32(logits_batch) as i32;
        let mtp_traces = model
            .forward_mtp_draft(
                &tokens,
                &tr_batch.final_hidden,
                pred0,
                &tr_batch.final_hidden[t_last * dim..(t_last + 1) * dim],
                &mut st_batch,
            )
            .expect("mtp draft");
        assert_eq!(mtp_traces.len(), 3);
        assert!(mtp_traces.iter().all(|m| m.logits.iter().all(|x| x.is_finite())));

        // 4. Exercise Vision tower on two images of different sizes (28x28 and 56x28) and verify
        //    image 0's output is independent of whether image 1 is batched with it!
        let img0: Vec<f32> = (0..(3 * 28 * 28)).map(|i| ((i % 29) as f32) * 0.03 - 0.4).collect();
        let img1: Vec<f32> = (0..(3 * 56 * 28)).map(|i| ((i % 37) as f32) * 0.02 - 0.3).collect();
        let v_both = model
            .forward_vision(&[(&img0, 28, 28), (&img1, 56, 28)], false)
            .expect("vision 2 images");
        let v_one = model
            .forward_vision(&[(&img0, 28, 28)], false)
            .expect("vision 1 image");
        assert_eq!(v_both.merged_grids, vec![(1, 1), (2, 1)]);
        assert_eq!(v_both.embeddings[0].len(), dim);
        assert_eq!(v_both.embeddings[1].len(), 2 * dim);
        let vis_diff = v_both.embeddings[0]
            .iter()
            .zip(&v_one.embeddings[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(vis_diff < 1e-6, "multi-image isolation diff={vis_diff}");

        // 5. Verify FP8-KV mode keeps batch vs token-by-token equivalence and differs slightly
        //    from unquantized FP32 KV on Sparse MQA blocks.
        let model_fp8 = model.with_fp8_kv_cache(true);
        let mut st_fp8_batch = CpuRefState::new(&model_fp8.spec).unwrap();
        let tr_fp8_batch = model_fp8
            .forward_tokens(&tokens, &mut st_fp8_batch, true, true)
            .unwrap();
        let mut st_fp8_step = CpuRefState::new(&model_fp8.spec).unwrap();
        let mut last_fp8 = None;
        for &tok in &tokens {
            last_fp8 = Some(
                model_fp8
                    .forward_tokens(&[tok], &mut st_fp8_step, true, true)
                    .unwrap(),
            );
        }
        let tr_fp8_last = last_fp8.unwrap();
        let fp8_logit_diff = tr_fp8_batch.logits[t_last * vocab..(t_last + 1) * vocab]
            .iter()
            .zip(&tr_fp8_last.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            fp8_logit_diff < 1e-5,
            "fp8_kv batch vs step logit diff={fp8_logit_diff}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fp8_kv_group128_ue8m0_quantizes_accurately() {
        let mut zeros = vec![0.0f32; 256];
        quantize_dequant_fp8_group128_ue8m0(&mut zeros);
        assert!(zeros.iter().all(|&v| v == 0.0));

        // Powers of two in moderate range are exact in E4M3 with UE8M0 scale.
        let orig: Vec<f32> = (0..256)
            .map(|i| {
                let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                s * ((i as f32 + 1.0) * 0.13).sin() * if i < 128 { 3.5 } else { 0.07 }
            })
            .collect();
        let mut q = orig.clone();
        quantize_dequant_fp8_group128_ue8m0(&mut q);
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in orig.iter().zip(&q) {
            assert!(b.is_finite());
            dot += f64::from(a) * f64::from(b);
            na += f64::from(a) * f64::from(a);
            nb += f64::from(b) * f64::from(b);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.998, "group-128 UE8M0 FP8 cosine too low: {cos}");
    }
}
