//! CPU reference twin of the Qwen4 MoE text decoder: a plain, deterministic forward pass read
//! straight from the checkpoint, for unit tests and for numerical cross-checks of the card.
//!
//! The twin follows the model's reference definition step by step:
//!
//! 1. the token embedding, repeated over the `S = hc_count` residual streams (`[S * H]`);
//! 2. per decoder layer, when it has one, the per-layer n-gram embedding (PLE): key and value
//!    projections of the hashed n-gram rows, zero-centred RMSNorms per stream, a per-stream gate
//!    `sqrt(max(|g|, 1e-6)) * sign(g)` of `g = <key, query> / sqrt(H)`, the sigmoid-gated value,
//!    then a dilated causal depthwise convolution (dilation `ngram_size`) with `silu`, added to
//!    the streams;
//! 3. the attention hyper-connection: stream RMSNorm, `sigmoid(W_up silu(W_dn x / S))` mixing
//!    weights averaged over the streams into the sublayer input, and the injection
//!    `R + 2 sigmoid(W_inj x / S) * out` of the sublayer's output into every stream;
//! 4. the sequence mixer: a Gated DeltaNet (causal depthwise conv + `silu`, L2-normalised
//!    queries and keys, the gated delta rule, the gated RMSNorm, the output projection) or the
//!    gated attention with its QSA indexer (mean-compressed key blocks, ReLU-summed head scores,
//!    the top blocks within the token budget plus the unfinished tail);
//! 5. the MLP hyper-connection around the MoE block (softmax router, top-K, optional
//!    renormalisation, SwiGLU experts, the sigmoid-gated shared expert) or a dense MLP;
//! 6. the final stream mixer and the LM head.
//!
//! One code path serves prefill and decode: [`Qwen4RefTwin::forward`] takes any number of new
//! tokens and continues the sequence held by a [`Qwen4RefState`] (K/V and indexer caches, conv
//! and recurrent states, PLE n-gram context and conv history). Every per-token value is computed
//! by the same operations in the same order whatever the chunking, so a one-shot prefill, a
//! chunked prefill and token-by-token decode give bit-identical logits. A state is a plain value:
//! clone it to keep a rollback point.
//!
//! Arithmetic is F32 with F64 accumulation of dot products. [`RefOptions::bf16_activations`]
//! also rounds every activation the BF16 model stores to BF16 at the same points, for
//! comparisons with the card's BF16 graphs. RoPE positions are the token indices of the text
//! sequence. The QSA top-block order is the card's: higher score first, the lower block on a tie.
//! Checkpoint matrices must be BF16 or F32 (a block-FP8 checkpoint is refused).

use std::borrow::Cow;

use crate::core::qwen4::{qsa_partition, qsa_use_sparse};
use crate::engine::qwen4_ple::{PleContext, Qwen4Ple};
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::model_spec::{ModelSpec, Qwen4Spec};
use crate::safetensors::SafetensorsStore;

/// How the twin rounds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RefOptions {
    /// Round activations to BF16 where the BF16 model holds them (projection outputs, norms,
    /// gates, residual updates); off: everything stays F32.
    pub bf16_activations: bool,
}

/// A row-major `rows x cols` checkpoint matrix, BF16 or F32, read in place.
#[derive(Clone)]
struct Mat<'a> {
    data: Cow<'a, [u8]>,
    is_f32: bool,
    rows: usize,
    cols: usize,
}

impl<'a> Mat<'a> {
    #[cfg(test)]
    fn from_f32(rows: usize, cols: usize, v: &[f32]) -> Mat<'static> {
        assert_eq!(v.len(), rows * cols);
        Mat {
            data: Cow::Owned(v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            is_f32: true,
            rows,
            cols,
        }
    }

    fn dot(&self, r: usize, x: &[f32]) -> f32 {
        let mut acc = 0.0f64;
        if self.is_f32 {
            let row = &self.data[r * self.cols * 4..(r + 1) * self.cols * 4];
            for (c, &xv) in row.as_chunks::<4>().0.iter().zip(x) {
                acc += f32::from_le_bytes(*c) as f64 * xv as f64;
            }
        } else {
            let row = &self.data[r * self.cols * 2..(r + 1) * self.cols * 2];
            for (c, &xv) in row.as_chunks::<2>().0.iter().zip(x) {
                acc += bf16_to_f32(u16::from_le_bytes(*c)) as f64 * xv as f64;
            }
        }
        acc as f32
    }

    /// Rows `r0 .. r0 + n` times `x` (large products are spread over threads; every row is the
    /// same sequential dot product either way).
    fn matvec_rows(&self, r0: usize, n: usize, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert!(r0 + n <= self.rows);
        let mut out = vec![0.0f32; n];
        let threads = if n * self.cols >= 1 << 22 {
            std::thread::available_parallelism()
                .map(|t| t.get())
                .unwrap_or(1)
                .clamp(1, 16)
        } else {
            1
        };
        if threads <= 1 {
            for (i, o) in out.iter_mut().enumerate() {
                *o = self.dot(r0 + i, x);
            }
        } else {
            let per = n.div_ceil(threads);
            std::thread::scope(|sc| {
                for (ci, chunk) in out.chunks_mut(per).enumerate() {
                    sc.spawn(move || {
                        for (i, o) in chunk.iter_mut().enumerate() {
                            *o = self.dot(r0 + ci * per + i, x);
                        }
                    });
                }
            });
        }
        out
    }

    fn matvec(&self, x: &[f32]) -> Vec<f32> {
        self.matvec_rows(0, self.rows, x)
    }

    fn row(&self, r: usize) -> Vec<f32> {
        (0..self.cols)
            .map(|c| {
                let i = r * self.cols + c;
                if self.is_f32 {
                    f32::from_le_bytes(self.data[4 * i..4 * i + 4].try_into().unwrap())
                } else {
                    bf16_to_f32(u16::from_le_bytes([self.data[2 * i], self.data[2 * i + 1]]))
                }
            })
            .collect()
    }
}

/// Reads checkpoint tensors under the text prefix.
struct Loader<'a> {
    store: &'a SafetensorsStore,
    pfx: String,
}

impl<'a> Loader<'a> {
    fn has(&self, suffix: &str) -> bool {
        self.store.find(&format!("{}{suffix}", self.pfx)).is_some()
    }

    /// The tensor `full` (an absolute name) of shape `shape` as a matrix of `shape[..-1]` rows.
    fn mat_abs(&self, full: &str, shape: &[u64]) -> Result<Mat<'a>, String> {
        let t = self
            .store
            .get(full)
            .map_err(|e| format!("missing checkpoint tensor '{full}': {e}"))?;
        if t.shape != shape {
            return Err(format!(
                "'{full}' has shape {:?}, expected {shape:?}",
                t.shape
            ));
        }
        let is_f32 = match t.dtype.as_str() {
            "BF16" => false,
            "F32" => true,
            other => {
                return Err(format!(
                    "'{full}' has dtype {other}: the reference twin reads BF16 or F32 tensors"
                ))
            }
        };
        let cols = *shape.last().unwrap_or(&1) as usize;
        let rows = shape[..shape.len().saturating_sub(1)]
            .iter()
            .product::<u64>() as usize;
        let data = self
            .store
            .tensor_data(full)
            .map_err(|e| format!("read '{full}': {e}"))?;
        Ok(Mat {
            data,
            is_f32,
            rows,
            cols,
        })
    }

    fn mat(&self, suffix: &str, shape: &[u64]) -> Result<Mat<'a>, String> {
        self.mat_abs(&format!("{}{suffix}", self.pfx), shape)
    }

    /// Every element of tensor `suffix` (of shape `shape`) as `f32`, in storage order.
    fn vecf(&self, suffix: &str, shape: &[u64]) -> Result<Vec<f32>, String> {
        let m = self.mat(suffix, shape)?;
        let n = m.rows * m.cols;
        Ok((0..n)
            .map(|i| {
                if m.is_f32 {
                    f32::from_le_bytes(m.data[4 * i..4 * i + 4].try_into().unwrap())
                } else {
                    bf16_to_f32(u16::from_le_bytes([m.data[2 * i], m.data[2 * i + 1]]))
                }
            })
            .collect())
    }
}

/// A gated residual (hyper-connection) module.
struct HcW<'a> {
    norm: Vec<f32>,
    dn: Mat<'a>,
    up: Mat<'a>,
    /// `None`: the final mixer, which combines the streams without injecting.
    inj: Option<Mat<'a>>,
}

struct PleW<'a> {
    table: &'a Qwen4Ple,
    key: Mat<'a>,
    value: Mat<'a>,
    nk: Vec<f32>,
    nq: Vec<f32>,
    nc: Vec<f32>,
    /// `[RW, K]` taps per channel.
    conv: Vec<f32>,
}

struct GdnW<'a> {
    qkv: Mat<'a>,
    z: Mat<'a>,
    b: Mat<'a>,
    a: Mat<'a>,
    /// `[C, K]` taps per channel.
    conv: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    out: Mat<'a>,
}

struct IndexerW<'a> {
    qk: Mat<'a>,
    qn: Vec<f32>,
    kn: Vec<f32>,
}

struct AttnW<'a> {
    q: Mat<'a>,
    k: Mat<'a>,
    v: Mat<'a>,
    o: Mat<'a>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    /// `None`: a full-attention layer without an indexer attends densely.
    indexer: Option<IndexerW<'a>>,
}

enum Mixer<'a> {
    Gdn(GdnW<'a>),
    Attn(AttnW<'a>),
}

enum Experts<'a> {
    /// `gate_up_proj [NE, 2 EF, H]` (per expert its gate rows then its up rows) and
    /// `down_proj [NE, H, EF]`.
    Fused { gu: Mat<'a>, down: Mat<'a> },
    /// Per expert `(gate [EF, H], up [EF, H], down [H, EF])`.
    Split(Vec<(Mat<'a>, Mat<'a>, Mat<'a>)>),
}

enum Mlp<'a> {
    Dense {
        gate: Mat<'a>,
        up: Mat<'a>,
        down: Mat<'a>,
    },
    Moe {
        router: Mat<'a>,
        experts: Experts<'a>,
        /// `(gate, up, down, shared_expert_gate)`.
        shared: Option<(Mat<'a>, Mat<'a>, Mat<'a>, Mat<'a>)>,
    },
}

struct LayerW<'a> {
    ple: Option<PleW<'a>>,
    ahc: HcW<'a>,
    mixer: Mixer<'a>,
    mhc: HcW<'a>,
    mlp: Mlp<'a>,
}

/// Per-layer sequence state.
#[derive(Debug, Clone, PartialEq)]
enum MixState {
    Gdn {
        /// The last `K - 1` conv input rows `[K - 1, C]`, oldest first (zeros at the start).
        conv: Vec<f32>,
        /// Recurrent state `[HV, DK, DV]`.
        s: Vec<f32>,
    },
    Attn {
        /// Normalised, rotated keys and values `[T, NKV * DH]`.
        k: Vec<f32>,
        v: Vec<f32>,
        /// Raw indexer keys `[T, ID]` and the compressed block keys `[T / ratio, ID]`.
        ik: Vec<f32>,
        blocks: Vec<f32>,
    },
}

#[derive(Debug, Clone, PartialEq)]
struct LayerState {
    /// The PLE conv history: the last `(K - 1) * ngram_size` conv input rows `[., RW]`.
    ple_hist: Vec<f32>,
    mix: MixState,
}

/// The state of one sequence: what the twin has consumed so far.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4RefState {
    pos: usize,
    ple_ctx: Option<PleContext>,
    layers: Vec<LayerState>,
}

impl Qwen4RefState {
    /// Tokens consumed.
    pub fn pos(&self) -> usize {
        self.pos
    }
}

/// The reference twin of one checkpoint (module docs).
pub struct Qwen4RefTwin<'a> {
    spec: &'a ModelSpec,
    q4: &'a Qwen4Spec,
    opts: RefOptions,
    embed: Mat<'a>,
    lm: Mat<'a>,
    mixer: HcW<'a>,
    layers: Vec<LayerW<'a>>,
    inv_freq: Vec<f64>,
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn round_bf16(v: &mut [f32]) {
    for x in v {
        *x = bf16_to_f32(f32_to_bf16_rne(*x));
    }
}

/// Zero-centred RMSNorm over groups of `group` channels: `x / rms(x) * (1 + w)`.
fn group_rmsnorm(x: &[f32], w: &[f32], group: usize, eps: f64) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (g, (xs, os)) in x.chunks(group).zip(out.chunks_mut(group)).enumerate() {
        let ss: f64 = xs.iter().map(|&v| v as f64 * v as f64).sum();
        let inv = (1.0 / (ss / group as f64 + eps).sqrt()) as f32;
        for (c, (o, &v)) in os.iter_mut().zip(xs).enumerate() {
            *o = v * inv * (1.0 + w[g * group + c]);
        }
    }
    out
}

/// `x / sqrt(sum(x^2) + eps)`.
fn l2norm(x: &mut [f32], eps: f64) {
    let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    let inv = (1.0 / (ss + eps).sqrt()) as f32;
    for v in x {
        *v *= inv;
    }
}

fn dotf(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x as f64 * y as f64)
        .sum::<f64>() as f32
}

/// One token of the gated delta rule on one value head: decays the state `s [DK, DV]`, writes
/// `v` under key `k` with strength `beta`, and reads it with query `q`.
fn gdn_step(s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], beta: f32, decay: f32) -> Vec<f32> {
    let dv = v.len();
    for x in s.iter_mut() {
        *x *= decay;
    }
    let mut delta = vec![0.0f32; dv];
    for (j, d) in delta.iter_mut().enumerate() {
        let mut mem = 0.0f32;
        for (i, &ki) in k.iter().enumerate() {
            mem += s[i * dv + j] * ki;
        }
        *d = (v[j] - mem) * beta;
    }
    for (i, &ki) in k.iter().enumerate() {
        for (j, &d) in delta.iter().enumerate() {
            s[i * dv + j] += ki * d;
        }
    }
    let mut out = vec![0.0f32; dv];
    for (j, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (i, &qi) in q.iter().enumerate() {
            acc += s[i * dv + j] * qi;
        }
        *o = acc;
    }
    out
}

/// The `k` highest-scoring blocks, higher score first and the lower block on a tie, returned in
/// ascending block order.
pub(crate) fn qsa_top_blocks(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(k);
    idx.sort_unstable();
    idx
}

/// The key positions query position `p` attends to: every position up to `p` while the visible
/// prefix fits the budget (or its complete blocks do), else the top `budget / ratio` complete
/// blocks by `score(block)` plus the unfinished tail; ascending.
pub(crate) fn qsa_tokens(
    p: usize,
    budget: u64,
    ratio: u64,
    score: impl Fn(usize) -> f32,
) -> Vec<usize> {
    let valid = p as u64 + 1;
    if !qsa_use_sparse(valid, budget) {
        return (0..=p).collect();
    }
    let (complete, _tail) = qsa_partition(valid, ratio);
    let group_budget = qsa_partition(budget, ratio).0;
    if complete <= group_budget {
        return (0..=p).collect();
    }
    let scores: Vec<f32> = (0..complete as usize).map(score).collect();
    let g = ratio as usize;
    let mut out = Vec::with_capacity(group_budget as usize * g + g);
    for b in qsa_top_blocks(&scores, group_budget as usize) {
        out.extend(b * g..(b + 1) * g);
    }
    out.extend(complete as usize * g..=p);
    out
}

impl<'a> Qwen4RefTwin<'a> {
    /// The twin of `spec`'s checkpoint `store`. `ples` holds the n-gram tables of the PLE layers
    /// (matched by their PLE layer index); a PLE layer without its table is refused.
    pub fn new(
        spec: &'a ModelSpec,
        store: &'a SafetensorsStore,
        ples: &'a [Qwen4Ple],
        opts: RefOptions,
    ) -> Result<Self, String> {
        let q4 = spec
            .qwen4
            .as_ref()
            .ok_or("the reference twin needs a Qwen4 model spec")?;
        let ld = Loader {
            store,
            pfx: spec.text_prefix.clone(),
        };
        let h = spec.hidden;
        let s = q4.hc_count;
        let rw = crate::decisions::q4_hc_stream_dim(s, h)
            .ok_or_else(|| format!("Qwen4 HC stream dim overflow: hc_count={s}, hidden={h}"))?;
        let lr = q4.hc_lowrank;
        let v = spec.vocab;
        let embed = ld.mat("embed_tokens.weight", &[v, h])?;
        let lm = if store.find("lm_head.weight").is_some() {
            ld.mat_abs("lm_head.weight", &[v, h])?
        } else if spec.tie_word_embeddings {
            embed.clone()
        } else {
            return Err("the checkpoint has no lm_head.weight and its embeddings are not tied".into());
        };
        let hc = |m: &str, combine: bool| -> Result<HcW<'a>, String> {
            Ok(HcW {
                norm: ld.vecf(&format!("{m}hc_norm.weight"), &[rw])?,
                dn: ld.mat(&format!("{m}input_mix_weight_down.weight"), &[lr, rw])?,
                up: ld.mat(&format!("{m}input_mix_weight_up.weight"), &[rw, lr])?,
                inj: if combine {
                    Some(ld.mat(&format!("{m}block_inject_weight.weight"), &[s, rw])?)
                } else {
                    None
                },
            })
        };
        let mixer = hc("hyper_connection_mixer.", false)?;

        let mut layers = Vec::with_capacity(spec.n_layers as usize);
        for l in 0..spec.n_layers as usize {
            let lp = format!("layers.{l}.");
            let ple = match q4.ple_layer_ids.iter().position(|&id| {
                crate::core::qwen4::validate_q4_ple_layer_id(id, spec.n_layers) == Ok(l)
            }) {
                None => None,
                Some(pi) => {
                    let table = ples
                        .iter()
                        .find(|t| t.ple_layer_index() == pi as u64)
                        .ok_or_else(|| format!("layer {l} has a PLE module but no n-gram table"))?;
                    let pe = q4.ple_embed_dim;
                    if table.config().ple_embed_dim != pe {
                        return Err(format!(
                            "layer {l}: the n-gram table is {} wide, the model's PLE {pe}",
                            table.config().ple_embed_dim
                        ));
                    }
                    let k = q4.ple_conv_kernel_size;
                    Some(PleW {
                        table,
                        key: ld.mat(&format!("{lp}ple.key_proj.weight"), &[rw, pe])?,
                        value: ld.mat(&format!("{lp}ple.value_proj.weight"), &[h, pe])?,
                        nk: ld.vecf(&format!("{lp}ple.norm_key.weight"), &[rw])?,
                        nq: ld.vecf(&format!("{lp}ple.norm_query.weight"), &[rw])?,
                        nc: ld.vecf(&format!("{lp}ple.norm_conv.weight"), &[rw])?,
                        conv: ld.vecf(&format!("{lp}ple.conv1d.weight"), &[rw, 1, k])?,
                    })
                }
            };
            let mixer = if spec.is_full_attention_layer(l) {
                let (nh, nkv, dh) = (spec.n_heads, spec.n_kv_heads, spec.head_dim);
                let a = format!("{lp}self_attn.");
                let indexer = if ld.has(&format!("{a}indexer.index_qk_proj.weight")) {
                    let id = q4.indexer_head_dim;
                    let n = crate::core::qwen4::qsa_proj_dim(
                        q4.indexer_n_heads,
                        q4.indexer_kv_heads,
                        id,
                    )
                    .ok_or("QSA indexer projection width overflow")?;
                    Some(IndexerW {
                        qk: ld.mat(&format!("{a}indexer.index_qk_proj.weight"), &[n, h])?,
                        qn: ld.vecf(&format!("{a}indexer.q_layernorm.weight"), &[id])?,
                        kn: ld.vecf(&format!("{a}indexer.k_layernorm.weight"), &[id])?,
                    })
                } else {
                    None
                };
                Mixer::Attn(AttnW {
                    q: ld.mat(&format!("{a}q_proj.weight"), &[2 * nh * dh, h])?,
                    k: ld.mat(&format!("{a}k_proj.weight"), &[nkv * dh, h])?,
                    v: ld.mat(&format!("{a}v_proj.weight"), &[nkv * dh, h])?,
                    o: ld.mat(&format!("{a}o_proj.weight"), &[h, nh * dh])?,
                    qn: ld.vecf(&format!("{a}q_norm.weight"), &[dh])?,
                    kn: ld.vecf(&format!("{a}k_norm.weight"), &[dh])?,
                    indexer,
                })
            } else {
                let g = format!("{lp}linear_attn.");
                let (hv, dv) = (spec.gdn_v_heads, spec.gdn_v_dim);
                let c = spec.gdn_qkv_dim();
                Mixer::Gdn(GdnW {
                    qkv: ld.mat(&format!("{g}in_proj_qkv.weight"), &[c, h])?,
                    z: ld.mat(&format!("{g}in_proj_z.weight"), &[hv * dv, h])?,
                    b: ld.mat(&format!("{g}in_proj_b.weight"), &[hv, h])?,
                    a: ld.mat(&format!("{g}in_proj_a.weight"), &[hv, h])?,
                    conv: ld.vecf(&format!("{g}conv1d.weight"), &[c, 1, spec.gdn_conv_k])?,
                    a_log: ld.vecf(&format!("{g}A_log"), &[hv])?,
                    dt_bias: ld.vecf(&format!("{g}dt_bias"), &[hv])?,
                    norm: ld.vecf(&format!("{g}norm.weight"), &[dv])?,
                    out: ld.mat(&format!("{g}out_proj.weight"), &[h, hv * dv])?,
                })
            };
            let m = format!("{lp}mlp.");
            let mlp = if spec.is_moe() {
                let (ne, ef, sf) = (
                    spec.n_experts,
                    spec.moe_intermediate,
                    spec.shared_expert_intermediate,
                );
                let experts = if ld.has(&format!("{m}experts.gate_up_proj")) {
                    Experts::Fused {
                        gu: ld.mat(&format!("{m}experts.gate_up_proj"), &[ne, 2 * ef, h])?,
                        down: ld.mat(&format!("{m}experts.down_proj"), &[ne, h, ef])?,
                    }
                } else {
                    Experts::Split(
                        (0..ne)
                            .map(|e| {
                                let x = format!("{m}experts.{e}.");
                                Ok((
                                    ld.mat(&format!("{x}gate_proj.weight"), &[ef, h])?,
                                    ld.mat(&format!("{x}up_proj.weight"), &[ef, h])?,
                                    ld.mat(&format!("{x}down_proj.weight"), &[h, ef])?,
                                ))
                            })
                            .collect::<Result<_, String>>()?,
                    )
                };
                let shared = if sf > 0 {
                    Some((
                        ld.mat(&format!("{m}shared_expert.gate_proj.weight"), &[sf, h])?,
                        ld.mat(&format!("{m}shared_expert.up_proj.weight"), &[sf, h])?,
                        ld.mat(&format!("{m}shared_expert.down_proj.weight"), &[h, sf])?,
                        ld.mat(&format!("{m}shared_expert_gate.weight"), &[1, h])?,
                    ))
                } else {
                    None
                };
                Mlp::Moe {
                    router: ld.mat(&format!("{m}gate.weight"), &[ne, h])?,
                    experts,
                    shared,
                }
            } else {
                let i = spec.intermediate;
                Mlp::Dense {
                    gate: ld.mat(&format!("{m}gate_proj.weight"), &[i, h])?,
                    up: ld.mat(&format!("{m}up_proj.weight"), &[i, h])?,
                    down: ld.mat(&format!("{m}down_proj.weight"), &[h, i])?,
                }
            };
            layers.push(LayerW {
                ple,
                ahc: hc(&format!("{lp}attn_hyper_connection."), true)?,
                mixer,
                mhc: hc(&format!("{lp}mlp_hyper_connection."), true)?,
                mlp,
            });
        }
        let rot = spec.rotary_dim as usize;
        let inv_freq = (0..rot / 2)
            .map(|j| spec.rope_theta.powf(-((2 * j) as f64) / rot as f64))
            .collect();
        Ok(Self {
            spec,
            q4,
            opts,
            embed,
            lm,
            mixer,
            layers,
            inv_freq,
        })
    }

    /// A fresh sequence.
    pub fn new_state(&self) -> Qwen4RefState {
        let rw = crate::decisions::q4_hc_stream_dim(self.q4.hc_count, self.spec.hidden)
            .expect("ModelSpec::validate already checked Qwen4 HC dims") as usize;
        let ple_rows = crate::decisions::q4_ple_conv_state_len(
            self.q4.ple_conv_kernel_size,
            self.q4.ngram_size,
        )
        .expect("ModelSpec::validate already checked Qwen4 PLE conv dims") as usize;
        let ple_ctx = self
            .layers
            .iter()
            .find_map(|l| l.ple.as_ref())
            .map(|p| PleContext::new(p.table.config()));
        let layers = self
            .layers
            .iter()
            .map(|l| LayerState {
                ple_hist: if l.ple.is_some() {
                    vec![0.0; ple_rows * rw]
                } else {
                    Vec::new()
                },
                mix: match l.mixer {
                    Mixer::Gdn(_) => {
                        let m = self.spec;
                        MixState::Gdn {
                            conv: vec![
                                0.0;
                                (m.gdn_conv_k.saturating_sub(1) * m.gdn_qkv_dim()) as usize
                            ],
                            s: vec![0.0; (m.gdn_v_heads * m.gdn_k_dim * m.gdn_v_dim) as usize],
                        }
                    }
                    Mixer::Attn(_) => MixState::Attn {
                        k: Vec::new(),
                        v: Vec::new(),
                        ik: Vec::new(),
                        blocks: Vec::new(),
                    },
                },
            })
            .collect();
        Qwen4RefState {
            pos: 0,
            ple_ctx,
            layers,
        }
    }

    fn r(&self, v: &mut [f32]) {
        if self.opts.bf16_activations {
            round_bf16(v);
        }
    }

    fn eps(&self) -> f64 {
        self.spec.rms_eps
    }

    /// Continues `st` with `tokens` and returns the logits after each of them. On an error the
    /// state is unchanged.
    pub fn forward(
        &self,
        st: &mut Qwen4RefState,
        tokens: &[i32],
    ) -> Result<Vec<Vec<f32>>, String> {
        let hs = self.forward_hidden(st, tokens)?;
        Ok(hs.iter().map(|h| self.logits(h)).collect())
    }

    /// The LM head applied to a final hidden state.
    pub fn logits(&self, h: &[f32]) -> Vec<f32> {
        let mut out = self.lm.matvec(h);
        self.r(&mut out);
        out
    }

    /// Continues `st` with `tokens` and returns the final hidden state (`[H]`, after the stream
    /// mixer) of each. On an error the state is unchanged.
    pub fn forward_hidden(
        &self,
        st: &mut Qwen4RefState,
        tokens: &[i32],
    ) -> Result<Vec<Vec<f32>>, String> {
        let vocab = self.spec.vocab;
        if let Some(&t) = tokens.iter().find(|&&t| t < 0 || t as u64 >= vocab) {
            return Err(format!("token {t} outside the vocabulary of {vocab}"));
        }
        if st.layers.len() != self.layers.len() {
            return Err("the state belongs to another model".into());
        }
        // the n-gram rows of every PLE layer, read before anything changes
        let pe = self.q4.ple_embed_dim as usize;
        let mut ple_emb: Vec<Option<Vec<f32>>> = Vec::with_capacity(self.layers.len());
        for lw in &self.layers {
            ple_emb.push(match (&lw.ple, &st.ple_ctx) {
                (Some(p), Some(ctx)) => {
                    let mut raw = vec![0u16; tokens.len() * pe];
                    p.table.lookup_bf16(ctx, tokens, &mut raw)?;
                    Some(raw.into_iter().map(bf16_to_f32).collect())
                }
                (Some(_), None) => return Err("a PLE layer without an n-gram context".into()),
                (None, _) => None,
            });
        }

        let s = self.q4.hc_count as usize;
        let mut x: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| self.embed.row(t as usize).repeat(s))
            .collect();
        let p0 = st.pos;
        for (l, lw) in self.layers.iter().enumerate() {
            let ls = &mut st.layers[l];
            if let (Some(pw), Some(emb)) = (&lw.ple, &ple_emb[l]) {
                self.ple(pw, &mut ls.ple_hist, emb, &mut x);
            }
            let (mixed, inj): (Vec<_>, Vec<_>) = x.iter().map(|xt| self.hc(&lw.ahc, xt)).unzip();
            let sub = match (&lw.mixer, &mut ls.mix) {
                (Mixer::Gdn(w), MixState::Gdn { conv, s }) => self.gdn(w, conv, s, &mixed),
                (Mixer::Attn(w), MixState::Attn { k, v, ik, blocks }) => {
                    self.attn(w, k, v, ik, blocks, p0, &mixed)
                }
                _ => unreachable!("layer states follow the layer kinds"),
            };
            self.inject(&mut x, &sub, &inj);
            let (mixed, inj): (Vec<_>, Vec<_>) = x.iter().map(|xt| self.hc(&lw.mhc, xt)).unzip();
            let sub: Vec<Vec<f32>> = mixed.iter().map(|m| self.mlp(&lw.mlp, m)).collect();
            self.inject(&mut x, &sub, &inj);
        }
        let out = x.iter().map(|xt| self.hc(&self.mixer, xt).0).collect();
        st.pos += tokens.len();
        if let Some(ctx) = &mut st.ple_ctx {
            ctx.advance(tokens);
        }
        Ok(out)
    }

    /// A hyper-connection: the mixed sublayer input `[H]` and the per-stream injection weights
    /// `[S]` (empty for the final mixer).
    fn hc(&self, w: &HcW, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let h = self.spec.hidden as usize;
        let s = self.q4.hc_count as usize;
        let sf = s as f32;
        let mut xn = group_rmsnorm(x, &w.norm, h, self.eps());
        self.r(&mut xn);
        let mut d = w.dn.matvec(&xn);
        self.r(&mut d);
        for v in d.iter_mut() {
            *v = silu(*v / sf);
        }
        self.r(&mut d);
        let mut m = w.up.matvec(&d);
        self.r(&mut m);
        for v in m.iter_mut() {
            *v = sigmoid(*v);
        }
        self.r(&mut m);
        let mut prod: Vec<f32> = m.iter().zip(&xn).map(|(a, b)| a * b).collect();
        self.r(&mut prod);
        let mut mixed = vec![0.0f32; h];
        for (c, o) in mixed.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for st in 0..s {
                acc += prod[st * h + c];
            }
            *o = acc / sf;
        }
        self.r(&mut mixed);
        let inj = match &w.inj {
            None => Vec::new(),
            Some(wi) => {
                let mut v = wi.matvec(&xn);
                self.r(&mut v);
                for g in v.iter_mut() {
                    *g = 2.0 * sigmoid(*g / sf);
                }
                self.r(&mut v);
                v
            }
        };
        (mixed, inj)
    }

    /// `x[t] += flatten(inj[t][s] * sub[t])`.
    fn inject(&self, x: &mut [Vec<f32>], sub: &[Vec<f32>], inj: &[Vec<f32>]) {
        let h = self.spec.hidden as usize;
        for ((xt, st), it) in x.iter_mut().zip(sub).zip(inj) {
            let mut add = vec![0.0f32; xt.len()];
            for (s, &g) in it.iter().enumerate() {
                for c in 0..h {
                    add[s * h + c] = st[c] * g;
                }
            }
            self.r(&mut add);
            for (a, b) in xt.iter_mut().zip(&add) {
                *a += b;
            }
            self.r(xt);
        }
    }

    /// The PLE sublayer of a chunk: adds the gated n-gram values and their convolution to `x`.
    fn ple(&self, w: &PleW, hist: &mut [f32], emb: &[f32], x: &mut [Vec<f32>]) {
        let h = self.spec.hidden as usize;
        let s = self.q4.hc_count as usize;
        let rw = crate::decisions::q4_hc_stream_dim(self.q4.hc_count, self.spec.hidden)
            .expect("ModelSpec::validate already checked Qwen4 HC dims") as usize;
        let pe = self.q4.ple_embed_dim as usize;
        let k = self.q4.ple_conv_kernel_size as usize;
        let dil = self.q4.ngram_size as usize;
        let scale = (h as f64).sqrt() as f32;
        let n = x.len();
        let mut gvs = Vec::with_capacity(n);
        let mut rows = hist.to_vec();
        for (t, xt) in x.iter().enumerate() {
            let e = &emb[t * pe..(t + 1) * pe];
            let mut key = w.key.matvec(e);
            self.r(&mut key);
            let mut kn = group_rmsnorm(&key, &w.nk, h, self.eps());
            self.r(&mut kn);
            let mut val = w.value.matvec(e);
            self.r(&mut val);
            let mut qn = group_rmsnorm(xt, &w.nq, h, self.eps());
            self.r(&mut qn);
            let mut gv = vec![0.0f32; rw];
            let b16 = self.opts.bf16_activations;
            let rb = |v: f32| if b16 { bf16_to_f32(f32_to_bf16_rne(v)) } else { v };
            for st in 0..s {
                let (ks, qs) = (&kn[st * h..(st + 1) * h], &qn[st * h..(st + 1) * h]);
                // the BF16 model rounds the products, their sum, the scaled gate, the root and
                // the sigmoid: each is a BF16 tensor of the reference
                let mut g = if b16 {
                    let sum: f64 = ks.iter().zip(qs).map(|(&a, &b)| rb(a * b) as f64).sum();
                    rb(sum as f32) / scale
                } else {
                    dotf(ks, qs) / scale
                };
                g = rb(g);
                let sign = if g > 0.0 {
                    1.0
                } else if g < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let g = rb(g.abs().max(1e-6).sqrt()) * sign;
                let sg = rb(sigmoid(g));
                for c in 0..h {
                    gv[st * h + c] = sg * val[c];
                }
            }
            self.r(&mut gv);
            let mut gvn = group_rmsnorm(&gv, &w.nc, h, self.eps());
            self.r(&mut gvn);
            rows.extend_from_slice(&gvn);
            gvs.push(gv);
        }
        let lag = hist.len() / rw.max(1);
        for (t, (xt, gv)) in x.iter_mut().zip(&gvs).enumerate() {
            let at = lag + t;
            let mut out = vec![0.0f32; rw];
            for (c, o) in out.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for tap in 0..k {
                    // out[t] = sum_k w[k] x[t - (K - 1 - k) * dilation]; the history is zeros
                    // before the sequence start
                    let back = (k - 1 - tap) * dil;
                    let v = if back <= at { rows[(at - back) * rw + c] } else { 0.0 };
                    acc += w.conv[c * k + tap] * v;
                }
                *o = acc;
            }
            self.r(&mut out);
            for v in out.iter_mut() {
                *v = silu(*v);
            }
            self.r(&mut out);
            let mut o: Vec<f32> = gv.iter().zip(&out).map(|(a, b)| a + b).collect();
            self.r(&mut o);
            for (a, b) in xt.iter_mut().zip(&o) {
                *a += b;
            }
            self.r(xt);
        }
        let keep = hist.len();
        let start = rows.len() - keep;
        hist.copy_from_slice(&rows[start..]);
    }

    /// The Gated DeltaNet sublayer of a chunk.
    fn gdn(&self, w: &GdnW, conv: &mut [f32], sst: &mut [f32], xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let m = self.spec;
        let (hk, hv, dk, dv) = (
            m.gdn_k_heads as usize,
            m.gdn_v_heads as usize,
            m.gdn_k_dim as usize,
            m.gdn_v_dim as usize,
        );
        let c = m.gdn_qkv_dim() as usize;
        let kk = m.gdn_conv_k as usize;
        let rep = hv / hk.max(1);
        let mut rows = conv.to_vec();
        let mut zs = Vec::with_capacity(xs.len());
        let mut bs = Vec::with_capacity(xs.len());
        let mut as_ = Vec::with_capacity(xs.len());
        for x in xs {
            let mut qkv = w.qkv.matvec(x);
            self.r(&mut qkv);
            rows.extend_from_slice(&qkv);
            let mut z = w.z.matvec(x);
            self.r(&mut z);
            zs.push(z);
            let mut b = w.b.matvec(x);
            self.r(&mut b);
            bs.push(b);
            let mut a = w.a.matvec(x);
            self.r(&mut a);
            as_.push(a);
        }
        let mut outs = Vec::with_capacity(xs.len());
        for t in 0..xs.len() {
            let mut co = vec![0.0f32; c];
            let b16 = self.opts.bf16_activations;
            for (ch, o) in co.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for tap in 0..kk {
                    acc += w.conv[ch * kk + tap] * rows[(t + tap) * c + ch];
                }
                // the BF16 model's convolution output is a BF16 tensor before the silu
                if b16 {
                    acc = bf16_to_f32(f32_to_bf16_rne(acc));
                }
                *o = silu(acc);
            }
            self.r(&mut co);
            let (q_all, rest) = co.split_at(hk * dk);
            let (k_all, v_all) = rest.split_at(hk * dk);
            let mut core = vec![0.0f32; hv * dv];
            for j in 0..hv {
                let kh = j / rep.max(1);
                let mut q = q_all[kh * dk..(kh + 1) * dk].to_vec();
                let mut k = k_all[kh * dk..(kh + 1) * dk].to_vec();
                l2norm(&mut q, 1e-6);
                l2norm(&mut k, 1e-6);
                let qs = 1.0 / (dk as f32).sqrt();
                for v in q.iter_mut() {
                    *v *= qs;
                }
                // `b.sigmoid()` of the BF16 model is a BF16 tensor
                let mut beta = sigmoid(bs[t][j]);
                if b16 {
                    beta = bf16_to_f32(f32_to_bf16_rne(beta));
                }
                let g = -w.a_log[j].exp() * softplus(as_[t][j] + w.dt_bias[j]);
                let o = gdn_step(
                    &mut sst[j * dk * dv..(j + 1) * dk * dv],
                    &q,
                    &k,
                    &v_all[j * dv..(j + 1) * dv],
                    beta,
                    g.exp(),
                );
                core[j * dv..(j + 1) * dv].copy_from_slice(&o);
            }
            self.r(&mut core);
            // gated RMSNorm per value head (a plain weight, not zero-centred)
            for j in 0..hv {
                let o = &mut core[j * dv..(j + 1) * dv];
                let ss: f64 = o.iter().map(|&v| v as f64 * v as f64).sum();
                let inv = (1.0 / (ss / dv as f64 + self.eps()).sqrt()) as f32;
                for (i, v) in o.iter_mut().enumerate() {
                    let mut y = *v * inv;
                    if self.opts.bf16_activations {
                        y = bf16_to_f32(f32_to_bf16_rne(y));
                    }
                    let z = zs[t][j * dv + i];
                    let act = if self.q4.output_gate_sigmoid {
                        sigmoid(z)
                    } else {
                        silu(z)
                    };
                    // `weight * y` is a BF16 product in the BF16 model; the gate multiplies in F32
                    let mut wy = w.norm[i] * y;
                    if b16 {
                        wy = bf16_to_f32(f32_to_bf16_rne(wy));
                    }
                    *v = wy * act;
                }
            }
            self.r(&mut core);
            let mut out = w.out.matvec(&core);
            self.r(&mut out);
            outs.push(out);
        }
        let keep = conv.len();
        let start = rows.len() - keep;
        conv.copy_from_slice(&rows[start..]);
        outs
    }

    /// Partial rotary embedding (rotate-half pairs over the first `rotary_dim` channels) at
    /// position `p`.
    fn rope(&self, x: &mut [f32], p: usize) {
        let half = self.inv_freq.len();
        for (j, &f) in self.inv_freq.iter().enumerate() {
            let ang = p as f64 * f;
            let (sn, cs) = (ang.sin() as f32, ang.cos() as f32);
            let (x1, x2) = (x[j], x[j + half]);
            x[j] = x1 * cs - x2 * sn;
            x[j + half] = x2 * cs + x1 * sn;
        }
    }

    /// The gated attention sublayer (with its QSA indexer) of a chunk starting at position `p0`.
    #[allow(clippy::too_many_arguments)]
    fn attn(
        &self,
        w: &AttnW,
        kc: &mut Vec<f32>,
        vc: &mut Vec<f32>,
        ikc: &mut Vec<f32>,
        blocks: &mut Vec<f32>,
        p0: usize,
        xs: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        let m = self.spec;
        let (nh, nkv, dh) = (m.n_heads as usize, m.n_kv_heads as usize, m.head_dim as usize);
        let kvd = nkv * dh;
        let id = self.q4.indexer_head_dim as usize;
        let ni = self.q4.indexer_n_heads as usize;
        let g = self.q4.indexer_compress_ratio as usize;
        let eps = self.eps();
        let mut qs = Vec::with_capacity(xs.len());
        let mut gates = Vec::with_capacity(xs.len());
        let mut iqs = Vec::with_capacity(xs.len());
        for (t, x) in xs.iter().enumerate() {
            let p = p0 + t;
            let mut qg = w.q.matvec(x);
            self.r(&mut qg);
            let mut q = vec![0.0f32; nh * dh];
            let mut gate = vec![0.0f32; nh * dh];
            for hh in 0..nh {
                q[hh * dh..(hh + 1) * dh].copy_from_slice(&qg[2 * hh * dh..(2 * hh + 1) * dh]);
                gate[hh * dh..(hh + 1) * dh]
                    .copy_from_slice(&qg[(2 * hh + 1) * dh..(2 * hh + 2) * dh]);
            }
            let mut q = group_rmsnorm(&q, &w.qn.repeat(nh), dh, eps);
            self.r(&mut q);
            for hq in q.chunks_mut(dh) {
                self.rope(hq, p);
            }
            self.r(&mut q);
            let mut k = w.k.matvec(x);
            self.r(&mut k);
            let mut k = group_rmsnorm(&k, &w.kn.repeat(nkv), dh, eps);
            self.r(&mut k);
            for hk in k.chunks_mut(dh) {
                self.rope(hk, p);
            }
            self.r(&mut k);
            let mut v = w.v.matvec(x);
            self.r(&mut v);
            kc.extend_from_slice(&k);
            vc.extend_from_slice(&v);
            qs.push(q);
            gates.push(gate);
            if let Some(ix) = &w.indexer {
                let mut qk = ix.qk.matvec(x);
                self.r(&mut qk);
                let mut iq = group_rmsnorm(&qk[..ni * id], &ix.qn.repeat(ni), id, eps);
                self.r(&mut iq);
                for hq in iq.chunks_mut(id) {
                    self.rope(hq, p);
                }
                self.r(&mut iq);
                ikc.extend_from_slice(&qk[ni * id..ni * id + id]);
                if (p + 1).is_multiple_of(g) {
                    // a block is complete: mean of its raw keys, norm, RoPE at its first position
                    let b0 = p + 1 - g;
                    let mut mean = vec![0.0f32; id];
                    for (c, o) in mean.iter_mut().enumerate() {
                        let vals: Vec<f32> = (b0..=p).map(|j| ikc[j * id + c]).collect();
                        *o = pairwise_sum(&vals) / g as f32;
                    }
                    self.r(&mut mean);
                    let mut bk = group_rmsnorm(&mean, &ix.kn, id, eps);
                    self.r(&mut bk);
                    self.rope(&mut bk, b0);
                    self.r(&mut bk);
                    blocks.extend_from_slice(&bk);
                }
                iqs.push(iq);
            }
        }
        let scale = 1.0 / (dh as f64).sqrt();
        let rep = crate::core::qwen4::attn_group(nh as u64, nkv as u64) as usize;
        let mut outs = Vec::with_capacity(xs.len());
        for t in 0..xs.len() {
            let p = p0 + t;
            let sel: Vec<usize> = match (&w.indexer, iqs.get(t)) {
                (Some(_), Some(iq)) => qsa_tokens(
                    p,
                    self.q4.indexer_budget,
                    self.q4.indexer_compress_ratio,
                    |b| {
                        let bk = &blocks[b * id..(b + 1) * id];
                        let mut acc = 0.0f32;
                        for hq in iq.chunks(id) {
                            acc += dotf(hq, bk).max(0.0);
                        }
                        acc
                    },
                ),
                _ => (0..=p).collect(),
            };
            let mut o = vec![0.0f32; nh * dh];
            for hh in 0..nh {
                let kv = hh / rep.max(1);
                let q = &qs[t][hh * dh..(hh + 1) * dh];
                let sc: Vec<f32> = sel
                    .iter()
                    .map(|&j| (dotf(q, &kc[j * kvd + kv * dh..j * kvd + (kv + 1) * dh]) as f64 * scale) as f32)
                    .collect();
                let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f64> = sc.iter().map(|&v| ((v - mx) as f64).exp()).collect();
                let den: f64 = ex.iter().sum();
                for c in 0..dh {
                    let mut acc = 0.0f64;
                    for (&j, &e) in sel.iter().zip(&ex) {
                        acc += e * vc[j * kvd + kv * dh + c] as f64;
                    }
                    o[hh * dh + c] = (acc / den) as f32;
                }
            }
            self.r(&mut o);
            let mut sg: Vec<f32> = gates[t].iter().map(|&gt| sigmoid(gt)).collect();
            self.r(&mut sg);
            for (v, &g) in o.iter_mut().zip(&sg) {
                *v *= g;
            }
            self.r(&mut o);
            let mut out = w.o.matvec(&o);
            self.r(&mut out);
            outs.push(out);
        }
        outs
    }

    /// The MLP sublayer of one token.
    fn mlp(&self, w: &Mlp, x: &[f32]) -> Vec<f32> {
        let swiglu = |g: Vec<f32>, u: Vec<f32>| -> Vec<f32> {
            let mut hmid: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
            self.r(&mut hmid);
            hmid
        };
        let proj = |m: &Mat, r0: usize, n: usize, v: &[f32]| -> Vec<f32> {
            let mut o = m.matvec_rows(r0, n, v);
            self.r(&mut o);
            o
        };
        match w {
            Mlp::Dense { gate, up, down } => {
                let hm = swiglu(proj(gate, 0, gate.rows, x), proj(up, 0, up.rows, x));
                proj(down, 0, down.rows, &hm)
            }
            Mlp::Moe {
                router,
                experts,
                shared,
            } => {
                let h = self.spec.hidden as usize;
                let ne = self.spec.n_experts as usize;
                let ef = self.spec.moe_intermediate as usize;
                // (the router's scores are not rounded in the BF16 model either: the engine picks the
                // experts from f32 sums, equal ones by the lower number)
                let logits = router.matvec(x);
                let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f64> = logits.iter().map(|&l| ((l - mx) as f64).exp()).collect();
                let den: f64 = ex.iter().sum();
                let probs: Vec<f32> = ex.iter().map(|&e| (e / den) as f32).collect();
                let mut order: Vec<usize> = (0..ne).collect();
                order.sort_by(|&a, &b| {
                    logits[b]
                        .partial_cmp(&logits[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.cmp(&b))
                });
                order.truncate(self.spec.experts_per_tok as usize);
                let mut wts: Vec<f32> = order.iter().map(|&e| probs[e]).collect();
                if self.spec.norm_topk_prob {
                    let sum: f32 = wts.iter().sum();
                    for v in wts.iter_mut() {
                        *v /= sum;
                    }
                }
                self.r(&mut wts);
                let mut sel: Vec<(usize, f32)> = order.into_iter().zip(wts).collect();
                sel.sort_by_key(|&(e, _)| e);
                let mut acc = vec![0.0f32; h];
                for (e, wt) in sel {
                    let y = match experts {
                        Experts::Fused { gu, down } => {
                            let hm = swiglu(
                                proj(gu, 2 * e * ef, ef, x),
                                proj(gu, 2 * e * ef + ef, ef, x),
                            );
                            proj(down, e * h, h, &hm)
                        }
                        Experts::Split(v) => {
                            let (g, u, d) = &v[e];
                            let hm = swiglu(proj(g, 0, ef, x), proj(u, 0, ef, x));
                            proj(d, 0, h, &hm)
                        }
                    };
                    let mut y: Vec<f32> = y.iter().map(|&v| v * wt).collect();
                    self.r(&mut y);
                    for (a, b) in acc.iter_mut().zip(&y) {
                        *a += b;
                    }
                    self.r(&mut acc);
                }
                if let Some((g, u, d, sg)) = shared {
                    let hm = swiglu(proj(g, 0, g.rows, x), proj(u, 0, u.rows, x));
                    let sh = proj(d, 0, h, &hm);
                    let mut gate = [sigmoid(proj(sg, 0, 1, x)[0])];
                    self.r(&mut gate);
                    let gate = gate[0];
                    let mut sh: Vec<f32> = sh.iter().map(|&v| v * gate).collect();
                    self.r(&mut sh);
                    for (a, b) in acc.iter_mut().zip(&sh) {
                        *a += b;
                    }
                    self.r(&mut acc);
                }
                acc
            }
        }
    }
}

/// `((v0 + v1) + (v2 + v3))`-style pairwise sum (the block-key mean's order).
fn pairwise_sum(v: &[f32]) -> f32 {
    match v.len() {
        0 => 0.0,
        1 => v[0],
        n => pairwise_sum(&v[..n / 2]) + pairwise_sum(&v[n / 2..]),
    }
}

/// A synthetic Qwen4 MoE checkpoint written to a temporary directory, for the tests of this
/// module and of the packer.
#[cfg(test)]
pub(crate) mod test_ckpt {
    use std::path::PathBuf;

    use crate::engine::qwen4_ple::{head_layout, splitmix64, PleConfig, Qwen4Ple};
    use crate::engine::test_dir::write_st;
    use crate::fp8::f32_to_bf16_rne;
    use crate::model_spec::ModelSpec;
    use crate::safetensors::SafetensorsStore;

    /// Geometry of a synthetic checkpoint.
    #[derive(Debug, Clone)]
    pub(crate) struct Dims {
        pub h: u64,
        pub s: u64,
        pub lr: u64,
        pub nh: u64,
        pub nkv: u64,
        pub dh: u64,
        pub rot_factor: f64,
        pub hk: u64,
        pub hv: u64,
        pub dk: u64,
        pub dv: u64,
        pub ne: u64,
        pub ek: u64,
        pub ef: u64,
        pub sf: u64,
        pub layers: u64,
        /// The 0-based layer with a PLE module.
        pub ple_layer: u64,
        pub budget: u64,
        pub ratio: u64,
        pub id: u64,
        pub ni: u64,
        pub vocab: u64,
        pub pe: u64,
        pub ngram: u64,
        pub hpn: u64,
        pub ngram_base: u64,
        pub divisor: u64,
        pub parts: u64,
        /// The MoE experts as fused 3-D tensors (else one tensor per expert and projection).
        pub fused: bool,
    }

    impl Dims {
        /// The reference twin's small model: every layer kind, QSA past its budget quickly.
        pub(crate) fn tiny() -> Self {
            Self {
                h: 256,
                s: 4,
                lr: 32,
                nh: 4,
                nkv: 1,
                dh: 64,
                rot_factor: 0.25,
                hk: 2,
                hv: 4,
                dk: 32,
                dv: 32,
                ne: 4,
                ek: 2,
                ef: 128,
                sf: 128,
                layers: 4,
                ple_layer: 1,
                budget: 8,
                ratio: 4,
                id: 32,
                ni: 4,
                vocab: 512,
                pe: 256,
                ngram: 3,
                hpn: 2,
                ngram_base: 61,
                divisor: 64,
                parts: 2,
                fused: true,
            }
        }

        /// A small model on the kernels' lane grid (128-channel heads, 128-lane groups).
        pub(crate) fn lanes() -> Self {
            Self {
                lr: 64,
                nh: 2,
                dh: 128,
                hk: 1,
                hv: 2,
                dk: 128,
                dv: 128,
                id: 128,
                ..Self::tiny()
            }
        }

        pub(crate) fn eos(&self) -> u64 {
            self.vocab - 1
        }

        fn layer_types(&self) -> Vec<&'static str> {
            (0..self.layers)
                .map(|l| {
                    if (l + 1) % 4 == 0 {
                        "\"indexed_attention\""
                    } else {
                        "\"linear_attention\""
                    }
                })
                .collect()
        }

        pub(crate) fn config_json(&self, tied: bool) -> String {
            format!(
                r#"{{
  "architectures": ["Qwen4MoeForConditionalGeneration"],
  "model_type": "qwen4_moe",
  "tie_word_embeddings": {tied},
  "text_config": {{
    "model_type": "qwen4_moe_text",
    "hidden_size": {h}, "intermediate_size": {ef}, "vocab_size": {vocab},
    "num_hidden_layers": {layers}, "num_attention_heads": {nh}, "num_key_value_heads": {nkv},
    "head_dim": {dh}, "rms_norm_eps": 1e-6, "hidden_act": "silu", "output_gate_type": "sigmoid",
    "layer_types": [{lt}],
    "linear_num_key_heads": {hk}, "linear_num_value_heads": {hv},
    "linear_key_head_dim": {dk}, "linear_value_head_dim": {dv}, "linear_conv_kernel_dim": 4,
    "num_experts": {ne}, "num_experts_per_tok": {ek}, "moe_intermediate_size": {ef},
    "shared_expert_intermediate_size": {sf}, "norm_topk_prob": true,
    "hc_count": {s}, "hc_lowrank": {lr},
    "ple_layer_ids": [{ple_id}], "ple_embed_dim": {pe}, "ple_conv_kernel_size": 4,
    "ngram_size": {ngram}, "heads_per_ngram": {hpn}, "ngram_vocab_size_base": {nb},
    "make_ngram_vocab_size_divisible_by": {div}, "split_ngram_parts": {parts}, "seed": 1234,
    "indexer_n_heads": {ni}, "indexer_kv_heads": 1, "indexer_head_dim": {id},
    "indexer_budget": {budget}, "indexer_compress_ratio": {ratio},
    "eos_token_id": {eos},
    "rope_parameters": {{"rope_theta": 10000000.0, "partial_rotary_factor": {rf}}}
  }}
}}"#,
                h = self.h,
                ef = self.ef,
                vocab = self.vocab,
                layers = self.layers,
                nh = self.nh,
                nkv = self.nkv,
                dh = self.dh,
                lt = self.layer_types().join(", "),
                hk = self.hk,
                hv = self.hv,
                dk = self.dk,
                dv = self.dv,
                ne = self.ne,
                ek = self.ek,
                sf = self.sf,
                s = self.s,
                lr = self.lr,
                ple_id = self.ple_layer + 1,
                pe = self.pe,
                ngram = self.ngram,
                hpn = self.hpn,
                nb = self.ngram_base,
                div = self.divisor,
                parts = self.parts,
                ni = self.ni,
                id = self.id,
                budget = self.budget,
                ratio = self.ratio,
                eos = self.eos(),
                rf = self.rot_factor,
            )
        }
    }

    /// A written checkpoint: its directory, spec, store and n-gram tables.
    pub(crate) struct Synth {
        pub dir: PathBuf,
        pub spec: ModelSpec,
        pub store: SafetensorsStore,
        pub ples: Vec<Qwen4Ple>,
    }

    fn name_seed(name: &str) -> u64 {
        name.bytes()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
    }

    /// `n` deterministic values uniform in `[lo, hi)`.
    fn uniform(name: &str, n: u64, lo: f64, hi: f64) -> Vec<f32> {
        let mut x = name_seed(name);
        (0..n)
            .map(|_| {
                x = splitmix64(x);
                let u = (x >> 11) as f64 / (1u64 << 53) as f64;
                (lo + (hi - lo) * u) as f32
            })
            .collect()
    }

    struct Tensors(Vec<(String, &'static str, Vec<u64>, Vec<u8>)>);

    impl Tensors {
        fn bf16(&mut self, name: String, shape: &[u64], lo: f64, hi: f64) {
            let n = shape.iter().product();
            let v = uniform(&name, n, lo, hi);
            let bytes = v.iter().flat_map(|&x| f32_to_bf16_rne(x).to_le_bytes()).collect();
            self.0.push((name, "BF16", shape.to_vec(), bytes));
        }

        /// The BF16 bytes of a matrix with entries in `±a / sqrt(fan_in)`, drawn from `name`.
        fn w_bytes(name: &str, shape: &[u64], a: f64) -> Vec<u8> {
            let fan = *shape.last().unwrap() as f64;
            let b = a / fan.sqrt();
            let v = uniform(name, shape.iter().product(), -b, b);
            v.iter().flat_map(|&x| f32_to_bf16_rne(x).to_le_bytes()).collect()
        }

        /// A matrix with entries in `±a / sqrt(fan_in)`.
        fn w(&mut self, name: String, shape: &[u64], a: f64) {
            let bytes = Self::w_bytes(&name, shape, a);
            self.0.push((name, "BF16", shape.to_vec(), bytes));
        }

        fn f32(&mut self, name: String, v: Vec<f32>) {
            let shape = vec![v.len() as u64];
            let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            self.0.push((name, "F32", shape, bytes));
        }
    }

    impl Synth {
        /// Writes the checkpoint of `d` (`tied`: no LM head, tied embeddings) under a fresh
        /// temporary directory named after `tag`.
        pub(crate) fn write(tag: &str, d: Dims, tied: bool) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "gaudium-q4synth-{tag}-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let cfg = d.config_json(tied);
            let spec = ModelSpec::from_config_json(&cfg).unwrap();
            assert_eq!(spec.text_prefix, "model.language_model.");
            let p = spec.text_prefix.clone();
            let (h, s, lr) = (d.h, d.s, d.lr);
            let rw = h * s;
            let mut t = Tensors(Vec::new());
            t.bf16(format!("{p}embed_tokens.weight"), &[d.vocab, h], -1.0, 1.0);
            if !tied {
                t.w("lm_head.weight".into(), &[d.vocab, h], 1.0);
            }
            let hc = |t: &mut Tensors, m: String, combine: bool| {
                t.bf16(format!("{m}hc_norm.weight"), &[rw], -0.2, 0.2);
                t.w(format!("{m}input_mix_weight_down.weight"), &[lr, rw], 2.0);
                t.w(format!("{m}input_mix_weight_up.weight"), &[rw, lr], 2.0);
                if combine {
                    t.w(format!("{m}block_inject_weight.weight"), &[s, rw], 2.0);
                }
            };
            hc(&mut t, format!("{p}hyper_connection_mixer."), false);
            for l in 0..d.layers {
                let lp = format!("{p}layers.{l}.");
                hc(&mut t, format!("{lp}attn_hyper_connection."), true);
                hc(&mut t, format!("{lp}mlp_hyper_connection."), true);
                if l == d.ple_layer {
                    t.w(format!("{lp}ple.key_proj.weight"), &[rw, d.pe], 1.0);
                    t.w(format!("{lp}ple.value_proj.weight"), &[h, d.pe], 1.0);
                    for n in ["norm_key", "norm_query", "norm_conv"] {
                        t.bf16(format!("{lp}ple.{n}.weight"), &[rw], -0.2, 0.2);
                    }
                    t.bf16(format!("{lp}ple.conv1d.weight"), &[rw, 1, 4], -0.5, 0.5);
                    // the n-gram table, sharded on rows
                    let heads = (d.ngram - 1) * d.hpn;
                    let (_, _, total) = head_layout(d.ngram_base, 0, heads);
                    let padded = total.div_ceil(d.divisor) * d.divisor;
                    let rows = padded / d.parts;
                    for k in 0..d.parts {
                        t.bf16(
                            format!("{lp}ple.ple_embedding.ngram_embedding.shard_{k}.weight"),
                            &[rows, d.pe / heads],
                            -1.0,
                            1.0,
                        );
                    }
                }
                if (l + 1) % 4 == 0 {
                    let a = format!("{lp}self_attn.");
                    t.w(format!("{a}q_proj.weight"), &[2 * d.nh * d.dh, h], 1.0);
                    t.w(format!("{a}k_proj.weight"), &[d.nkv * d.dh, h], 1.0);
                    t.w(format!("{a}v_proj.weight"), &[d.nkv * d.dh, h], 1.0);
                    t.w(format!("{a}o_proj.weight"), &[h, d.nh * d.dh], 1.0);
                    t.bf16(format!("{a}q_norm.weight"), &[d.dh], -0.2, 0.2);
                    t.bf16(format!("{a}k_norm.weight"), &[d.dh], -0.2, 0.2);
                    t.w(
                        format!("{a}indexer.index_qk_proj.weight"),
                        &[(d.ni + 1) * d.id, h],
                        1.0,
                    );
                    t.bf16(format!("{a}indexer.q_layernorm.weight"), &[d.id], -0.2, 0.2);
                    t.bf16(format!("{a}indexer.k_layernorm.weight"), &[d.id], -0.2, 0.2);
                } else {
                    let g = format!("{lp}linear_attn.");
                    let c = 2 * d.hk * d.dk + d.hv * d.dv;
                    t.w(format!("{g}in_proj_qkv.weight"), &[c, h], 1.0);
                    t.w(format!("{g}in_proj_z.weight"), &[d.hv * d.dv, h], 1.0);
                    t.w(format!("{g}in_proj_b.weight"), &[d.hv, h], 1.0);
                    t.w(format!("{g}in_proj_a.weight"), &[d.hv, h], 1.0);
                    t.bf16(format!("{g}conv1d.weight"), &[c, 1, 4], -0.5, 0.5);
                    let a_log = uniform(&format!("{g}A_log"), d.hv, 1.0, 16.0)
                        .into_iter()
                        .map(f32::ln)
                        .collect();
                    t.f32(format!("{g}A_log"), a_log);
                    t.f32(format!("{g}dt_bias"), uniform(&format!("{g}dt_bias"), d.hv, 0.0, 1.0));
                    t.bf16(format!("{g}norm.weight"), &[d.dv], 0.8, 1.2);
                    t.w(format!("{g}out_proj.weight"), &[h, d.hv * d.dv], 1.0);
                }
                let m = format!("{lp}mlp.");
                t.w(format!("{m}gate.weight"), &[d.ne, h], 4.0);
                if d.fused {
                    t.w(format!("{m}experts.gate_up_proj"), &[d.ne, 2 * d.ef, h], 1.0);
                    t.w(format!("{m}experts.down_proj"), &[d.ne, h, d.ef], 1.0);
                } else {
                    // the fused tensors' values, cut per expert and projection
                    let gu = Tensors::w_bytes(
                        &format!("{m}experts.gate_up_proj"),
                        &[d.ne, 2 * d.ef, h],
                        1.0,
                    );
                    let dn = Tensors::w_bytes(&format!("{m}experts.down_proj"), &[d.ne, h, d.ef], 1.0);
                    let mb = (d.ef * h * 2) as usize;
                    for e in 0..d.ne as usize {
                        let x = format!("{m}experts.{e}.");
                        let shape = vec![d.ef, h];
                        t.0.push((format!("{x}gate_proj.weight"), "BF16", shape.clone(), gu[2 * e * mb..(2 * e + 1) * mb].to_vec()));
                        t.0.push((format!("{x}up_proj.weight"), "BF16", shape, gu[(2 * e + 1) * mb..(2 * e + 2) * mb].to_vec()));
                        t.0.push((format!("{x}down_proj.weight"), "BF16", vec![h, d.ef], dn[e * mb..(e + 1) * mb].to_vec()));
                    }
                }
                t.w(format!("{m}shared_expert.gate_proj.weight"), &[d.sf, h], 1.0);
                t.w(format!("{m}shared_expert.up_proj.weight"), &[d.sf, h], 1.0);
                t.w(format!("{m}shared_expert.down_proj.weight"), &[h, d.sf], 1.0);
                t.w(format!("{m}shared_expert_gate.weight"), &[1, h], 1.0);
            }
            write_st(&dir.join("model.safetensors"), &t.0);
            std::fs::write(dir.join("config.json"), &cfg).unwrap();
            let store = SafetensorsStore::open(&dir).unwrap();
            let root = crate::json::parse_json(&cfg).unwrap();
            let tc = root.get("text_config").unwrap();
            let pcfg = PleConfig::from_text_config(tc).unwrap().unwrap();
            let prefix = format!("{p}layers.{}.ple.ple_embedding", d.ple_layer);
            let ples = vec![Qwen4Ple::open(&dir, &store, &prefix, &pcfg, 0).unwrap()];
            Self {
                dir,
                spec,
                store,
                ples,
            }
        }

        pub(crate) fn cleanup(self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_ckpt::{Dims, Synth};
    use super::*;
    use crate::engine::qwen4_ple::splitmix64;

    /// A deterministic token stream with occasional end-of-sequence tokens.
    fn stream(d: &Dims, len: usize, seed: u64) -> Vec<i32> {
        let mut x = seed;
        (0..len)
            .map(|i| {
                x = splitmix64(x);
                if i % 13 == 7 {
                    d.eos() as i32
                } else {
                    (x % (d.vocab - 1)) as i32
                }
            })
            .collect()
    }

    fn bits(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
        v.iter().map(|r| r.iter().map(|x| x.to_bits()).collect()).collect()
    }

    fn run_chunks(tw: &Qwen4RefTwin, toks: &[i32], sizes: &[usize]) -> Vec<Vec<f32>> {
        let mut st = tw.new_state();
        let mut out = Vec::new();
        let mut i = 0;
        let mut k = 0;
        while i < toks.len() {
            let j = (i + sizes[k % sizes.len()]).min(toks.len());
            out.extend(tw.forward(&mut st, &toks[i..j]).unwrap());
            i = j;
            k += 1;
        }
        assert_eq!(st.pos(), toks.len());
        out
    }

    #[test]
    fn prefill_equals_chunked_prefill_and_token_by_token_decode() {
        let d = Dims::tiny();
        let syn = Synth::write("twin-chunks", d.clone(), false);
        let toks = stream(&d, 40, 5);
        assert!(toks.len() as u64 > d.budget * 2, "the context must pass the QSA budget");
        for bf16 in [false, true] {
            let opts = RefOptions {
                bf16_activations: bf16,
            };
            let tw = Qwen4RefTwin::new(&syn.spec, &syn.store, &syn.ples, opts).unwrap();
            let full = run_chunks(&tw, &toks, &[toks.len()]);
            assert_eq!(full.len(), toks.len());
            assert!(full.iter().flatten().all(|v| v.is_finite()));
            // the logits depend on the token: no two positions agree
            assert!(full.windows(2).all(|w| w[0] != w[1]));
            let chunked = run_chunks(&tw, &toks, &[5, 3, 1, 7, 2, 11]);
            let steps = run_chunks(&tw, &toks, &[1]);
            assert_eq!(bits(&full), bits(&chunked), "chunked prefill, bf16={bf16}");
            assert_eq!(bits(&full), bits(&steps), "decode steps, bf16={bf16}");

            // rollback: a clone of the state before rejected tokens continues exactly
            let mut st = tw.new_state();
            let mut got = tw.forward(&mut st, &toks[..21]).unwrap();
            let keep = st.clone();
            let junk = stream(&d, 6, 99);
            let _ = tw.forward(&mut st, &junk).unwrap();
            assert_ne!(st, keep);
            st = keep;
            for t in &toks[21..] {
                got.extend(tw.forward(&mut st, std::slice::from_ref(t)).unwrap());
            }
            assert_eq!(bits(&full), bits(&got), "rollback, bf16={bf16}");
        }
        syn.cleanup();
    }

    #[test]
    fn sparse_selection_fires_past_the_budget() {
        let d = Dims::tiny();
        let syn = Synth::write("twin-sparse", d.clone(), false);
        let toks = stream(&d, 40, 11);
        let sparse = Qwen4RefTwin::new(&syn.spec, &syn.store, &syn.ples, RefOptions::default())
            .unwrap();
        let mut dense_spec = syn.spec.clone();
        dense_spec.qwen4.as_mut().unwrap().indexer_budget = 1 << 20;
        let dense =
            Qwen4RefTwin::new(&dense_spec, &syn.store, &syn.ples, RefOptions::default()).unwrap();
        let a = run_chunks(&sparse, &toks, &[toks.len()]);
        let b = run_chunks(&dense, &toks, &[toks.len()]);
        // a query sees every position while its complete blocks fit the budget:
        // (p + 1) / 4 <= 8 / 4, that is p <= 10
        let fits = |p: u64| (p + 1) / d.ratio <= d.budget / d.ratio;
        let mut differs = 0;
        for p in 0..toks.len() {
            if fits(p as u64) {
                assert_eq!(bits(&a[p..=p]), bits(&b[p..=p]), "position {p}");
            } else if a[p] != b[p] {
                differs += 1;
            }
        }
        assert!(differs > 0, "the sparse selection never changed a logit");
        syn.cleanup();
    }

    #[test]
    fn qsa_tokens_take_the_top_blocks_and_the_tail() {
        // budget 8, ratio 4: two blocks of the complete ones, then the tail
        let s = [0.5f32, 3.0, 1.0, 3.0, 0.0, 2.0];
        // p = 25: 26 visible, 6 complete blocks, tail 24..=25
        let got = qsa_tokens(25, 8, 4, |b| s[b]);
        assert_eq!(got, [4, 5, 6, 7, 12, 13, 14, 15, 24, 25]);
        // a tie at the top goes to the lower block
        let t = [1.0f32, 2.0, 2.0, 2.0];
        assert_eq!(qsa_tokens(16, 8, 4, |b| t[b]), [4, 5, 6, 7, 8, 9, 10, 11, 16]);
        // within the budget (or with complete blocks that fit it) every position is visible
        assert_eq!(qsa_tokens(7, 8, 4, |_| 0.0), (0..=7).collect::<Vec<_>>());
        assert_eq!(qsa_tokens(10, 8, 4, |_| 0.0), (0..=10).collect::<Vec<_>>());
        // p = 11: 12 visible, three complete blocks for two slots, empty tail
        let u = [0.0f32, 0.0, 0.0];
        assert_eq!(qsa_tokens(11, 8, 4, |b| u[b]), [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(qsa_top_blocks(&[0.0, -0.0, 0.0], 2), [0, 1]);
    }

    #[test]
    fn hyper_connection_with_zero_weights_halves_the_stream_mean() {
        let d = Dims::tiny();
        let syn = Synth::write("twin-hc", d.clone(), false);
        let tw = Qwen4RefTwin::new(&syn.spec, &syn.store, &syn.ples, RefOptions::default())
            .unwrap();
        let (h, s, lr) = (d.h as usize, d.s as usize, d.lr as usize);
        let w = HcW {
            norm: vec![0.0; s * h],
            dn: Mat::from_f32(lr, s * h, &vec![0.0; lr * s * h]),
            up: Mat::from_f32(s * h, lr, &vec![0.0; s * h * lr]),
            inj: Some(Mat::from_f32(s, s * h, &vec![0.0; s * s * h])),
        };
        let x: Vec<f32> = (0..s * h).map(|i| ((i * 7919) % 97) as f32 - 48.0).collect();
        let (mixed, inj) = tw.hc(&w, &x);
        assert_eq!(inj, vec![1.0; s]);
        let xn = group_rmsnorm(&x, &w.norm, h, syn.spec.rms_eps);
        for c in 0..h {
            let want: f32 = (0..s).map(|st| 0.5 * xn[st * h + c]).sum::<f32>() / s as f32;
            assert!((mixed[c] - want).abs() <= 1e-6 * want.abs().max(1.0), "channel {c}");
        }
        // each stream normalised on its own: unit RMS
        for st in 0..s {
            let ms: f64 =
                xn[st * h..(st + 1) * h].iter().map(|&v| v as f64 * v as f64).sum::<f64>() / h as f64;
            assert!((ms - 1.0).abs() < 1e-4, "stream {st}: {ms}");
        }
        syn.cleanup();
    }

    #[test]
    fn delta_rule_first_token_reads_back_the_written_value() {
        // from a zero state: S = k (beta v)^T, so the read is (k . q) beta v
        let mut s = vec![0.0f32; 3 * 2];
        let (q, k, v) = ([1.0f32, 2.0, 0.5], [0.5f32, -1.0, 2.0], [3.0f32, -4.0]);
        let out = gdn_step(&mut s, &q, &k, &v, 0.5, 0.9);
        let kq = 0.5 * 1.0 - 2.0 + 1.0;
        assert_eq!(out, vec![kq * 0.5 * 3.0, kq * 0.5 * -4.0]);
        // a second write under the same key replaces the decayed value by the new one at beta 1
        let mut s2 = s.clone();
        let kk = 0.25 + 1.0 + 4.0;
        let k1: Vec<f32> = k.iter().map(|x| x / (kk as f32).sqrt()).collect();
        let mut s3 = vec![0.0f32; 6];
        gdn_step(&mut s3, &q, &k1, &v, 1.0, 1.0);
        let o = gdn_step(&mut s3, &k1, &k1, &[7.0, 8.0], 1.0, 1.0);
        assert!((o[0] - 7.0).abs() < 1e-5 && (o[1] - 8.0).abs() < 1e-5, "{o:?}");
        // the decay scales the state before the write
        let o2 = gdn_step(&mut s2, &q, &[0.0, 0.0, 0.0], &[0.0, 0.0], 1.0, 0.5);
        assert_eq!(o2, out.iter().map(|x| x * 0.5).collect::<Vec<_>>());
    }

    #[test]
    fn split_experts_equal_fused_experts() {
        // the split checkpoint holds the fused tensors' values cut per expert
        let d = Dims::tiny();
        let fused = Synth::write("twin-fused", d.clone(), false);
        let split = Synth::write("twin-split", Dims { fused: false, ..d.clone() }, false);
        assert!(split.store.find("model.language_model.layers.0.mlp.experts.3.up_proj.weight").is_some());
        assert!(split.store.find("model.language_model.layers.0.mlp.experts.gate_up_proj").is_none());
        let toks = stream(&d, 9, 3);
        let out: Vec<_> = [&fused, &split]
            .iter()
            .map(|syn| {
                let tw = Qwen4RefTwin::new(&syn.spec, &syn.store, &syn.ples, RefOptions::default())
                    .unwrap();
                run_chunks(&tw, &toks, &[4])
            })
            .collect();
        assert!(out[0].iter().flatten().all(|v| v.is_finite()));
        assert_eq!(bits(&out[0]), bits(&out[1]));
        fused.cleanup();
        split.cleanup();
    }

    #[test]
    fn refusals_leave_the_state_unchanged() {
        let d = Dims::tiny();
        let syn = Synth::write("twin-refuse", d.clone(), false);
        // a PLE layer without its n-gram table
        let e = Qwen4RefTwin::new(&syn.spec, &syn.store, &[], RefOptions::default())
            .err()
            .unwrap();
        assert!(e.contains("n-gram table"), "{e}");
        let tw = Qwen4RefTwin::new(&syn.spec, &syn.store, &syn.ples, RefOptions::default())
            .unwrap();
        let mut st = tw.new_state();
        tw.forward(&mut st, &[1, 2, 3]).unwrap();
        let before = st.clone();
        assert!(tw.forward(&mut st, &[4, d.vocab as i32]).is_err());
        assert!(tw.forward(&mut st, &[-1]).is_err());
        assert_eq!(st, before);
        syn.cleanup();
    }

    #[test]
    fn q4_ref_twin_gdn_replay_and_batched_ple_parity() {
        let d = Dims::tiny();
        let syn = Synth::write("q4-lanes-parity", d.clone(), false);
        let tw = Qwen4RefTwin::new(&syn.spec, &syn.store, &syn.ples, RefOptions::default()).unwrap();

        let prompt0 = vec![1i32, 7, 13, 19, 23];
        let prompt1 = vec![2i32, 11, 17, 29];
        let mut st0 = tw.new_state();
        let mut st1 = tw.new_state();
        tw.forward(&mut st0, &prompt0).unwrap();
        tw.forward(&mut st1, &prompt1).unwrap();

        // Draft blocks for mixed slots [4, 2] where lane 0 accepts 3 (a=2) and lane 1 accepts 1 (a=0).
        let drafts0 = vec![5i32, 9, 15, 21];
        let drafts1 = vec![3i32, 12];
        let (a0, w0) = (2u64, 4u64);
        let (a1, w1) = (0u64, 2u64);

        // Solo sequential decode reference over accepted rows
        let mut st0_seq = st0.clone();
        let mut out0_seq = Vec::new();
        for &tok in &drafts0[..=a0 as usize] {
            out0_seq.extend(tw.forward(&mut st0_seq, &[tok]).unwrap());
        }
        let mut st1_seq = st1.clone();
        let mut out1_seq = Vec::new();
        for &tok in &drafts1[..=a1 as usize] {
            out1_seq.extend(tw.forward(&mut st1_seq, &[tok]).unwrap());
        }

        // Speculative GDN replay from saved base state on accepted prefix matches solo K=0 bit-for-bit
        let mut st0_replay = st0.clone();
        let out0_replay = tw.forward(&mut st0_replay, &drafts0[..=a0 as usize]).unwrap();
        let mut st1_replay = st1.clone();
        let out1_replay = tw.forward(&mut st1_replay, &drafts1[..=a1 as usize]).unwrap();
        assert_eq!(st0_replay, st0_seq);
        assert_eq!(st1_replay, st1_seq);
        assert_eq!(
            out0_replay.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>(),
            out0_seq.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            out1_replay.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>(),
            out1_seq.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>()
        );

        // Batched packed PLE lookup at verified offsets + `ple_advance` parity
        let ple = &syn.ples[0];
        let ple_dim = d.pe;
        let mut ctx0_batched = PleContext::new(ple.config());
        ctx0_batched.advance(&prompt0);
        let mut ctx1_batched = PleContext::new(ple.config());
        ctx1_batched.advance(&prompt1);

        let batch_bytes = crate::decisions::q4_ple_batch_bytes(w0 + w1, ple_dim).unwrap() as usize;
        let off0 = crate::core::qwen4::ple_slot_off(0, ple_dim).unwrap() as usize;
        let off1 = crate::core::qwen4::ple_slot_off(w0, ple_dim).unwrap() as usize;
        let bytes0 = crate::decisions::q4_ple_batch_bytes(w0, ple_dim).unwrap() as usize;
        let bytes1 = crate::decisions::q4_ple_batch_bytes(w1, ple_dim).unwrap() as usize;
        let mut packed = vec![0u8; batch_bytes];
        ple.lookup_bf16_bytes(&ctx0_batched, &drafts0, &mut packed[off0..off0 + bytes0]).unwrap();
        ple.lookup_bf16_bytes(&ctx1_batched, &drafts1, &mut packed[off1..off1 + bytes1]).unwrap();

        let mut solo0 = vec![0u8; bytes0];
        let mut solo1 = vec![0u8; bytes1];
        ple.lookup_bf16_bytes(&ctx0_batched, &drafts0, &mut solo0).unwrap();
        ple.lookup_bf16_bytes(&ctx1_batched, &drafts1, &mut solo1).unwrap();
        assert_eq!(&packed[off0..off0 + bytes0], &solo0[..]);
        assert_eq!(&packed[off1..off1 + bytes1], &solo1[..]);

        let adv0 = crate::decisions::q4_ple_advance(a0, w0).unwrap() as usize;
        let adv1 = crate::decisions::q4_ple_advance(a1, w1).unwrap() as usize;
        ctx0_batched.advance(&drafts0[..adv0]);
        ctx1_batched.advance(&drafts1[..adv1]);

        let mut ctx0_solo = PleContext::new(ple.config());
        ctx0_solo.advance(&prompt0);
        for &tok in &drafts0[..=a0 as usize] {
            ctx0_solo.advance(&[tok]);
        }
        let mut ctx1_solo = PleContext::new(ple.config());
        ctx1_solo.advance(&prompt1);
        for &tok in &drafts1[..=a1 as usize] {
            ctx1_solo.advance(&[tok]);
        }
        assert_eq!(ctx0_batched.tokens(), ctx0_solo.tokens());
        assert_eq!(ctx1_batched.tokens(), ctx1_solo.tokens());
        syn.cleanup();
    }
}
