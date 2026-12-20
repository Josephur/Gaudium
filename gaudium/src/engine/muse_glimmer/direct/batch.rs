//! Generalized continuous-batching Direct-SCAL engine for Muse Glimmer 1.5 30B (BF16).
//! Supports ANY lane count `B in 1..=64` and ANY per-lane context `max_ctx in 4096..=8192`
//! (e.g., 4K and 8K), with 100% FP32 attention scores, greedy + temperature/top-k/top-p sampling,
//! and continuous batching (interleaved per-lane prefill + decode) for high-throughput DSpine
//! trajectory generation.
use super::{
    abi::{pin, space, Program, Sig, Texts},
    is_full_layer,
    runtime::{bf16_bits_to_f32, f32_to_bf16_bits, load_h6},
    default_kernels_dir, Result, ATTN_SCALE, HEAD_DIM, HIDDEN, INTER, KV_DIM, N_KV_HEADS, N_LAYERS,
    OUT_MULT, POST_NORM_EPS, QK_SCALE, Q_DIM, RMS_EPS, ROPE_THETA, SLIDING_WINDOW, SOFTCAP,
    SWA_RING, VOCAB, VOCAB_PAD,
};
use crate::{
    dfusion::BatchTeacher,
    model_spec::ModelSpec,
    safetensors::{advise_dontneed, advise_sequential, SafetensorsStore},
    tokenizer::Tokenizer,
};
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    packets::dag::{Node, Operation},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::{
        Coefficients,
        Element::{Bf16, F32, I32},
        Operand::{Input, Output},
        H6_VERSION,
    },
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const UPLOAD_CHUNK: usize = 16 << 20;
const RMS_EPS_BITS: u32 = RMS_EPS.to_bits();
const POST_NORM_EPS_BITS: u32 = POST_NORM_EPS.to_bits();
const QK_SCALE_BITS: u32 = QK_SCALE.to_bits();
const ATTN_SCALE_BITS: u32 = ATTN_SCALE.to_bits();
const OUT_MULT_BITS: u32 = OUT_MULT.to_bits();
const SOFTCAP_BITS: u32 = SOFTCAP.to_bits();

// Reused existing TPC kernel pins
const MG_EMBED_PIN: [u8; 48] = pin("e4708abc0ffcf1410207f57e1d92391dc0313e3158a8d466760cc95b06885b32656db361f98870d23e35cafdc4ce8de9");
const MG_RMSNORM_PIN: [u8; 48] = pin("bbcb3a0101a4f246695fd3a0cd4e77dd7e8fe7a17bb9ca56dd41f2b78428225d4d1fd452f629078cb519940ba697335c");
const MG_POST_NORM_ADD_PIN: [u8; 48] = pin("f98ab843dd2f0bb2e47003bd4bb58d38153e08b33539b71e3489f4460da53407db2b04f828e5218097b0d8075b2cf35e");
const MG_SWIGLU_PIN: [u8; 48] = pin("ad7c615445275c6c775066b7ca8e4be1b9fe5ee7162912b832c47f85ef9b3d3b56b00ff3aa353432e26c55eb03e3fd80");
const MG_LOGIT_SOFTCAP_PIN: [u8; 48] = pin("7ea69c51749a76a545643c2de7d754ef9ae0e012fa28d812434c04d5139d3243a03467ee0b482fb03838b27ee82732be");
const MG_ARGMAX_PIN: [u8; 48] = pin("21a3cf95ecc2ddb054f8704f789a8e5055b3d5829a54b933d81fc85a86455386ff1c4ef0e2ea55c786ad20b46a769d1d");
// Batched per-lane TPC kernel pins
const MG_ATTN_PREP_BATCH_PIN: [u8; 48] = pin("134458925aec34089a3dd1ed0d5df704c8a70654683f6590b51b2dfe72923c77b896886fb7b65807448aa21d9cac2fd6");
const MG_SOFTMAX_BATCH_PIN: [u8; 48] = pin("54566043de35b9d99cedfea340da6c133026f3089155960842cf2f4769dc6f030d8db4cc4f6a2e7b13d67e9e9468631e");
const MG_ATTN_GATE_BATCH_PIN: [u8; 48] = pin("f774cb0c22431dfef73930249c482599a35d19825177681e029e850a5b875e1c36b9af35c7c42bb678ca04813c19b534");

fn bf(b: Span, pitch: u32) -> Bf16Matrix {
    Bf16Matrix::new(b.address(), b.bytes(), pitch)
}

fn dense_nk_op(m: u32, k: u32, n: u32, a: Span, b: Span, c: Span) -> Result<Operation> {
    let g = Gemm::bf16_long_nk(m, k, n, bf(a, k), bf(b, k), bf(c, n))?;
    let g = if m <= 16 {
        g.with_repeated_nk(32768).unwrap_or(g)
    } else {
        g
    };
    Ok(Operation::Gemm(g))
}

fn step_for(total: u32) -> u32 {
    total.div_ceil(24).max(1)
}

fn validate_batch_tpc(
    args: &[g2cf_exec::tpc::Tensor],
    _scalars: &[u32],
    _space: &g2cf_exec::tpc::IndexSpace,
) -> std::result::Result<(), g2cf_exec::packets::PacketError> {
    if args.is_empty() || args.len() > 16 {
        return Err(g2cf_exec::packets::PacketError::Job);
    }
    for v in args {
        if !v.buffer.address().is_multiple_of(CACHE_LINE) {
            return Err(g2cf_exec::packets::PacketError::Job);
        }
    }
    Ok(())
}

fn dyn_prog(
    file: &'static str,
    hash: [u8; 48],
    sp: g2cf_exec::tpc::IndexSpace,
    scalars: Vec<u32>,
    entries: Vec<(g2cf_exec::tpc::Operand, Vec<u32>)>,
) -> Program {
    let ops: &'static [g2cf_exec::tpc::Operand] = Box::leak(entries.iter().map(|(op, _)| *op).collect::<Vec<_>>().into_boxed_slice());
    let dims_vec: Vec<&'static [u32]> = entries
        .into_iter()
        .map(|(_, d)| &*Box::leak(d.into_boxed_slice()))
        .collect();
    let dims: &'static [&'static [u32]] = Box::leak(dims_vec.into_boxed_slice());
    let sc: &'static [u32] = Box::leak(scalars.into_boxed_slice());
    let sig: &'static Sig = Box::leak(Box::new(Sig { ops, dims, space: sp, scalars: sc }));
    Program {
        file,
        spec: g2cf_exec::tpc::KernelSpec {
            text_sha384: hash,
            operands: sig.ops,
            scalar_words: sig.scalars.len(),
            validate: validate_batch_tpc,
        },
        sig,
    }
}

fn batch_programs(lanes: u32, max_ctx: u32) -> [Program; 12] {
    let sb = step_for(lanes);
    let ssm = step_for(32 * lanes);
    [
        dyn_prog(
            "mg_embed_gaudi2.o", MG_EMBED_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![RMS_EPS_BITS],
            vec![(Input(Bf16), vec![HIDDEN, VOCAB_PAD]), (Input(I32), vec![lanes]), (Output(Bf16), vec![HIDDEN, lanes])],
        ),
        dyn_prog(
            "mg_rmsnorm_gaudi2.o", MG_RMSNORM_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![RMS_EPS_BITS, 1],
            vec![(Input(Bf16), vec![HIDDEN, lanes]), (Input(Bf16), vec![HIDDEN]), (Output(Bf16), vec![HIDDEN, lanes])],
        ),
        dyn_prog(
            "mg_rmsnorm_gaudi2.o", MG_RMSNORM_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![RMS_EPS_BITS, 0],
            vec![(Input(Bf16), vec![HIDDEN, lanes]), (Input(Bf16), vec![HIDDEN]), (Output(Bf16), vec![HIDDEN, lanes])],
        ),
        dyn_prog(
            "mg_post_norm_add_gaudi2.o", MG_POST_NORM_ADD_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![POST_NORM_EPS_BITS],
            vec![(Input(Bf16), vec![HIDDEN, lanes]), (Input(Bf16), vec![HIDDEN]), (Input(Bf16), vec![HIDDEN, lanes]), (Output(Bf16), vec![HIDDEN, lanes])],
        ),
        dyn_prog(
            "mg_attn_prep_batch_gaudi2.o", MG_ATTN_PREP_BATCH_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![RMS_EPS_BITS, QK_SCALE_BITS, 1, SWA_RING],
            vec![
                (Input(Bf16), vec![Q_DIM, lanes]),
                (Input(Bf16), vec![2 * KV_DIM, lanes]),
                (Input(I32), vec![lanes]),
                (Input(Bf16), vec![HEAD_DIM, max_ctx]),
                (Input(Bf16), vec![HEAD_DIM, max_ctx]),
                (Output(Bf16), vec![HEAD_DIM, 16, N_KV_HEADS, lanes]),
                (Output(Bf16), vec![HEAD_DIM, SWA_RING, N_KV_HEADS, lanes]),
                (Output(Bf16), vec![HEAD_DIM, SWA_RING, N_KV_HEADS, lanes]),
            ],
        ),
        dyn_prog(
            "mg_attn_prep_batch_gaudi2.o", MG_ATTN_PREP_BATCH_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![RMS_EPS_BITS, QK_SCALE_BITS, 0, 0],
            vec![
                (Input(Bf16), vec![Q_DIM, lanes]),
                (Input(Bf16), vec![2 * KV_DIM, lanes]),
                (Input(I32), vec![lanes]),
                (Input(Bf16), vec![HEAD_DIM, max_ctx]),
                (Input(Bf16), vec![HEAD_DIM, max_ctx]),
                (Output(Bf16), vec![HEAD_DIM, 16, N_KV_HEADS, lanes]),
                (Output(Bf16), vec![HEAD_DIM, max_ctx, N_KV_HEADS, lanes]),
                (Output(Bf16), vec![HEAD_DIM, max_ctx, N_KV_HEADS, lanes]),
            ],
        ),
        dyn_prog(
            "mg_softmax_batch_gaudi2.o", MG_SOFTMAX_BATCH_PIN,
            space([32 * lanes, 1, 1, 1, 1], [ssm, 1, 1, 1, 1]),
            vec![SLIDING_WINDOW, ATTN_SCALE_BITS, SWA_RING],
            vec![
                (Input(F32), vec![SWA_RING, 16, N_KV_HEADS, lanes]),
                (Input(I32), vec![lanes]),
                (Output(Bf16), vec![SWA_RING, 16, N_KV_HEADS, lanes]),
            ],
        ),
        dyn_prog(
            "mg_softmax_batch_gaudi2.o", MG_SOFTMAX_BATCH_PIN,
            space([32 * lanes, 1, 1, 1, 1], [ssm, 1, 1, 1, 1]),
            vec![0, ATTN_SCALE_BITS, 0],
            vec![
                (Input(F32), vec![max_ctx, 16, N_KV_HEADS, lanes]),
                (Input(I32), vec![lanes]),
                (Output(Bf16), vec![max_ctx, 16, N_KV_HEADS, lanes]),
            ],
        ),
        dyn_prog(
            "mg_attn_gate_batch_gaudi2.o", MG_ATTN_GATE_BATCH_PIN,
            space([32, lanes, 1, 1, 1], [32, sb, 1, 1, 1]),
            vec![],
            vec![
                (Input(Bf16), vec![HEAD_DIM, 16, N_KV_HEADS, lanes]),
                (Input(Bf16), vec![Q_DIM, lanes]),
                (Output(Bf16), vec![Q_DIM, lanes]),
            ],
        ),
        dyn_prog(
            "mg_swiglu_bf16_gaudi2.o", MG_SWIGLU_PIN,
            space([INTER / 128, lanes, 1, 1, 1], [INTER / 128, sb, 1, 1, 1]),
            vec![],
            vec![(Input(Bf16), vec![INTER, lanes]), (Input(Bf16), vec![INTER, lanes]), (Output(Bf16), vec![INTER, lanes])],
        ),
        dyn_prog(
            "mg_logit_softcap_gaudi2.o", MG_LOGIT_SOFTCAP_PIN,
            space([VOCAB_PAD / 256, lanes, 1, 1, 1], [VOCAB_PAD / 256, sb, 1, 1, 1]),
            vec![OUT_MULT_BITS, SOFTCAP_BITS],
            vec![(Input(Bf16), vec![VOCAB_PAD, lanes]), (Output(Bf16), vec![VOCAB_PAD, lanes])],
        ),
        dyn_prog(
            "mg_argmax_gaudi2.o", MG_ARGMAX_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![VOCAB as u32],
            vec![(Input(Bf16), vec![VOCAB_PAD, lanes]), (Output(I32), vec![1, lanes])],
        ),
    ]
}

#[derive(Clone, Copy)]
struct BatchLayerSpans {
    in_norm: Span,
    post_attn_norm: Span,
    pre_ff_norm: Span,
    post_ff_norm: Span,
    q_proj: Span,
    kv_proj: Span,
    gate_proj: Span,
    o_proj: Span,
    mlp_gate: Span,
    mlp_up: Span,
    mlp_down: Span,
    k_cache: Span,
    v_cache: Span,
}

#[derive(Clone)]
pub(super) struct BatchLayout {
    pub(super) base: u64,
    pub(super) lanes: u32,
    pub(super) max_ctx: u32,
    pub(super) total_bytes: u64,
    pub(super) weight_bytes: u64,
    pub(super) kv_bytes: u64,
    pub(super) scratch_bytes: u64,
    embed_tokens: Span,
    lm_head: Span,
    final_norm: Span,
    rope_cos: Span,
    rope_sin: Span,
    layers: Vec<BatchLayerSpans>,
    tok_ids: Span,
    cursors: Span,
    res: [Span; 3],
    nrm_a: Span,
    nrm_b: Span,
    q_buf: Span,
    kv_buf: Span,
    gate_buf: Span,
    q_grouped: Span,
    scores_swa: Span,
    probs_swa: Span,
    scores_full: Span,
    probs_full: Span,
    ao_grouped: Span,
    ao_flat: Span,
    o_buf: Span,
    mlp_gate: Span,
    mlp_up: Span,
    mlp_act: Span,
    mlp_down: Span,
    logits_raw: Span,
    logits_out: Span,
    argmax_out: Span,
}

impl BatchLayout {
    pub(super) fn required_hbm_bytes(lanes: u32, max_ctx: u32) -> Result<u64> {
        let dummy = Self::build(0x1001_6000_8000_0000, 256 << 30, lanes, max_ctx)?;
        Ok(dummy.total_bytes.next_multiple_of(4096))
    }

    pub(super) fn build(base: u64, capacity: u64, lanes: u32, max_ctx: u32) -> Result<Self> {
        if !(1..=64).contains(&lanes) {
            return Err(format!("batch lanes must be in 1..=64, got {lanes}").into());
        }
        if !(512..=8_192).contains(&max_ctx) || !max_ctx.is_multiple_of(512) {
            return Err(format!("mg batch max_ctx must be 512..=8192 (mult 512) for lanes > 1 (1-lane supports up to 1048576), got {max_ctx}").into());
        }
        struct Alloc { ar: Arena, base: u64, used: u64 }
        impl Alloc {
            fn take(&mut self, bytes: u64) -> Result<Span> {
                let sp = self.ar.persistent(bytes, CACHE_LINE)?;
                self.used = self.used.max((sp.address() - self.base) + sp.bytes());
                Ok(sp)
            }
        }
        let mut al = Alloc { ar: Arena::hbm(base, capacity)?, base, used: 0 };
        let b = u64::from(lanes);
        let h = u64::from(HIDDEN);
        let q = u64::from(Q_DIM);
        let kv = u64::from(KV_DIM);
        let inter = u64::from(INTER);
        let vpad = u64::from(VOCAB_PAD);
        let dh = u64::from(HEAD_DIM);
        let nkv = u64::from(N_KV_HEADS);
        let ctx = u64::from(max_ctx);
        let ring = u64::from(SWA_RING);

        // 1. Weights + RoPE
        let w0 = al.used;
        let embed_tokens = al.take(vpad * h * 2)?;
        let lm_head = al.take(vpad * h * 2)?;
        let final_norm = al.take(h * 2)?;
        let rope_cos = al.take(ctx * dh * 2)?;
        let rope_sin = al.take(ctx * dh * 2)?;
        let mut lw = Vec::with_capacity(N_LAYERS);
        for _ in 0..N_LAYERS {
            lw.push((
                al.take(h * 2)?,
                al.take(h * 2)?,
                al.take(h * 2)?,
                al.take(h * 2)?,
                al.take(q * h * 2)?,
                al.take(2 * kv * h * 2)?,
                al.take(q * h * 2)?,
                al.take(h * q * 2)?,
                al.take(inter * h * 2)?,
                al.take(inter * h * 2)?,
                al.take(h * inter * 2)?,
            ));
        }
        let weight_bytes = al.used - w0;

        // 2. Per-lane KV caches
        let kv0 = al.used;
        let mut layers = Vec::with_capacity(N_LAYERS);
        for (l, w) in lw.into_iter().enumerate() {
            let kv_len = if is_full_layer(l) { ctx } else { ring };
            let k_cache = al.take(b * nkv * kv_len * dh * 2)?;
            let v_cache = al.take(b * nkv * kv_len * dh * 2)?;
            layers.push(BatchLayerSpans {
                in_norm: w.0,
                post_attn_norm: w.1,
                pre_ff_norm: w.2,
                post_ff_norm: w.3,
                q_proj: w.4,
                kv_proj: w.5,
                gate_proj: w.6,
                o_proj: w.7,
                mlp_gate: w.8,
                mlp_up: w.9,
                mlp_down: w.10,
                k_cache,
                v_cache,
            });
        }
        let kv_bytes = al.used - kv0;

        // 3. Scratch
        let sc0 = al.used;
        let tok_ids = al.take(b * 4)?;
        let cursors = al.take(b * 4)?;
        let res = [al.take(b * h * 2)?, al.take(b * h * 2)?, al.take(b * h * 2)?];
        let nrm_a = al.take(b * h * 2)?;
        let nrm_b = al.take(b * h * 2)?;
        let q_buf = al.take(b * q * 2)?;
        let kv_buf = al.take(b * 2 * kv * 2)?;
        let gate_buf = al.take(b * q * 2)?;
        let q_grouped = al.take(b * nkv * 16 * dh * 2)?;
        let scores_swa = al.take(b * nkv * 16 * ring * 4)?;
        let probs_swa = al.take(b * nkv * 16 * ring * 2)?;
        let scores_full = al.take(b * nkv * 16 * ctx * 4)?;
        let probs_full = al.take(b * nkv * 16 * ctx * 2)?;
        let ao_grouped = al.take(b * nkv * 16 * dh * 2)?;
        let ao_flat = al.take(b * q * 2)?;
        let o_buf = al.take(b * h * 2)?;
        let mlp_gate = al.take(b * inter * 2)?;
        let mlp_up = al.take(b * inter * 2)?;
        let mlp_act = al.take(b * inter * 2)?;
        let mlp_down = al.take(b * h * 2)?;
        let logits_raw = al.take(b * vpad * 2)?;
        let logits_out = al.take(b * vpad * 2)?;
        let argmax_out = al.take(b * 4)?;
        let scratch_bytes = al.used - sc0;

        Ok(Self {
            base,
            lanes,
            max_ctx,
            total_bytes: al.used.next_multiple_of(4096),
            weight_bytes,
            kv_bytes,
            scratch_bytes,
            embed_tokens,
            lm_head,
            final_norm,
            rope_cos,
            rope_sin,
            layers,
            tok_ids,
            cursors,
            res,
            nrm_a,
            nrm_b,
            q_buf,
            kv_buf,
            gate_buf,
            q_grouped,
            scores_swa,
            probs_swa,
            scores_full,
            probs_full,
            ao_grouped,
            ao_flat,
            o_buf,
            mlp_gate,
            mlp_up,
            mlp_act,
            mlp_down,
            logits_raw,
            logits_out,
            argmax_out,
        })
    }

    fn layer_io(&self, layer: usize) -> (Span, Span, Span) {
        (
            self.res[(2 * layer) % 3],
            self.res[(2 * layer + 1) % 3],
            self.res[(2 * layer + 2) % 3],
        )
    }

    fn final_residual(&self) -> Span {
        self.res[(2 * (N_LAYERS - 1) + 2) % 3]
    }

    fn offset(&self, sp: Span) -> u64 {
        sp.address() - self.base
    }
}

fn build_rope_tables_len(max_ctx: u32) -> (Vec<u8>, Vec<u8>) {
    let half = (HEAD_DIM / 2) as usize;
    let ctx = max_ctx as usize;
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        inv_freq.push(1.0_f64 / ROPE_THETA.powf((2 * i) as f64 / f64::from(HEAD_DIM)));
    }
    let mut cos_bytes = Vec::with_capacity(ctx * HEAD_DIM as usize * 2);
    let mut sin_bytes = Vec::with_capacity(ctx * HEAD_DIM as usize * 2);
    for pos in 0..ctx {
        let mut c_row = [0u16; HEAD_DIM as usize];
        let mut s_row = [0u16; HEAD_DIM as usize];
        for i in 0..half {
            let angle = (pos as f64) * inv_freq[i];
            let c = f32_to_bf16_bits(angle.cos() as f32);
            let s = f32_to_bf16_bits(angle.sin() as f32);
            c_row[i] = c;
            c_row[i + half] = c;
            s_row[i] = s;
            s_row[i + half] = s;
        }
        for v in c_row {
            cos_bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in s_row {
            sin_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    (cos_bytes, sin_bytes)
}

fn upload_chunked(session: &mut DagSession, hbm: ResidentBuffer, base: u64, dst: Span, src: &[u8]) -> Result<()> {
    let start_off = dst.address() - base;
    for (i, chunk) in src.chunks(UPLOAD_CHUNK).enumerate() {
        session.upload_range(hbm, start_off + (i * UPLOAD_CHUNK) as u64, chunk)?;
    }
    Ok(())
}

fn upload_padded_vocab(session: &mut DagSession, hbm: ResidentBuffer, base: u64, dst: Span, src: &[u8]) -> Result<()> {
    let expected_src = VOCAB * HIDDEN as usize * 2;
    let expected_dst = VOCAB_PAD as usize * HIDDEN as usize * 2;
    advise_sequential(src);
    let start_off = dst.address() - base;
    for (i, chunk) in src.chunks(UPLOAD_CHUNK).enumerate() {
        session.upload_range(hbm, start_off + (i * UPLOAD_CHUNK) as u64, chunk)?;
        advise_dontneed(chunk);
    }
    if expected_dst > expected_src {
        let zeros = vec![0u8; expected_dst - expected_src];
        session.upload_range(hbm, start_off + expected_src as u64, &zeros)?;
    }
    Ok(())
}

fn require_bf16<'a>(store: &'a SafetensorsStore, key: &str, expected_shape: &[u64]) -> Result<&'a [u8]> {
    let t = store.get(key)?;
    if t.dtype != "BF16" || t.shape.as_slice() != expected_shape {
        return Err(format!("{key}: expected BF16 {expected_shape:?}, found {} {:?}", t.dtype, t.shape).into());
    }
    Ok(store.tensor_bytes(key)?.ok_or_else(|| format!("{key}: unmapped tensor"))?)
}

pub struct BatchEngine {
    session: DagSession,
    owner: crate::engine::direct_owner::Owner,
    hbm: ResidentBuffer,
    layout: BatchLayout,
    embed_dag: PreparedDag,
    layer_dags: Vec<PreparedDag>,
    readout_dag: PreparedDag,
    eos_ids: Vec<u32>,
}

impl BatchEngine {
    pub fn open(
        model_dir: &Path,
        kernels_dir: &Path,
        h6_path: &Path,
        lanes: u32,
        max_ctx: u32,
    ) -> Result<Self> {
        Self::open_with_parent(model_dir, kernels_dir, h6_path, lanes, max_ctx, None)
    }

    fn open_with_parent(
        model_dir: &Path,
        kernels_dir: &Path,
        h6_path: &Path,
        lanes: u32,
        max_ctx: u32,
        parent: Option<u32>,
    ) -> Result<Self> {
        let spec: ModelSpec = crate::engine::model_spec(model_dir)?;
        let eos_ids: Vec<u32> = spec.eos_token_ids.iter().filter_map(|&v| u32::try_from(v).ok()).collect();
        let h6_bytes = load_h6(h6_path)?;
        let coeffs = Coefficients::verify(H6_VERSION, &h6_bytes)?;

        let mut texts = Texts::new();
        let progs = batch_programs(lanes, max_ctx);
        let mut slots = [0usize; 12];
        for (i, p) in progs.into_iter().enumerate() {
            slots[i] = texts.load(p, kernels_dir)?;
        }

        let req_hbm = BatchLayout::required_hbm_bytes(lanes, max_ctx)?;
        let (report, _) = plan_report_batch(lanes, max_ctx)?;
        let owner = crate::engine::direct_owner::Owner::open(model_dir, lanes, &report, parent)?;
        let cfg = crate::engine::direct_owner::stock_config(req_hbm)?;
        let mut session = DagSession::open_stock_sram(cfg)?;
        if std::thread::available_parallelism().map_or(false, |n| n.get() >= 3) {
            let _ = session.set_completion_spin_limit(std::time::Duration::from_millis(10));
        }
        session.install_h6(&coeffs)?;
        let hbm = session.alloc_hbm_aligned(req_hbm, 4096)?;
        let layout = BatchLayout::build(hbm.address(), hbm.bytes(), lanes, max_ctx)?;
        eprintln!(
            "[mg-batch] layout ready: lanes={} max_ctx={} HBM={:.2} GiB (weights={:.2} GiB, kv={:.2} GiB, scratch={:.1} MiB)",
            lanes,
            max_ctx,
            layout.total_bytes as f64 / (1u64 << 30) as f64,
            layout.weight_bytes as f64 / (1u64 << 30) as f64,
            layout.kv_bytes as f64 / (1u64 << 30) as f64,
            layout.scratch_bytes as f64 / (1u64 << 20) as f64,
        );

        let bound = texts.stage(|_, k| {
            let h = session.stage_kernel(&k)?;
            Ok((h, k))
        })?;

        let embed_dag = session.prepare(|b| {
            let args = texts.programs[slots[0]].args(&[layout.embed_tokens, layout.tok_ids, layout.res[0]])?;
            Ok(vec![Node { op: Operation::Tpc(bound.launch(b, slots[0], &args)?), after: vec![] }])
        })?;

        let mut layer_dags = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let ls = &layout.layers[l];
            let (inp, mid, out) = layout.layer_io(l);
            let full = is_full_layer(l);
            let kv_len = if full { max_ctx } else { SWA_RING };
            let (scores, probs, prep_slot, sm_slot) = if full {
                (layout.scores_full, layout.probs_full, slots[5], slots[7])
            } else {
                (layout.scores_swa, layout.probs_swa, slots[4], slots[6])
            };
            let dag = session.prepare_tiled_windows_reusing(&[], |b| {
                let mut nodes: Vec<Node> = Vec::with_capacity(16 + (lanes as usize) * 4);
                let mut push = |op: Operation, after: Vec<usize>| -> usize {
                    let id = nodes.len();
                    nodes.push(Node { op, after });
                    id
                };
                let n_norm = {
                    let args = texts.programs[slots[1]].args(&[inp, ls.in_norm, layout.nrm_a])?;
                    push(Operation::Tpc(bound.launch(b, slots[1], &args)?), vec![])
                };
                let n_q = push(dense_nk_op(lanes, HIDDEN, Q_DIM, layout.nrm_a, ls.q_proj, layout.q_buf)?, vec![n_norm]);
                let n_kv = push(dense_nk_op(lanes, HIDDEN, 512, layout.nrm_a, ls.kv_proj, layout.kv_buf)?, vec![n_norm]);
                let n_gate = push(dense_nk_op(lanes, HIDDEN, Q_DIM, layout.nrm_a, ls.gate_proj, layout.gate_buf)?, vec![n_norm]);
                let n_prep = {
                    let args = texts.programs[prep_slot].args(&[
                        layout.q_buf, layout.kv_buf, layout.cursors, layout.rope_cos, layout.rope_sin,
                        layout.q_grouped, ls.k_cache, ls.v_cache,
                    ])?;
                    push(Operation::Tpc(bound.launch(b, prep_slot, &args)?), vec![n_q, n_kv])
                };

                // Per-lane x per-KV-head MME Q@K^T (100% FP32 scores)
                let q_unit = 16u64 * u64::from(HEAD_DIM) * 2;
                let k_unit = u64::from(kv_len) * u64::from(HEAD_DIM) * 2;
                let sc_unit = 16u64 * u64::from(kv_len) * 4;
                let pr_unit = 16u64 * u64::from(kv_len) * 2;
                let n_heads = u64::from(lanes) * u64::from(N_KV_HEADS);
                // 2-wide MME pipeline (keeps both MME engines saturated while keeping node fan-in <= 3)
                let mut qk_tail = [None::<usize>; 2];
                for h_idx in 0..n_heads {
                    let q_h = layout.q_grouped.subspan(h_idx * q_unit, q_unit)?;
                    let k_h = ls.k_cache.subspan(h_idx * k_unit, k_unit)?;
                    let sc_h = scores.subspan(h_idx * sc_unit, sc_unit)?;
                    let g = Fp32Gemm::new(
                        16, HEAD_DIM, kv_len, BLayout::Nk,
                        bf(q_h, HEAD_DIM), bf(k_h, HEAD_DIM),
                        Fp32Matrix::new(sc_h.address(), sc_h.bytes(), kv_len),
                    )?;
                    let g = g.with_tall_rows().unwrap_or(g);
                    let dep = qk_tail[(h_idx & 1) as usize].unwrap_or(n_prep);
                    qk_tail[(h_idx & 1) as usize] = Some(push(Operation::Fp32(g), vec![dep]));
                }
                let qk_deps: Vec<usize> = qk_tail.into_iter().flatten().collect();

                // Single fused batched softmax across all B * 32 rows
                let n_sm = {
                    let args = texts.programs[sm_slot].args(&[scores, layout.cursors, probs])?;
                    push(Operation::Tpc(bound.launch(b, sm_slot, &args)?), qk_deps)
                };

                // Per-lane x per-KV-head MME P@V (2-wide pipeline)
                let mut pv_tail = [None::<usize>; 2];
                for h_idx in 0..n_heads {
                    let pr_h = probs.subspan(h_idx * pr_unit, pr_unit)?;
                    let v_h = ls.v_cache.subspan(h_idx * k_unit, k_unit)?;
                    let ao_h = layout.ao_grouped.subspan(h_idx * q_unit, q_unit)?;
                    let g = Gemm::bf16(
                        16, kv_len, HEAD_DIM,
                        bf(pr_h, kv_len), bf(v_h, HEAD_DIM), bf(ao_h, HEAD_DIM),
                    )?;
                    let dep = pv_tail[(h_idx & 1) as usize].unwrap_or(n_sm);
                    pv_tail[(h_idx & 1) as usize] = Some(push(Operation::Gemm(g), vec![dep]));
                }
                let mut pv_deps: Vec<usize> = pv_tail.into_iter().flatten().collect();
                pv_deps.push(n_gate);

                let n_agate = {
                    let args = texts.programs[slots[8]].args(&[layout.ao_grouped, layout.gate_buf, layout.ao_flat])?;
                    push(Operation::Tpc(bound.launch(b, slots[8], &args)?), pv_deps)
                };
                let n_o = push(dense_nk_op(lanes, Q_DIM, HIDDEN, layout.ao_flat, ls.o_proj, layout.o_buf)?, vec![n_agate]);
                let n_pa = {
                    let args = texts.programs[slots[3]].args(&[layout.o_buf, ls.post_attn_norm, inp, mid])?;
                    push(Operation::Tpc(bound.launch(b, slots[3], &args)?), vec![n_o])
                };
                let n_ffn = {
                    let args = texts.programs[slots[1]].args(&[mid, ls.pre_ff_norm, layout.nrm_b])?;
                    push(Operation::Tpc(bound.launch(b, slots[1], &args)?), vec![n_pa])
                };
                let n_mg = push(dense_nk_op(lanes, HIDDEN, INTER, layout.nrm_b, ls.mlp_gate, layout.mlp_gate)?, vec![n_ffn]);
                let n_mu = push(dense_nk_op(lanes, HIDDEN, INTER, layout.nrm_b, ls.mlp_up, layout.mlp_up)?, vec![n_ffn]);
                let n_swi = {
                    let args = texts.programs[slots[9]].args(&[layout.mlp_gate, layout.mlp_up, layout.mlp_act])?;
                    push(Operation::Tpc(bound.launch(b, slots[9], &args)?), vec![n_mg, n_mu])
                };
                let n_md = push(dense_nk_op(lanes, INTER, HIDDEN, layout.mlp_act, ls.mlp_down, layout.mlp_down)?, vec![n_swi]);
                let _n_pff = {
                    let args = texts.programs[slots[3]].args(&[layout.mlp_down, ls.post_ff_norm, mid, out])?;
                    push(Operation::Tpc(bound.launch(b, slots[3], &args)?), vec![n_md])
                };
                Ok(nodes)
            }).map_err(|e| format!("batch layer {l} prep: {e}"))?;
            layer_dags.push(dag);
        }

        let readout_dag = session.prepare_tiled_windows_reusing(&[], |b| {
            let n_fn = Node {
                op: Operation::Tpc(bound.launch(
                    b,
                    slots[2],
                    &texts.programs[slots[2]].args(&[layout.final_residual(), layout.final_norm, layout.nrm_a])?,
                )?),
                after: vec![],
            };
            let n_lm = Node {
                op: dense_nk_op(lanes, HIDDEN, VOCAB_PAD, layout.nrm_a, layout.lm_head, layout.logits_raw)?,
                after: vec![0],
            };
            let n_cap = Node {
                op: Operation::Tpc(bound.launch(
                    b,
                    slots[10],
                    &texts.programs[slots[10]].args(&[layout.logits_raw, layout.logits_out])?,
                )?),
                after: vec![1],
            };
            let n_arg = Node {
                op: Operation::Tpc(bound.launch(
                    b,
                    slots[11],
                    &texts.programs[slots[11]].args(&[layout.logits_out, layout.argmax_out])?,
                )?),
                after: vec![2],
            };
            Ok(vec![n_fn, n_lm, n_cap, n_arg])
        }).map_err(|e| format!("batch readout prep: {e}"))?;

        let fp = session.command_footprint();
        eprintln!(
            "[mg-batch] 52-layer DAGs ready (cmd_pages={}, free_pages={}, kernels={})",
            fp.command_pages,
            session.free_command_pages(),
            fp.kernel_windows
        );

        // Upload weights
        let mut uploaded = owner.live.weight_upload();
        let t_up = Instant::now();
        let store = SafetensorsStore::open(model_dir)?;
        let p = &spec.text_prefix;
        let base = layout.base;
        let h = u64::from(HIDDEN);
        let q = u64::from(Q_DIM);
        let kv = u64::from(KV_DIM);
        let inter = u64::from(INTER);
        let v = VOCAB as u64;

        upload_padded_vocab(&mut session, hbm, base, layout.embed_tokens, require_bf16(&store, &format!("{p}embed_tokens.weight"), &[v, h])?)?;
        upload_padded_vocab(&mut session, hbm, base, layout.lm_head, require_bf16(&store, "lm_head.weight", &[v, h])?)?;
        upload_chunked(&mut session, hbm, base, layout.final_norm, require_bf16(&store, &format!("{p}norm.weight"), &[h])?)?;
        let (cos_b, sin_b) = build_rope_tables_len(max_ctx);
        upload_chunked(&mut session, hbm, base, layout.rope_cos, &cos_b)?;
        upload_chunked(&mut session, hbm, base, layout.rope_sin, &sin_b)?;
        uploaded.completed((v * h * 4 + h * 2) as usize);
        for l in 0..N_LAYERS {
            owner.lease.before_program()?;
            let lp = format!("{p}layers.{l}.");
            let ls = &layout.layers[l];
            for (suffix, dst, shape) in [
                ("input_layernorm.weight", ls.in_norm, &[h][..]),
                ("post_attention_layernorm.weight", ls.post_attn_norm, &[h][..]),
                ("pre_feedforward_layernorm.weight", ls.pre_ff_norm, &[h][..]),
                ("post_feedforward_layernorm.weight", ls.post_ff_norm, &[h][..]),
                ("self_attn.q_proj.weight", ls.q_proj, &[q, h][..]),
                ("self_attn.gate_proj.weight", ls.gate_proj, &[q, h][..]),
                ("self_attn.o_proj.weight", ls.o_proj, &[h, q][..]),
                ("mlp.gate_proj.weight", ls.mlp_gate, &[inter, h][..]),
                ("mlp.up_proj.weight", ls.mlp_up, &[inter, h][..]),
                ("mlp.down_proj.weight", ls.mlp_down, &[h, inter][..]),
            ] {
                let bytes = require_bf16(&store, &format!("{lp}{suffix}"), shape)?;
                advise_sequential(bytes);
                upload_chunked(&mut session, hbm, base, dst, bytes)?;
                uploaded.completed(bytes.len());
                advise_dontneed(bytes);
            }
            let kb = require_bf16(&store, &format!("{lp}self_attn.k_proj.weight"), &[kv, h])?;
            let vb = require_bf16(&store, &format!("{lp}self_attn.v_proj.weight"), &[kv, h])?;
            upload_chunked(&mut session, hbm, base, ls.kv_proj.subspan(0, kb.len() as u64)?, kb)?;
            upload_chunked(&mut session, hbm, base, ls.kv_proj.subspan(kb.len() as u64, vb.len() as u64)?, vb)?;
            uploaded.completed(kb.len() + vb.len());
            advise_dontneed(kb);
            advise_dontneed(vb);
        }
        eprintln!("[mg-batch] weights uploaded in {:.2}s", t_up.elapsed().as_secs_f64());

        owner.live.set_phase("idle", "ready");
        Ok(Self {
            session,
            owner,
            hbm,
            layout,
            embed_dag,
            layer_dags,
            readout_dag,
            eos_ids,
        })
    }

    pub fn step_batch(&mut self, tok_ids: &[u32], cursors: &[i32], need_logits: bool) -> Result<()> {
        self.owner.lease.before_program()?;
        let b = self.layout.lanes as usize;
        if tok_ids.len() != b || cursors.len() != b {
            return Err("batch tok_ids/cursors length mismatch".into());
        }
        let mut id_bytes = vec![0u8; b * 4];
        let mut cur_bytes = vec![0u8; b * 4];
        for i in 0..b {
            id_bytes[i * 4..(i + 1) * 4].copy_from_slice(&(tok_ids[i] as i32).to_le_bytes());
            cur_bytes[i * 4..(i + 1) * 4].copy_from_slice(&cursors[i].to_le_bytes());
        }
        self.session.upload_range(self.hbm, self.layout.offset(self.layout.tok_ids), &id_bytes)?;
        self.session.upload_range(self.hbm, self.layout.offset(self.layout.cursors), &cur_bytes)?;
        self.session.run_streamed(&self.embed_dag)?;
        for dag in &self.layer_dags {
            self.session.run_streamed(dag)?;
        }
        if need_logits {
            self.session.run_streamed(&self.readout_dag)?;
        }
        Ok(())
    }

    pub fn argmax_batch(&mut self) -> Result<Vec<u32>> {
        let b = self.layout.lanes as usize;
        let bytes = self.session.download_range(
            self.hbm,
            self.layout.offset(self.layout.argmax_out),
            (b * 4) as u64,
        )?;
        let mut out = Vec::with_capacity(b);
        for i in 0..b {
            out.push(i32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ]) as u32);
        }
        Ok(out)
    }

    pub fn sample_batch(
        &mut self,
        lanes_to_sample: &[(usize, u64)],
        temperature: f32,
        top_k: usize,
        top_p: f32,
    ) -> Result<Vec<(usize, u32)>> {
        let b = self.layout.lanes as usize;
        let vpad = VOCAB_PAD as usize;
        let raw = self.session.download_range(
            self.hbm,
            self.layout.offset(self.layout.logits_out),
            (b * vpad * 2) as u64,
        )?;
        let mut results = vec![(0usize, 0u32); lanes_to_sample.len()];
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(lanes_to_sample.len());
            for &(lane, seed) in lanes_to_sample {
                let row = &raw[lane * vpad * 2..lane * vpad * 2 + VOCAB * 2];
                handles.push(scope.spawn(move || {
                    (lane, sample_bf16_logits(row, temperature, top_k, top_p, seed))
                }));
            }
            for (dst, h) in results.iter_mut().zip(handles) {
                *dst = h.join().expect("sample worker panicked");
            }
        });
        Ok(results)
    }

    pub fn close(mut self) -> Result<()> {
        let _ = self.session.release(self.embed_dag);
        for d in self.layer_dags.drain(..) {
            let _ = self.session.release(d);
        }
        let _ = self.session.release(self.readout_dag);
        self.session.close()?;
        Ok(())
    }
}

fn xorshift64(mut x: u64) -> u64 {
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn sample_bf16_logits(row_bytes: &[u8], temperature: f32, top_k: usize, top_p: f32, seed: u64) -> u32 {
    let inv_t = 1.0f32 / temperature.max(1e-6);
    let mut max_v = f32::NEG_INFINITY;
    let mut vals = Vec::with_capacity(VOCAB);
    for (i, pair) in row_bytes.chunks_exact(2).enumerate() {
        let v = bf16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
        if v.is_finite() {
            if v > max_v {
                max_v = v;
            }
            vals.push((v, i as u32));
        }
    }
    if vals.is_empty() {
        return 0;
    }
    // Filter out entries > 20 temperature-scaled units below max (negligible prob < 2e-9)
    let cutoff = max_v - 20.0 * temperature;
    vals.retain(|&(v, _)| v >= cutoff);
    vals.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    if top_k > 0 && vals.len() > top_k {
        vals.truncate(top_k);
    }
    let mut probs = Vec::with_capacity(vals.len());
    let mut sum = 0.0f64;
    for &(v, id) in &vals {
        let p = f64::from(((v - max_v) * inv_t).exp());
        sum += p;
        probs.push((p, id));
    }
    if top_p > 0.0 && top_p < 1.0 && probs.len() > 1 {
        let target = sum * f64::from(top_p);
        let mut cum = 0.0f64;
        let mut keep = probs.len();
        for (i, &(p, _)) in probs.iter().enumerate() {
            cum += p;
            if cum >= target {
                keep = i + 1;
                break;
            }
        }
        probs.truncate(keep);
        sum = probs.iter().map(|&(p, _)| p).sum();
    }
    let r = (xorshift64(seed) >> 11) as f64 / ((1u64 << 53) as f64);
    let mut target = r * sum;
    for &(p, id) in &probs {
        target -= p;
        if target <= 0.0 {
            return id;
        }
    }
    probs[0].1
}

pub fn serving_bytes_batch(lanes: u32, max_ctx: u32) -> std::result::Result<u64, String> {
    let req = BatchLayout::required_hbm_bytes(lanes, max_ctx).map_err(|e| e.to_string())?;
    crate::engine::direct_owner::stock_total(req)
}

pub(crate) fn plan_report_batch(
    lanes: u32,
    max_ctx: u32,
) -> std::result::Result<(crate::engine::mem_report::MemReport, u64), String> {
    let req = BatchLayout::required_hbm_bytes(lanes, max_ctx).map_err(|e| e.to_string())?;
    let layout = BatchLayout::build(0x1001_6000_8000_0000, req, lanes, max_ctx)
        .map_err(|e| e.to_string())?;
    let mut mem_report = crate::engine::mem_report::MemReport::new();
    mem_report.add(crate::verified::HbmCat::CatWeights, "target-weights", "bf16 weights", layout.weight_bytes);
    mem_report.add(crate::verified::HbmCat::CatKv, "kv-batch", "batched kv caches", layout.kv_bytes);
    mem_report.add(crate::verified::HbmCat::CatScratch, "direct-batch-scratch", "batched activations", layout.scratch_bytes);
    let accounted = mem_report.total_bytes();
    if layout.total_bytes > accounted {
        mem_report.add(crate::verified::HbmCat::CatOther, "layout", "alignment pad", layout.total_bytes - accounted);
    }
    crate::engine::direct_owner::stock_report(mem_report, req)
}

pub struct LaneSampleSpec {
    pub lane: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

impl BatchEngine {
    pub fn sample_batch_per_lane(&mut self, specs: &[LaneSampleSpec]) -> Result<Vec<(usize, u32)>> {
        let b = self.layout.lanes as usize;
        let vpad = VOCAB_PAD as usize;
        let raw = self.session.download_range(
            self.hbm,
            self.layout.offset(self.layout.logits_out),
            (b * vpad * 2) as u64,
        )?;
        let mut results = vec![(0usize, 0u32); specs.len()];
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(specs.len());
            for sp in specs {
                let row = &raw[sp.lane * vpad * 2..sp.lane * vpad * 2 + VOCAB * 2];
                let lane = sp.lane;
                let t = sp.temperature;
                let tk = sp.top_k;
                let tp = sp.top_p;
                let sd = sp.seed;
                handles.push(scope.spawn(move || (lane, sample_bf16_logits(row, t, tk, tp, sd))));
            }
            for (dst, h) in results.iter_mut().zip(handles) {
                *dst = h.join().expect("sample worker panicked");
            }
        });
        Ok(results)
    }

    pub fn hbm_ledger(&self) -> [u64; 5] {
        self.owner.ledger
    }
}

pub struct DirectLaneAdmit {
    pub lane: usize,
    pub prompt: Vec<i32>,
    pub params: crate::engine::GenParams,
}

pub struct DirectLaneStepResult {
    pub tokens: Vec<(usize, i32)>,
    pub dones: Vec<(usize, crate::engine::GenReport)>,
}

struct ServerLane {
    prompt: Vec<u32>,
    params: crate::engine::GenParams,
    generated: Vec<i32>,
    pos: usize,
    started: Instant,
    first_tok_at: Option<Instant>,
    launches: u64,
}

pub struct BatchLaneServer {
    engine: BatchEngine,
    slots: Vec<Option<ServerLane>>,
    eos_ids: Vec<u32>,
    ledger: [u64; 5],
}

impl BatchLaneServer {
    pub fn load(
        cfg: &crate::engine::EngineConfig,
        h6: &Path,
        lanes: u32,
    ) -> std::result::Result<Self, String> {
        Self::load_with_parent(cfg, h6, lanes, None)
    }

    pub(crate) fn load_with_parent(
        cfg: &crate::engine::EngineConfig,
        h6: &Path,
        lanes: u32,
        parent: Option<u32>,
    ) -> std::result::Result<Self, String> {
        let kernels_dir = default_kernels_dir();
        let engine = BatchEngine::open_with_parent(&cfg.model_dir, &kernels_dir, h6, lanes, cfg.max_ctx as u32, parent)
            .map_err(|e| e.to_string())?;
        let eos_ids = engine.eos_ids.clone();
        let ledger = engine.hbm_ledger();
        let slots = (0..lanes as usize).map(|_| None).collect();
        Ok(Self {
            engine,
            slots,
            eos_ids,
            ledger,
        })
    }

    pub fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }

    pub fn clear_all(&mut self) {
        self.engine.owner.clear();
        for s in &mut self.slots {
            *s = None;
        }
    }

    pub fn step_lanes(
        &mut self,
        admits: Vec<DirectLaneAdmit>,
        cancels: &[usize],
    ) -> Result<DirectLaneStepResult> {
        let b = self.slots.len();
        let max_ctx = self.engine.layout.max_ctx as usize;
        let mut dones = Vec::new();

        for &lane in cancels {
            if let Some(st) = self.slots.get_mut(lane).and_then(|s| s.take()) {
                self.engine.owner.retire(lane);
                dones.push((lane, Self::finish_report(&st, false, true)));
            }
        }
        for admit in admits {
            if admit.lane < b {
                self.engine.owner.admit(admit.lane, admit.prompt.len());
                let prompt: Vec<u32> = admit.prompt.into_iter().map(|t| t as u32).collect();
                self.slots[admit.lane] = Some(ServerLane {
                    prompt,
                    params: admit.params,
                    generated: Vec::new(),
                    pos: 0,
                    started: Instant::now(),
                    first_tok_at: None,
                    launches: 0,
                });
            }
        }

        let mut tok_ids = vec![0u32; b];
        let mut cursors = vec![-1i32; b];
        let mut greedy_lanes = Vec::new();
        let mut sample_specs = Vec::new();
        let mut producing_lanes = Vec::new();

        for (i, slot) in self.slots.iter_mut().enumerate() {
            if let Some(st) = slot {
                cursors[i] = st.pos as i32;
                st.launches += 1;
                if st.pos < st.prompt.len() {
                    tok_ids[i] = st.prompt[st.pos];
                    if st.pos + 1 == st.prompt.len() {
                        producing_lanes.push(i);
                    }
                } else {
                    tok_ids[i] = *st.generated.last().unwrap() as u32;
                    producing_lanes.push(i);
                }
            }
        }

        if producing_lanes.is_empty() && cursors.iter().all(|&c| c < 0) {
            self.engine.owner.completed();
            return Ok(DirectLaneStepResult {
                tokens: Vec::new(),
                dones,
            });
        }

        for &i in &producing_lanes {
            let st = self.slots[i].as_ref().unwrap();
            let gen_idx = st.generated.len();
            if st.params.force_tokens.as_ref().is_some_and(|f| gen_idx < f.len()) {
                continue;
            }
            if st.params.temperature <= 0.0 {
                greedy_lanes.push(i);
            } else {
                sample_specs.push(LaneSampleSpec {
                    lane: i,
                    temperature: st.params.temperature,
                    top_k: st.params.top_k as usize,
                    top_p: st.params.top_p,
                    seed: st.params.seed ^ ((i as u64) << 32) ^ (st.pos as u64),
                });
            }
        }

        let need_logits = !greedy_lanes.is_empty() || !sample_specs.is_empty();
        self.engine.step_batch(&tok_ids, &cursors, need_logits)?;

        let mut picked = vec![0u32; b];
        if !greedy_lanes.is_empty() {
            let argmax = self.engine.argmax_batch()?;
            for &i in &greedy_lanes {
                picked[i] = argmax[i];
            }
        }
        if !sample_specs.is_empty() {
            for (lane, tok) in self.engine.sample_batch_per_lane(&sample_specs)? {
                picked[lane] = tok;
            }
        }

        let now = Instant::now();
        let mut tokens = Vec::new();
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let mut finished: Option<(bool, bool)> = None;
            if let Some(st) = slot {
                let produced = st.pos + 1 >= st.prompt.len();
                st.pos += 1;
                self.engine.owner.advanced(i, st.pos, now.duration_since(st.started));
                if produced {
                    let gen_idx = st.generated.len();
                    let tok = if let Some(forced) = st.params.force_tokens.as_ref().and_then(|f| f.get(gen_idx)) {
                        *forced
                    } else {
                        picked[i] as i32
                    };
                    if st.first_tok_at.is_none() {
                        st.first_tok_at = Some(now);
                    }
                    st.generated.push(tok);
                    tokens.push((i, tok));
                    let is_eos = st.params.stop_on_eos
                        && (self.eos_ids.contains(&(tok as u32))
                            || st.params.extra_eos_ids.contains(&tok));
                    if is_eos {
                        finished = Some((true, false));
                    } else if st.generated.len() as u64 >= st.params.max_new || st.pos >= max_ctx {
                        finished = Some((false, false));
                    }
                }
            }
            if let Some((eos, cancelled)) = finished {
                let st = slot.take().unwrap();
                self.engine.owner.retire(i);
                dones.push((i, Self::finish_report(&st, eos, cancelled)));
            }
        }

        self.engine.owner.completed();
        Ok(DirectLaneStepResult { tokens, dones })
    }

    fn finish_report(st: &ServerLane, stopped_by_eos: bool, stopped_by_cancel: bool) -> crate::engine::GenReport {
        let now = Instant::now();
        let ttft_ms = st
            .first_tok_at
            .map(|t| t.duration_since(st.started).as_secs_f64() * 1000.0)
            .unwrap_or_else(|| now.duration_since(st.started).as_secs_f64() * 1000.0);
        let decode_ms = st
            .first_tok_at
            .map(|t| now.duration_since(t).as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let mut r = crate::engine::GenReport::default();
        r.prompt_tokens = st.prompt.len();
        r.generated_tokens = st.generated.clone();
        r.ttft_ms = ttft_ms;
        r.prefill_tok_s = if ttft_ms > 0.0 {
            st.prompt.len() as f64 / (ttft_ms / 1000.0)
        } else {
            0.0
        };
        r.decode_ms = decode_ms;
        r.decode_tok_s = if decode_ms > 0.0 && st.generated.len() > 1 {
            (st.generated.len() - 1) as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        r.ms_per_step = if st.launches > 0 {
            (ttft_ms + decode_ms) / st.launches as f64
        } else {
            0.0
        };
        r.stopped_by_eos = stopped_by_eos;
        r.stopped_by_cancel = stopped_by_cancel;
        r.launches = st.launches;
        r.tokens_per_launch = if st.launches > 0 {
            st.generated.len() as f64 / st.launches as f64
        } else {
            0.0
        };
        r.method = "direct-batch".to_string();
        r
    }

    pub fn close(self) -> Result<()> {
        self.engine.close()
    }
}

#[derive(Clone)]
pub struct BatchPrompt {
    pub id: String,
    pub prompt_ids: Vec<u32>,
    pub max_new: usize,
}

impl BatchPrompt {
    // TODO(rusty-bends-overhaul): every admitted ID names a real embedding,
    // and the prompt leaves room for the first generated token.
    fn validate(&self, max_ctx: usize) -> Result<()> {
        if self.max_new == 0
            || self.prompt_ids.is_empty()
            || self.prompt_ids.len() >= max_ctx
            || self.prompt_ids.iter().any(|&id| id as usize >= VOCAB)
        {
            return Err("invalid Muse Glimmer batch prompt length, token ID or reply limit".into());
        }
        Ok(())
    }
}

pub struct BatchResult {
    pub id: String,
    pub prompt_ids: Vec<u32>,
    pub generated_ids: Vec<u32>,
    pub stopped_by_eos: bool,
}

struct ActiveLane {
    req_idx: usize,
    started: Instant,
    prompt: BatchPrompt,
    generated: Vec<u32>,
    pos: usize,
}

pub struct BatchStats {
    pub completed: usize,
    pub total_prompt_tokens: u64,
    pub total_gen_tokens: u64,
    pub steps: u64,
    pub wall_ms: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn run_continuous_batch(
    engine: &mut BatchEngine,
    prompts: Vec<BatchPrompt>,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    stop_on_eos: bool,
    mut on_done: impl FnMut(&BatchResult) -> Result<()>,
) -> Result<BatchStats> {
    let b = engine.layout.lanes as usize;
    let max_ctx = engine.layout.max_ctx as usize;
    let eos = engine.eos_ids.clone();
    let mut queue = prompts.into_iter().enumerate();
    let mut slots: Vec<Option<ActiveLane>> = (0..b).map(|_| None).collect();
    let mut completed = 0usize;
    let mut total_prompt_tokens = 0u64;
    let mut total_gen_tokens = 0u64;
    let mut steps = 0u64;
    let t0 = Instant::now();

    loop {
        if crate::signals::term_requested() {
            return Err("stop requested during Direct batch".into());
        }
        // Fill empty lanes from queue
        for (i, slot) in slots.iter_mut().enumerate() {
            if slot.is_none() {
                if let Some((req_idx, prompt)) = queue.next() {
                    if !prompt.prompt_ids.is_empty() && prompt.prompt_ids.len() < max_ctx {
                        engine.owner.admit(i, prompt.prompt_ids.len());
                        *slot = Some(ActiveLane {
                            started: Instant::now(),
                            req_idx,
                            prompt,
                            generated: Vec::new(),
                            pos: 0,
                        });
                    }
                }
            }
        }
        if slots.iter().all(|s| s.is_none()) {
            break;
        }

        let mut tok_ids = vec![0u32; b];
        let mut cursors = vec![-1i32; b];
        let mut needs_sample: Vec<(usize, u64)> = Vec::new();
        for (i, slot) in slots.iter().enumerate() {
            if let Some(st) = slot {
                cursors[i] = st.pos as i32;
                if st.pos < st.prompt.prompt_ids.len() {
                    tok_ids[i] = st.prompt.prompt_ids[st.pos];
                    if st.pos + 1 == st.prompt.prompt_ids.len() {
                        needs_sample.push((i, seed ^ ((st.req_idx as u64) << 32) ^ (st.pos as u64)));
                    }
                } else {
                    tok_ids[i] = *st.generated.last().unwrap();
                    needs_sample.push((i, seed ^ ((st.req_idx as u64) << 32) ^ (st.pos as u64)));
                }
            }
        }

        let need_logits = !needs_sample.is_empty();
        engine.step_batch(&tok_ids, &cursors, need_logits)?;
        steps += 1;

        let next_toks: Vec<u32> = if !need_logits {
            vec![0u32; b]
        } else if temperature <= 0.0 {
            engine.argmax_batch()?
        } else {
            let sampled = engine.sample_batch(&needs_sample, temperature, top_k, top_p)?;
            let mut v = vec![0u32; b];
            for (lane, tok) in sampled {
                v[lane] = tok;
            }
            v
        };

        for (i, slot) in slots.iter_mut().enumerate() {
            let mut finished = None;
            if let Some(st) = slot {
                let emitting = st.pos + 1 >= st.prompt.prompt_ids.len();
                st.pos += 1;
                engine.owner.advanced(i, st.pos, st.started.elapsed());
                if emitting {
                    let tok = next_toks[i];
                    st.generated.push(tok);
                    let is_eos = stop_on_eos && eos.contains(&tok);
                    if is_eos || st.generated.len() >= st.prompt.max_new || st.pos >= max_ctx {
                        finished = Some(is_eos);
                    }
                }
            }
            if let Some(is_eos) = finished {
                let st = slot.take().unwrap();
                engine.owner.retire(i);
                total_prompt_tokens += st.prompt.prompt_ids.len() as u64;
                total_gen_tokens += st.generated.len() as u64;
                completed += 1;
                let res = BatchResult {
                    id: st.prompt.id,
                    prompt_ids: st.prompt.prompt_ids,
                    generated_ids: st.generated,
                    stopped_by_eos: is_eos,
                };
                on_done(&res)?;
            }
        }
        engine.owner.completed();
    }

    Ok(BatchStats {
        completed,
        total_prompt_tokens,
        total_gen_tokens,
        steps,
        wall_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

fn parse_ids_file(path: &Path) -> Result<Vec<u32>> {
    let txt = std::fs::read_to_string(path)?;
    let mut ids = Vec::new();
    for tok in txt.split(|c: char| c == ',' || c.is_whitespace()) {
        let s = tok.trim();
        if !s.is_empty() {
            ids.push(s.parse::<u32>()?);
        }
    }
    Ok(ids)
}


/// CLI entrypoint for `gaudium --mg-direct-batch ...` (zero Synapse).
pub fn run_cli(args: &[String]) -> Result<()> {
    let mut df_args = crate::dfusion::Arguments::default();
    let mut model_dir: Option<PathBuf> = None;
    let mut kernels_dir: PathBuf = default_kernels_dir();
    let mut h6_path: Option<PathBuf> = None;
    let mut lanes: u32 = 32;
    let mut max_ctx: u32 = 4096;
    let mut max_new: usize = 256;
    let mut temperature: f32 = 0.0;
    let mut top_p: f32 = 1.0;
    let mut top_k: usize = 0;
    let mut seed: u64 = 42;
    let mut stop_on_eos = true;
    let mut prompts_jsonl: Option<PathBuf> = None;
    let mut prompt_ids_file: Option<PathBuf> = None;
    let mut repeat_prompts: usize = 0;
    let mut out_jsonl: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let next = |i: &mut usize, flag: &str| -> Result<String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}").into())
        };
        match args[i].as_str() {
            "--model" => model_dir = Some(PathBuf::from(next(&mut i, "--model")?)),
            "--kernels" => kernels_dir = PathBuf::from(next(&mut i, "--kernels")?),
            "--h6" | "--mg-direct" => h6_path = Some(PathBuf::from(next(&mut i, "--h6")?)),
            "--lanes" => lanes = next(&mut i, "--lanes")?.parse()?,
            "--max-ctx" => max_ctx = next(&mut i, "--max-ctx")?.parse()?,
            "--max-new" => max_new = next(&mut i, "--max-new")?.parse()?,
            "--temperature" => temperature = next(&mut i, "--temperature")?.parse()?,
            "--top-p" => top_p = next(&mut i, "--top-p")?.parse()?,
            "--top-k" => top_k = next(&mut i, "--top-k")?.parse()?,
            "--seed" => seed = next(&mut i, "--seed")?.parse()?,
            "--no-eos" => stop_on_eos = false,
            "--prompts-jsonl" => prompts_jsonl = Some(PathBuf::from(next(&mut i, "--prompts-jsonl")?)),
            "--prompt-ids-file" => prompt_ids_file = Some(PathBuf::from(next(&mut i, "--prompt-ids-file")?)),
            "--repeat-prompts" => repeat_prompts = next(&mut i, "--repeat-prompts")?.parse()?,
            "--out-jsonl" => out_jsonl = Some(PathBuf::from(next(&mut i, "--out-jsonl")?)),
            flag if flag.starts_with("--dfusion-") => df_args.set(flag, next(&mut i, flag)?)?,
            other => {
                if h6_path.is_none() && !other.starts_with('-') {
                    h6_path = Some(PathBuf::from(other));
                } else {
                    return Err(format!("unknown --mg-direct-batch flag: {other}").into());
                }
            }
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or("--mg-direct-batch requires --model <dir>")?;
    let h6_path = h6_path.ok_or("--mg-direct-batch requires --h6 <path> (or trailing H6 path)")?;
    let tok = std::sync::Arc::new(Tokenizer::from_model_dir(&model_dir)?);

    let mut prompts: Vec<BatchPrompt> = Vec::new();
    if let Some(path) = &prompt_ids_file {
        let ids = parse_ids_file(path)?;
        let count = if repeat_prompts > 0 { repeat_prompts } else { lanes as usize };
        for idx in 0..count {
            prompts.push(BatchPrompt {
                id: format!("req_{idx}"),
                prompt_ids: ids.clone(),
                max_new,
            });
        }
    } else if let Some(path) = &prompts_jsonl {
        let f = File::open(path)?;
        for (idx, line) in BufReader::new(f).lines().enumerate() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (id, ids, limit) = crate::engine::direct_owner::command::prompt(
                trimmed, idx, max_new as u64, VOCAB as u64, u64::from(max_ctx), Some(&tok),
            )?;
            prompts.push(BatchPrompt {
                id,
                prompt_ids: ids.into_iter().map(|v| v as u32).collect(),
                max_new: usize::try_from(limit)?,
            });
        }
    } else {
        return Err("--mg-direct-batch requires --prompts-jsonl <path> or --prompt-ids-file <path>".into());
    }

    for prompt in &prompts {
        prompt.validate(max_ctx as usize)?;
    }
    let mut cfg = crate::engine::EngineConfig::new(model_dir.clone(), kernels_dir.clone());
    cfg.max_ctx = u64::from(max_ctx);
    cfg.lanes = u64::from(lanes);
    let teacher = BatchTeacher::open(df_args, &cfg, Some(tok.clone()))?;
    let mut engine = BatchEngine::open(&model_dir, &kernels_dir, &h6_path, lanes, max_ctx)?;
    let run = (|| -> Result<()> {
        let foreground = teacher.as_ref().map(BatchTeacher::foreground);
        let mut writer = match &out_jsonl {
            Some(p) => Some(BufWriter::new(BatchTeacher::output(teacher.as_ref(), p)?)),
            None => None,
        };

        let stats = run_continuous_batch(
            &mut engine,
            prompts,
            temperature,
            top_k,
            top_p,
            seed,
            stop_on_eos,
            |res| {
                let gen_i32: Vec<i32> = res.generated_ids.iter().map(|&v| v as i32).collect();
                if let Some(t) = &teacher {
                    let prompt = t.prompt(&res.prompt_ids, |v| v as i32);
                    t.observe(&prompt, &gen_i32);
                }
                let text = tok.decode(&gen_i32, false);
                if let Some(w) = writer.as_mut() {
                    writeln!(
                        w,
                        "{{\"id\":{},\"prompt_ids\":{:?},\"generated_ids\":{:?},\"text\":{},\"prompt_tokens\":{},\"generated_tokens\":{},\"stopped_by_eos\":{}}}",
                        crate::json::quote_json(&res.id),
                        res.prompt_ids,
                        res.generated_ids,
                        crate::json::quote_json(&text),
                        res.prompt_ids.len(),
                        res.generated_ids.len(),
                        res.stopped_by_eos,
                    )?;
                    w.flush()?;
                }
                Ok(())
            },
        )?;

        let total_tok = stats.total_prompt_tokens + stats.total_gen_tokens;
        let ms_per_step = if stats.steps > 0 { stats.wall_ms / stats.steps as f64 } else { 0.0 };
        let gen_tok_s = if stats.wall_ms > 0.0 { stats.total_gen_tokens as f64 / (stats.wall_ms * 1e-3) } else { 0.0 };
        let total_tok_s = if stats.wall_ms > 0.0 { total_tok as f64 / (stats.wall_ms * 1e-3) } else { 0.0 };
        eprintln!(
            "[mg-batch] DONE lanes={} max_ctx={} completed={} steps={} ({:.2} ms/step) | prompt_tok={} gen_tok={} wall={:.1}ms | gen={:.1} tok/s total={:.1} tok/s",
            lanes, max_ctx, stats.completed, stats.steps, ms_per_step,
            stats.total_prompt_tokens, stats.total_gen_tokens, stats.wall_ms, gen_tok_s, total_tok_s,
        );
        drop(foreground);
        if let Some(t) = &teacher {
            t.finish(|ids, params| {
                let prompt = BatchPrompt {
                    id: String::new(),
                    prompt_ids: ids.into_iter().map(|id| id as u32).collect(),
                    max_new: params.max_new as usize,
                };
                let mut report = None;
                run_continuous_batch(
                    &mut engine,
                    vec![prompt],
                    params.temperature,
                    params.top_k as usize,
                    params.top_p,
                    params.seed,
                    params.stop_on_eos,
                    |r| {
                        report = Some(crate::engine::GenReport {
                            generated_tokens: r.generated_ids.iter().map(|&t| t as i32).collect(),
                            stopped_by_eos: r.stopped_by_eos,
                            ..Default::default()
                        });
                        Ok(())
                    },
                ).map_err(|e| e.to_string())?;
                report.ok_or_else(|| "missing Direct batch lesson report".to_owned())
            })?;
        }
        Ok(())
    })();
    crate::engine::direct_owner::finish_command(run.map_err(|e| e.to_string()), engine.close())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_prompts_exclude_padding_ids_and_leave_reply_room() {
        let mut prompt = BatchPrompt { id: String::new(), prompt_ids: vec![VOCAB as u32 - 1], max_new: 1 };
        assert!(prompt.validate(2).is_ok());
        assert!(prompt.validate(1).is_err());
        prompt.prompt_ids[0] = VOCAB as u32;
        assert!(prompt.validate(2).is_err());
        prompt.prompt_ids.clear();
        assert!(prompt.validate(2).is_err());
    }

    #[test]
    fn batch_layouts_fit_in_96gb_hbm_for_4k_and_8k() {
        for (lanes, ctx) in [(1, 4096), (16, 4096), (32, 4096), (32, 8192), (64, 4096), (64, 8192)] {
            let req = BatchLayout::required_hbm_bytes(lanes, ctx).unwrap();
            let (report, total) = plan_report_batch(lanes, ctx).unwrap();
            assert_eq!(total, serving_bytes_batch(lanes, ctx).unwrap());
            assert!(report.matches_plan(total));
            assert_eq!(total, req + crate::engine::direct_owner::STOCK_RESERVE);
            assert!(report.totals()[3] > 0);
            assert!(
                req < 70 * (1u64 << 30),
                "lanes={lanes} ctx={ctx} exceeded 70 GiB: {:.2} GiB",
                req as f64 / (1u64 << 30) as f64
            );
        }
    }

    #[test]
    fn batch_dense_and_attention_gemms_build_cleanly() {
        for lanes in [1u32, 16, 32, 64] {
            let mut ar = Arena::hbm(0x1001_6000_8000_0000, 16 << 30).unwrap();
            for (k, n) in [
                (HIDDEN, Q_DIM),
                (HIDDEN, 512),
                (Q_DIM, HIDDEN),
                (HIDDEN, INTER),
                (INTER, HIDDEN),
                (HIDDEN, VOCAB_PAD),
            ] {
                let a = ar.persistent(u64::from(lanes) * u64::from(k) * 2, CACHE_LINE).unwrap();
                let b = ar.persistent(u64::from(n) * u64::from(k) * 2, CACHE_LINE).unwrap();
                let c = ar.persistent(u64::from(lanes) * u64::from(n) * 2, CACHE_LINE).unwrap();
                let op = dense_nk_op(lanes, k, n, a, b, c).unwrap_or_else(|e| panic!("B={lanes} {k}x{n}: {e}"));
                assert!(matches!(op, Operation::Gemm(_)));
            }
        }
        let mut ar = Arena::hbm(0x1001_6000_8000_0000, 16 << 30).unwrap();
        for kv_len in [SWA_RING, 4096, 8192] {
            let q = ar.persistent(16 * u64::from(HEAD_DIM) * 2, CACHE_LINE).unwrap();
            let k = ar.persistent(u64::from(kv_len) * u64::from(HEAD_DIM) * 2, CACHE_LINE).unwrap();
            let sc = ar.persistent(16 * u64::from(kv_len) * 4, CACHE_LINE).unwrap();
            let pr = ar.persistent(16 * u64::from(kv_len) * 2, CACHE_LINE).unwrap();
            let v = ar.persistent(u64::from(kv_len) * u64::from(HEAD_DIM) * 2, CACHE_LINE).unwrap();
            let ao = ar.persistent(16 * u64::from(HEAD_DIM) * 2, CACHE_LINE).unwrap();
            let g_qk = Fp32Gemm::new(
                16, HEAD_DIM, kv_len, BLayout::Nk,
                bf(q, HEAD_DIM), bf(k, HEAD_DIM),
                Fp32Matrix::new(sc.address(), sc.bytes(), kv_len),
            ).unwrap();
            assert!(g_qk.tile_count() <= 64);
            let g_pv = Gemm::bf16(
                16, kv_len, HEAD_DIM,
                bf(pr, kv_len), bf(v, HEAD_DIM), bf(ao, HEAD_DIM),
            ).unwrap();
            assert!(g_pv.tile_count() <= 64);
        }
    }

    #[test]
    fn host_sampler_is_deterministic_and_respects_topk() {
        let mut raw = vec![0u8; VOCAB * 2];
        let set = |buf: &mut [u8], idx: usize, val: f32| {
            let b = f32_to_bf16_bits(val).to_le_bytes();
            buf[idx * 2] = b[0];
            buf[idx * 2 + 1] = b[1];
        };
        for i in 0..VOCAB {
            set(&mut raw, i, -10.0);
        }
        set(&mut raw, 42, 10.0);
        set(&mut raw, 99, 9.5);
        set(&mut raw, 100, 1.0);
        let a = sample_bf16_logits(&raw, 0.7, 2, 0.95, 12345);
        let b = sample_bf16_logits(&raw, 0.7, 2, 0.95, 12345);
        assert_eq!(a, b);
        assert!(a == 42 || a == 99, "got {a}");
    }
}
