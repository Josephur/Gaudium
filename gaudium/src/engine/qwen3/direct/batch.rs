//! Generalized continuous-batching Direct-SCAL engine for Qwen 3.8 27B (BF16).
//! Supports any `lanes in 1..=64` (subject to 96 GiB HBM fit) and `max_ctx in {4096, 8192}`,
//! greedy + parallel host temperature/top-k/top-p sampling, standalone JSONL CLI
//! (`--q3-direct-batch`), and `--serve --parallel N` HTTP multi-lane serving.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::abi::{pin, space, Program, Sig, Texts};
use crate::engine::packer::WeightPacker;
use crate::engine::{EngineConfig, GenParams, GenReport};
use crate::safetensors::SafetensorsStore;
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    packets::dag::{Node, Operation},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::{Coefficients, Element::*, Operand::{Input, Output}, H6_BYTES, H6_VERSION},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};
use crate::dfusion::BatchTeacher;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

type Error = Box<dyn std::error::Error>;
type Result<T> = std::result::Result<T, Error>;

const HIDDEN: u32 = 5120;
const INTER: u32 = 17408;
const VOCAB: u32 = 248_320;
const N_LAYERS: usize = 64;
const QKVZ_DIM: u32 = 16384;
const QKV_DIM: u32 = 10240;
const BA_DIM: u32 = 128;
const GDN_OUT: u32 = 6144;
const GDN_HV: u32 = 48;
const GDN_HVP: u32 = 64;
const GDN_DL: u32 = 128;
const QG_DIM: u32 = 12288;
const KV_DIM: u32 = 1024;
const N_KV_HEADS: u32 = 4;
const HEAD_DIM: u32 = 256;
const GQ: u32 = 6;
const KV_CHUNK: u32 = 4096;
const RMS_EPS_BITS: u32 = 897_988_541; // 1e-6f32.to_bits()

const fn is_full_layer(l: usize) -> bool {
    (l + 1) % 4 == 0
}

// Exact SHA-384 pins from qwen3/direct/catalog.rs
const ADD_NORM_PIN: [u8; 48] = pin("7182392e70ef66bfa9ca88068e017a8394fda0af144706325a3607727417dd89bef6f2e3cc207960541046f1922d955a");
const ATTN_COMBINEX_PIN: [u8; 48] = pin("5064c6b4ad906792520bb75a06dbf96591be8e5e7695e8a8438da4b2d1f85740ca85305fe845a9c88ef7845d3facd6f0");
const ATTN_POST_F32_PIN: [u8; 48] = pin("5b22baf82c03d6598c2d4ead2ca1a741eb693820a3c21948e3439ffee7693606fdbbe8650dc8d32170871f83c827e128");
const ATTN_PREP_PIN: [u8; 48] = pin("29b93d4862ef2f686b620a8681a56ebfa00b05c9ebe37a00b1f353592d41cb5967288ba3f4823c39217d70ddb7754378");
const ATTN_SOFTMAX_CHUNKX_PIN: [u8; 48] = pin("b6ba598921e917a7cff9da93f7aa86927833eada1935a775d27f1080256d5099236345119537f7517f2bedf77d450bfb");
const DIRECT_DF_EMBED_PIN: [u8; 48] = pin("f5e4497ecdbf9f854aba49249b7def6875f543492c9fe7e78d2572926c99baae5e7eb730140df400e3a7dccfb1ff794f");
const DIRECT_DF_MUL_PIN: [u8; 48] = pin("b6aabfe3c9ecaf8ebfa32402c4961d420252ca4c74b1f4ec4b34f5447bd631eb98f8421e606a32b1717f4992d1663cb9");
const DIRECT_SILU_PIN: [u8; 48] = pin("22a0fb90dda7325eac362797a87549a84d97bf114720cea60118adac832b741ed73527abc9c6512e73d955ba8887e8e5");
const GA_ARGMAX_PIN: [u8; 48] = pin("4239fad17da1f63faa088212d7c8e70e0821a12220f489f53ea5de0197f3f788383791373426793d715f7f9e71870ac7");
const GA_RMSNORM_PIN: [u8; 48] = pin("e7cdcda1e4e4f4e10512235a939cd204a83e28a9dbcd7a79ac88aa8305476d0ac884fbb3af7c0db25e74b8e9477c1161");
const GDN_F32S_PIN: [u8; 48] = pin("1dd71af6021f61519ca13deacee913ec947311939c616073067117a5787212f9007a59c8367dd09f697ab7e72361dbeb");
const GDN_GATE_PIN: [u8; 48] = pin("6f544cadf9be6c74a00dc1f56e7a7f19dcf5aa6d22d6f870acbb21b85f6a60dd0b7733c17b90a00ec2816d4e3c758c03");
const GDN_POSTD_PIN: [u8; 48] = pin("bec672981c27dbb04c98164f8abffc6eea7937eeae609561f41e4ae251b22ea4e6f811be177cfa173bd6757d6beb03de");
const GDN_PREPSD_PIN: [u8; 48] = pin("e3561f51ff345cd10557b30d7c06fafd3766c4911a6a1d0662e751ef3c6ab77b5190f473a6a8af562f7ff3476554bf0c");

fn bf(s: Span, pitch: u32) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), pitch)
}

fn bf16_gemm(m: u32, k: u32, n: u32, a: Span, b: Span, c: Span) -> Result<Operation> {
    if k >= 4096 && n.is_multiple_of(512) {
        let g = Gemm::bf16_long_nk(m, k, n, bf(a, k), bf(b, k), bf(c, n))?;
        let g = if m <= 16 { g.with_repeated_nk(32768).unwrap_or(g) } else { g };
        Ok(Operation::Gemm(g))
    } else {
        Ok(Operation::Gemm(Gemm::bf16(m, k, n, bf(a, k), bf(b, n), bf(c, n))?))
    }
}

fn transpose_bf16(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut dst = vec![0u8; rows * cols * 2];
    for r in 0..rows {
        for c in 0..cols {
            let si = (r * cols + c) * 2;
            let di = (c * rows + r) * 2;
            dst[di] = src[si];
            dst[di + 1] = src[si + 1];
        }
    }
    dst
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

fn add_one_bf16(src: &[u8]) -> Vec<u8> {
    let mut dst = Vec::with_capacity(src.len());
    for pair in src.chunks_exact(2) {
        let v = bf16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]])) + 1.0;
        dst.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    dst
}

fn leak_slice<T>(v: Vec<T>) -> &'static [T] {
    Box::leak(v.into_boxed_slice())
}

fn q3_batch_programs(lanes: u32, max_ctx: u32) -> Vec<Program> {
    let nch = max_ctx / KV_CHUNK;
    let nkv_ch = N_KV_HEADS * nch;
    let flat_inter = INTER * lanes;
    let tiles_inter = 136 * lanes;
    let b_tile = lanes.div_ceil(24);
    let inter_tile = tiles_inter.div_ceil(24);

    let mk = |file: &'static str,
              pin_hash: [u8; 48],
              sp: g2cf_exec::tpc::IndexSpace,
              scalars: Vec<u32>,
              ops: Vec<g2cf_exec::tpc::Operand>,
              dims: Vec<&'static [u32]>|
     -> Program {
        let ops_s = leak_slice(ops);
        let dims_s = leak_slice(dims);
        let scal_s = leak_slice(scalars);
        fn ok_validate(
            _: &[g2cf_exec::tpc::Tensor],
            _: &[u32],
            _: &g2cf_exec::tpc::IndexSpace,
        ) -> std::result::Result<(), g2cf_exec::packets::PacketError> {
            Ok(())
        }
        let sig: &'static Sig = Box::leak(Box::new(Sig {
            ops: ops_s,
            dims: dims_s,
            space: sp,
            scalars: scal_s,
        }));
        Program {
            file,
            spec: g2cf_exec::tpc::KernelSpec {
                text_sha384: pin_hash,
                operands: sig.ops,
                scalar_words: sig.scalars.len(),
                validate: ok_validate,
            },
            sig,
        }
    };

    vec![
        // 0: embed
        mk("direct_df_embed_gaudi2.o", DIRECT_DF_EMBED_PIN, space([lanes,1,1,1,1], [b_tile,1,1,1,1]), vec![],
           vec![Input(Bf16), Input(I32), Output(Bf16)],
           vec![leak_slice(vec![HIDDEN, VOCAB]), leak_slice(vec![lanes]), leak_slice(vec![HIDDEN, lanes])]),
        // 1: rmsnorm
        mk("ga_rmsnorm_gaudi2.o", GA_RMSNORM_PIN, space([lanes,1,1,1,1], [b_tile,1,1,1,1]), vec![RMS_EPS_BITS],
           vec![Input(Bf16), Input(Bf16), Output(Bf16)],
           vec![leak_slice(vec![HIDDEN, lanes]), leak_slice(vec![HIDDEN]), leak_slice(vec![HIDDEN, lanes])]),
        // 2: add_norm
        mk("add_norm_gaudi2.o", ADD_NORM_PIN, space([lanes,1,1,1,1], [b_tile,1,1,1,1]), vec![lanes],
           vec![Input(Bf16), Input(Bf16), Input(Bf16), Output(Bf16), Output(Bf16)],
           vec![leak_slice(vec![HIDDEN, lanes]), leak_slice(vec![HIDDEN, lanes]), leak_slice(vec![HIDDEN]), leak_slice(vec![HIDDEN, lanes]), leak_slice(vec![HIDDEN, lanes])]),
        // 3: silu
        mk("direct_silu_gaudi2.o", DIRECT_SILU_PIN, space([tiles_inter,1,1,1,1], [inter_tile,1,1,1,1]), vec![],
           vec![Input(Bf16), Output(Bf16)],
           vec![leak_slice(vec![flat_inter]), leak_slice(vec![flat_inter])]),
        // 4: mul
        mk("direct_df_mul_gaudi2.o", DIRECT_DF_MUL_PIN, space([tiles_inter,1,1,1,1], [inter_tile,1,1,1,1]), vec![],
           vec![Input(Bf16), Input(Bf16), Output(Bf16)],
           vec![leak_slice(vec![flat_inter]), leak_slice(vec![flat_inter]), leak_slice(vec![flat_inter])]),
        // 5: argmax
        mk("ga_argmax_gaudi2.o", GA_ARGMAX_PIN, space([lanes,1,1,1,1], [b_tile,1,1,1,1]), vec![],
           vec![Input(Bf16), Output(I32)],
           vec![leak_slice(vec![VOCAB, lanes]), leak_slice(vec![1, lanes])]),
        // 6: gdn_prep
        mk("gdn_prepsd_gaudi2.o", GDN_PREPSD_PIN, space([80,1,1,1,1], [4,1,1,1,1]), vec![1, 0],
           vec![Input(Bf16), Input(F32), Input(F32), Input(F32), Input(I32), Output(F32), Output(F32), Output(F32), Output(F32), Output(F32)],
           vec![&[QKV_DIM,1], &[QKV_DIM,4], &[QKV_DIM,3,1], &[QKV_DIM], &[1], &[GDN_DL,GDN_HV,1], &[GDN_DL,GDN_HV,1], &[GDN_DL,GDN_HV,1], &[QKV_DIM,3], &[QKV_DIM,3,1]]),
        // 7: gdn_gate
        mk("gdn_gate_gaudi2.o", GDN_GATE_PIN, space([1,1,1,1,1], [1,1,1,1,1]), vec![1],
           vec![Input(Bf16), Input(F32), Input(F32), Output(F32), Output(F32)],
           vec![&[BA_DIM,1], &[GDN_HVP], &[GDN_HVP], &[GDN_HVP,1], &[GDN_HVP,1]]),
        // 8: gdn_f32s
        mk("gdn_f32s_gaudi2.o", GDN_F32S_PIN, space([48,1,1,1,1], [2,1,1,1,1]), vec![1, 0],
           vec![Input(F32), Input(F32), Input(F32), Input(F32), Input(F32), Input(F32), Input(I32), Output(F32), Output(F32), Output(F32)],
           vec![&[64,256,GDN_HV,1], &[GDN_DL,GDN_HV,1], &[GDN_DL,GDN_HV,1], &[GDN_DL,GDN_HV,1], &[GDN_HVP,1], &[GDN_HVP,1], &[1], &[GDN_DL,GDN_HV,1], &[64,256,GDN_HV], &[64,256,GDN_HV,1]]),
        // 9: gdn_post
        mk("gdn_postd_gaudi2.o", GDN_POSTD_PIN, space([48,1,1,1,1], [2,1,1,1,1]), vec![1, 0],
           vec![Input(F32), Input(Bf16), Input(F32), Output(Bf16)],
           vec![&[GDN_DL,GDN_HV,1], &[QKVZ_DIM,1], &[GDN_DL], &[GDN_OUT,1]]),
        // 10: attn_prep
        mk("attn_prep_gaudi2.o", ATTN_PREP_PIN, space([28,1,1,1,1], [2,1,1,1,1]), vec![1, 0, nch, KV_CHUNK],
           vec![Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Input(F32), Input(F32), Input(F32), Input(I32), Output(Bf16), Output(Bf16), Output(Bf16)],
           vec![&[QG_DIM,1], &[KV_DIM,1], &[KV_DIM,1], &[HEAD_DIM], &[HEAD_DIM], leak_slice(vec![128, max_ctx]), leak_slice(vec![128, max_ctx]), &[1], leak_slice(vec![HEAD_DIM, GQ, nkv_ch]), leak_slice(vec![HEAD_DIM, KV_CHUNK, nkv_ch]), leak_slice(vec![HEAD_DIM, KV_CHUNK, nkv_ch])]),
        // 11: attn_softmax
        mk("attn_softmax_chunkx_gaudi2.o", ATTN_SOFTMAX_CHUNKX_PIN, space([GQ, nkv_ch, 1, 1, 1], [1, nkv_ch, 1, 1, 1]), vec![1, nch, KV_CHUNK, 0, 0, 0],
           vec![Input(F32), Input(I32), Output(Bf16), Output(F32)],
           vec![leak_slice(vec![KV_CHUNK, GQ, nkv_ch]), &[1], leak_slice(vec![KV_CHUNK, GQ, nkv_ch]), leak_slice(vec![64, 2, GQ, nkv_ch])]),
        // 12: attn_combine
        mk("attn_combinex_gaudi2.o", ATTN_COMBINEX_PIN, space([GQ, N_KV_HEADS, 1, 1, 1], [1, 1, 1, 1, 1]), vec![nch],
           vec![Input(F32), Input(F32), Output(F32)],
           vec![leak_slice(vec![HEAD_DIM, GQ, nkv_ch]), leak_slice(vec![64, 2, GQ, nkv_ch]), &[HEAD_DIM, GQ, N_KV_HEADS]]),
        // 13: attn_post
        mk("attn_post_f32_gaudi2.o", ATTN_POST_F32_PIN, space([24,1,1,1,1], [1,1,1,1,1]), vec![1],
           vec![Input(F32), Input(Bf16), Output(Bf16)],
           vec![&[HEAD_DIM, GQ, N_KV_HEADS], &[QG_DIM, 1], &[GDN_OUT, 1]]),
    ]
}

struct Q3LayerSpans {
    is_full: bool,
    w_in: Span,
    w_post: Span,
    w_qkvz: Span,
    w_ba: Span,
    conv_w: Span,
    conv_b: Span,
    a_log: Span,
    dt_bias: Span,
    norm_w: Span,
    w_qg: Span,
    w_k: Span,
    w_v: Span,
    qn_w: Span,
    kn_w: Span,
    w_o: Span,
    w_gate: Span,
    w_up: Span,
    w_down: Span,
    s_bank: [Vec<Span>; 2],
    cs_bank: [Vec<Span>; 2],
    k_cache: Vec<Span>,
    v_cache: Vec<Span>,
}

struct Q3BatchLayout {
    base: u64,
    lanes: u32,
    max_ctx: u32,
    nch: u32,
    weight_bytes: u64,
    kv_bytes: u64,
    scratch_bytes: u64,
    total_bytes: u64,
    embed_table: Span,
    w_final: Span,
    w_lm: Span,
    rope_c: Span,
    rope_s: Span,
    zero_slot: Span,
    layers: Vec<Q3LayerSpans>,
    tok_ids: Span,
    cursors: Vec<Span>,
    x_buf: [Span; 3],
    h_buf: [Span; 3],
    delta_buf: [Span; 2],
    qkvz_buf: Span,
    ba_buf: Span,
    qg_buf: Span,
    k_proj_buf: Span,
    v_proj_buf: Span,
    o_in_buf: Span,
    gate_buf: Span,
    up_buf: Span,
    silu_buf: Span,
    mlp_mid_buf: Span,
    logits_out: Span,
    argmax_out: Span,
    gdn_q: Vec<Span>,
    gdn_k: Vec<Span>,
    gdn_v: Vec<Span>,
    gdn_eg: Vec<Span>,
    gdn_beta: Vec<Span>,
    gdn_y: Vec<Span>,
    gdn_s_ckpt: Vec<Span>,
    gdn_cs_ckpt: Vec<Span>,
    attn_qb: Vec<Span>,
    attn_scores: Vec<Span>,
    attn_probs: Vec<Span>,
    attn_stats: Vec<Span>,
    attn_pv: Vec<Span>,
    attn_out: Vec<Span>,
}

impl Q3BatchLayout {
    fn offset(&self, s: Span) -> u64 {
        s.address() - self.base
    }

    fn required_hbm_bytes(lanes: u32, max_ctx: u32) -> Result<u64> {
        let dummy = Self::build(0x1001_6000_8000_0000, 256 << 30, lanes, max_ctx)?;
        Ok(dummy.total_bytes.next_multiple_of(4096))
    }

    fn build(base: u64, capacity: u64, lanes: u32, max_ctx: u32) -> Result<Self> {
        if !(1..=64).contains(&lanes) {
            return Err(format!("q3 batch lanes must be 1..=64, got {lanes}").into());
        }
        if !(KV_CHUNK..=262_144).contains(&max_ctx) || !max_ctx.is_multiple_of(KV_CHUNK) {
            return Err(format!("q3 batch max_ctx must be 4096..=262144 (mult 4096), got {max_ctx}").into());
        }
        let nch = max_ctx / KV_CHUNK;
        let b = u64::from(lanes);
        let h = u64::from(HIDDEN);
        let inter = u64::from(INTER);
        let v = u64::from(VOCAB);
        let nkv_ch = u64::from(N_KV_HEADS * nch);

        struct Alloc {
            ar: Arena,
            base: u64,
            used: u64,
        }
        impl Alloc {
            fn take(&mut self, bytes: u64) -> Result<Span> {
                let sp = self.ar.persistent(bytes, CACHE_LINE)?;
                self.used = self.used.max((sp.address() - self.base) + sp.bytes());
                Ok(sp)
            }
        }
        let mut al = Alloc {
            ar: Arena::hbm(base, capacity)?,
            base,
            used: 0,
        };

        let w0 = al.used;
        let embed_table = al.take(v * h * 2)?;
        let w_final = al.take(h * 2)?;
        let w_lm = al.take(v * h * 2)?;
        let rope_c = al.take(128 * u64::from(max_ctx) * 4)?;
        let rope_s = al.take(128 * u64::from(max_ctx) * 4)?;
        let zero_slot = al.take(4)?;
        let empty = zero_slot;

        let mut layers = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let full = is_full_layer(l);
            let w_in = al.take(h * 2)?;
            let w_post = al.take(h * 2)?;
            let (w_qkvz, w_ba, conv_w, conv_b, a_log, dt_bias, norm_w, w_qg, w_k, w_v, qn_w, kn_w) =
                if full {
                    (
                        empty,
                        empty,
                        empty,
                        empty,
                        empty,
                        empty,
                        empty,
                        al.take(u64::from(QG_DIM) * h * 2)?,
                        al.take(u64::from(KV_DIM) * h * 2)?,
                        al.take(u64::from(KV_DIM) * h * 2)?,
                        al.take(u64::from(HEAD_DIM) * 4)?,
                        al.take(u64::from(HEAD_DIM) * 4)?,
                    )
                } else {
                    (
                        al.take(u64::from(QKVZ_DIM) * h * 2)?,
                        al.take(u64::from(BA_DIM) * h * 2)?,
                        al.take(u64::from(QKV_DIM) * 4 * 4)?,
                        al.take(u64::from(QKV_DIM) * 4)?,
                        al.take(u64::from(GDN_HVP) * 4)?,
                        al.take(u64::from(GDN_HVP) * 4)?,
                        al.take(u64::from(GDN_DL) * 4)?,
                        empty,
                        empty,
                        empty,
                        empty,
                        empty,
                    )
                };
            let w_o = al.take(h * u64::from(GDN_OUT) * 2)?;
            let w_gate = al.take(inter * h * 2)?;
            let w_up = al.take(inter * h * 2)?;
            let w_down = al.take(h * inter * 2)?;
            layers.push(Q3LayerSpans {
                is_full: full,
                w_in,
                w_post,
                w_qkvz,
                w_ba,
                conv_w,
                conv_b,
                a_log,
                dt_bias,
                norm_w,
                w_qg,
                w_k,
                w_v,
                qn_w,
                kn_w,
                w_o,
                w_gate,
                w_up,
                w_down,
                s_bank: [Vec::new(), Vec::new()],
                cs_bank: [Vec::new(), Vec::new()],
                k_cache: Vec::new(),
                v_cache: Vec::new(),
            });
        }
        let weight_bytes = al.used - w0;

        let kv0 = al.used;
        let s_bytes = 64u64 * 256 * u64::from(GDN_HV) * 4;
        let cs_bytes = u64::from(QKV_DIM) * 3 * 4;
        let kv_lane_bytes = u64::from(HEAD_DIM) * u64::from(KV_CHUNK) * nkv_ch * 2;
        for ly in &mut layers {
            if ly.is_full {
                for _ in 0..lanes {
                    ly.k_cache.push(al.take(kv_lane_bytes)?);
                    ly.v_cache.push(al.take(kv_lane_bytes)?);
                }
            } else {
                for bank in 0..2 {
                    for _ in 0..lanes {
                        ly.s_bank[bank].push(al.take(s_bytes)?);
                        ly.cs_bank[bank].push(al.take(cs_bytes)?);
                    }
                }
            }
        }
        let kv_bytes = al.used - kv0;

        let sc0 = al.used;
        let tok_ids = al.take(b * 4)?;
        let mut cursors = Vec::with_capacity(lanes as usize);
        for _ in 0..lanes {
            cursors.push(al.take(4)?);
        }
        let x_buf = [al.take(b * h * 2)?, al.take(b * h * 2)?, al.take(b * h * 2)?];
        let h_buf = [al.take(b * h * 2)?, al.take(b * h * 2)?, al.take(b * h * 2)?];
        let delta_buf = [al.take(b * h * 2)?, al.take(b * h * 2)?];
        let qkvz_buf = al.take(b * u64::from(QKVZ_DIM) * 2)?;
        let ba_buf = al.take(b * u64::from(BA_DIM) * 2)?;
        let qg_buf = al.take(b * u64::from(QG_DIM) * 2)?;
        let k_proj_buf = al.take(b * u64::from(KV_DIM) * 2)?;
        let v_proj_buf = al.take(b * u64::from(KV_DIM) * 2)?;
        let o_in_buf = al.take(b * u64::from(GDN_OUT) * 2)?;
        let gate_buf = al.take(b * inter * 2)?;
        let up_buf = al.take(b * inter * 2)?;
        let silu_buf = al.take(b * inter * 2)?;
        let mlp_mid_buf = al.take(b * inter * 2)?;
        let logits_out = al.take(b * v * 2)?;
        let argmax_out = al.take(b * 4)?;

        let mut take_vec = |bytes: u64| -> Result<Vec<Span>> {
            let mut v = Vec::with_capacity(lanes as usize);
            for _ in 0..lanes {
                v.push(al.take(bytes)?);
            }
            Ok(v)
        };
        let gdn_q = take_vec(u64::from(GDN_DL * GDN_HV) * 4)?;
        let gdn_k = take_vec(u64::from(GDN_DL * GDN_HV) * 4)?;
        let gdn_v = take_vec(u64::from(GDN_DL * GDN_HV) * 4)?;
        let gdn_eg = take_vec(u64::from(GDN_HVP) * 4)?;
        let gdn_beta = take_vec(u64::from(GDN_HVP) * 4)?;
        let gdn_y = take_vec(u64::from(GDN_DL * GDN_HV) * 4)?;
        let gdn_s_ckpt = take_vec(s_bytes)?;
        let gdn_cs_ckpt = take_vec(cs_bytes)?;
        let attn_qb = take_vec(u64::from(HEAD_DIM * GQ) * nkv_ch * 2)?;
        let attn_scores = take_vec(u64::from(KV_CHUNK * GQ) * nkv_ch * 4)?;
        let attn_probs = take_vec(u64::from(KV_CHUNK * GQ) * nkv_ch * 2)?;
        let attn_stats = take_vec(64 * 2 * u64::from(GQ) * nkv_ch * 4)?;
        let attn_pv = take_vec(u64::from(HEAD_DIM * GQ) * nkv_ch * 4)?;
        let attn_out = take_vec(u64::from(HEAD_DIM * GQ * N_KV_HEADS) * 4)?;
        let scratch_bytes = al.used - sc0;

        Ok(Self {
            base,
            lanes,
            max_ctx,
            nch,
            weight_bytes,
            kv_bytes,
            scratch_bytes,
            total_bytes: al.used,
            embed_table,
            w_final,
            w_lm,
            rope_c,
            rope_s,
            zero_slot,
            layers,
            tok_ids,
            cursors,
            x_buf,
            h_buf,
            delta_buf,
            qkvz_buf,
            ba_buf,
            qg_buf,
            k_proj_buf,
            v_proj_buf,
            o_in_buf,
            gate_buf,
            up_buf,
            silu_buf,
            mlp_mid_buf,
            logits_out,
            argmax_out,
            gdn_q,
            gdn_k,
            gdn_v,
            gdn_eg,
            gdn_beta,
            gdn_y,
            gdn_s_ckpt,
            gdn_cs_ckpt,
            attn_qb,
            attn_scores,
            attn_probs,
            attn_stats,
            attn_pv,
            attn_out,
        })
    }
}

pub fn serving_bytes_batch(lanes: u32, max_ctx: u32) -> std::result::Result<u64, String> {
    let req = Q3BatchLayout::required_hbm_bytes(lanes, max_ctx).map_err(|e| e.to_string())?;
    crate::engine::direct_owner::stock_total(req)
}

pub(crate) fn plan_report_batch(
    lanes: u32,
    max_ctx: u32,
) -> std::result::Result<(crate::engine::mem_report::MemReport, u64), String> {
    let req = Q3BatchLayout::required_hbm_bytes(lanes, max_ctx).map_err(|e| e.to_string())?;
    let layout = Q3BatchLayout::build(0x1001_6000_8000_0000, req, lanes, max_ctx)
        .map_err(|e| e.to_string())?;
    let mut mem_report = crate::engine::mem_report::MemReport::new();
    mem_report.add(
        crate::verified::HbmCat::CatWeights,
        "target-weights",
        "qwen3.8 bf16 weights",
        layout.weight_bytes,
    );
    mem_report.add(
        crate::verified::HbmCat::CatKv,
        "kv-gdn-batch",
        "batched kv and gdn states",
        layout.kv_bytes,
    );
    mem_report.add(
        crate::verified::HbmCat::CatScratch,
        "direct-batch-scratch",
        "batched activations",
        layout.scratch_bytes,
    );
    let accounted = mem_report.total_bytes();
    if layout.total_bytes > accounted {
        mem_report.add(
            crate::verified::HbmCat::CatOther,
            "layout",
            "alignment pad",
            layout.total_bytes - accounted,
        );
    }
    crate::engine::direct_owner::stock_report(mem_report, req)
}

pub struct Q3BatchEngine {
    session: DagSession,
    owner: crate::engine::direct_owner::Owner,
    hbm: ResidentBuffer,
    layout: Q3BatchLayout,
    embed_dag: PreparedDag,
    layer_dags: Vec<[Vec<PreparedDag>; 2]>,
    readout_dag: PreparedDag,
    parity: usize,
    pub eos_ids: Vec<u32>,
    zero_s: Vec<u8>,
    zero_cs: Vec<u8>,
}

impl Q3BatchEngine {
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
        let spec = crate::engine::model_spec(model_dir)?;
        let eos_ids: Vec<u32> = spec.eos_token_ids.iter().filter_map(|&x| u32::try_from(x).ok()).collect();

        let mut h6_bytes = Vec::new();
        File::open(h6_path)?.read_to_end(&mut h6_bytes)?;
        if h6_bytes.len() as u64 != H6_BYTES {
            return Err(format!("H6 file {} has {} bytes, expected {H6_BYTES}", h6_path.display(), h6_bytes.len()).into());
        }
        let coeffs = Coefficients::verify(H6_VERSION, &h6_bytes)?;

        let mut texts = Texts::new();
        let progs = q3_batch_programs(lanes, max_ctx);
        let mut slots = [0usize; 14];
        for (i, p) in progs.into_iter().enumerate() {
            slots[i] = texts.load(p, kernels_dir)?;
        }

        let req_bytes = Q3BatchLayout::required_hbm_bytes(lanes, max_ctx)?;
        let (report, _) = plan_report_batch(lanes, max_ctx)?;
        let owner = crate::engine::direct_owner::Owner::open(model_dir, lanes, &report, parent)?;
        let cfg = crate::engine::direct_owner::stock_config(req_bytes)?;
        let mut session = DagSession::open_stock_sram(cfg)?;
        if std::thread::available_parallelism().map_or(false, |n| n.get() >= 3) {
            let _ = session.set_completion_spin_limit(std::time::Duration::from_millis(10));
        }
        session.install_h6(&coeffs)?;
        let hbm = session.alloc_hbm_aligned(req_bytes, 4096)?;
        let layout = Q3BatchLayout::build(hbm.address(), hbm.bytes(), lanes, max_ctx)?;
        eprintln!(
            "[q3-batch] layout ready: lanes={lanes} max_ctx={max_ctx} HBM={:.2} GiB (weights={:.2} GiB, kv+gdn={:.2} GiB, scratch={:.1} MiB)",
            layout.total_bytes as f64 / (1u64 << 30) as f64,
            layout.weight_bytes as f64 / (1u64 << 30) as f64,
            layout.kv_bytes as f64 / (1u64 << 30) as f64,
            layout.scratch_bytes as f64 / (1u64 << 20) as f64,
        );

        let bound = texts.stage(|_, k| {
            let h = session.stage_kernel(&k)?;
            Ok((h, k))
        })?;

        let embed_dag = (|| -> Result<PreparedDag> { session.prepare(|b| {
            let a0 = texts.programs[slots[0]].args(&[layout.embed_table, layout.tok_ids, layout.x_buf[0]])?;
            let a1 = texts.programs[slots[1]].args(&[layout.x_buf[0], layout.layers[0].w_in, layout.h_buf[0]])?;
            Ok(vec![
                Node { op: Operation::Tpc(bound.launch(b, slots[0], &a0)?), after: vec![] },
                Node { op: Operation::Tpc(bound.launch(b, slots[1], &a1)?), after: vec![0] },
            ])
        }).map_err(|e| format!("embed_dag: {e}").into()) })()?;

        let mut layer_dags: Vec<[Vec<PreparedDag>; 2]> = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let build_one = |session: &mut DagSession, parity: usize| -> Result<Vec<PreparedDag>> {
                let ly = &layout.layers[l];
                let b_u = layout.lanes;
                let b_us = b_u as usize;
                let nkv_ch = N_KV_HEADS * layout.nch;
                let x_in = layout.x_buf[l & 1];
                let x_mid = layout.x_buf[2];
                let x_out = layout.x_buf[(l + 1) & 1];
                let h_in = layout.h_buf[l & 1];
                let h_mid = layout.h_buf[2];
                let h_out = layout.h_buf[(l + 1) & 1];
                let mut dags: Vec<PreparedDag> = Vec::new();

                if ly.is_full {
                    // 1. Shared QG, K, V projections
                    dags.push(session.prepare(|_| {
                        Ok(vec![
                            Node { op: bf16_gemm(b_u, HIDDEN, QG_DIM, h_in, ly.w_qg, layout.qg_buf)?, after: vec![] },
                            Node { op: bf16_gemm(b_u, HIDDEN, KV_DIM, h_in, ly.w_k, layout.k_proj_buf)?, after: vec![] },
                            Node { op: bf16_gemm(b_u, HIDDEN, KV_DIM, h_in, ly.w_v, layout.v_proj_buf)?, after: vec![] },
                        ])
                    })?);

                    // 2. Per-lane attention cores:
                    //    - nch <= 2 (4K/8K): pack 2 lanes per DAG (<= 40 nodes/DAG)
                    //    - nch > 2 (12K..256K): split QK and PV into <= 16-GEMM DAGs per lane
                    //      so we never exceed the completion-group SOB window.
                    if layout.nch > 2 {
                        let q_step = u64::from(HEAD_DIM * GQ) * 2;
                        let k_step = u64::from(HEAD_DIM * KV_CHUNK) * 2;
                        let s_step = u64::from(KV_CHUNK * GQ) * 4;
                        let p_step = u64::from(KV_CHUNK * GQ) * 2;
                        let v_step = u64::from(HEAD_DIM * KV_CHUNK) * 2;
                        let pv_step = u64::from(HEAD_DIM * GQ) * 4;
                        for lane in 0..b_us {
                            let qg_col = layout.qg_buf.subspan(lane as u64 * u64::from(QG_DIM) * 2, u64::from(QG_DIM) * 2)?;
                            let k_col = layout.k_proj_buf.subspan(lane as u64 * u64::from(KV_DIM) * 2, u64::from(KV_DIM) * 2)?;
                            let v_col = layout.v_proj_buf.subspan(lane as u64 * u64::from(KV_DIM) * 2, u64::from(KV_DIM) * 2)?;
                            let o_col = layout.o_in_buf.subspan(lane as u64 * u64::from(GDN_OUT) * 2, u64::from(GDN_OUT) * 2)?;
                            dags.push(session.prepare(|binder| {
                                let a_prep = texts.programs[slots[10]].args(&[
                                    qg_col, k_col, v_col, ly.qn_w, ly.kn_w, layout.rope_c, layout.rope_s,
                                    layout.cursors[lane], layout.attn_qb[lane], ly.k_cache[lane], ly.v_cache[lane],
                                ])?;
                                Ok(vec![Node { op: Operation::Tpc(bound.launch(binder, slots[10], &a_prep)?), after: vec![] }])
                            })?);
                            for h0 in (0..nkv_ch as u64).step_by(16) {
                                let h1 = (h0 + 16).min(nkv_ch as u64);
                                dags.push(session.prepare(|_| {
                                    let mut nodes = Vec::with_capacity((h1 - h0) as usize);
                                    for h_idx in h0..h1 {
                                        let q_s = layout.attn_qb[lane].subspan(h_idx * q_step, q_step)?;
                                        let k_s = ly.k_cache[lane].subspan(h_idx * k_step, k_step)?;
                                        let sc_s = layout.attn_scores[lane].subspan(h_idx * s_step, s_step)?;
                                        let g = Fp32Gemm::new(
                                            GQ, HEAD_DIM, KV_CHUNK, BLayout::Nk,
                                            bf(q_s, HEAD_DIM), bf(k_s, HEAD_DIM),
                                            Fp32Matrix::new(sc_s.address(), sc_s.bytes(), KV_CHUNK),
                                        )?;
                                        let after = if nodes.is_empty() { vec![] } else { vec![nodes.len() - 1] };
                                        nodes.push(Node { op: Operation::Fp32(g), after });
                                    }
                                    Ok(nodes)
                                })?);
                            }
                            dags.push(session.prepare(|binder| {
                                let a_sm = texts.programs[slots[11]].args(&[
                                    layout.attn_scores[lane], layout.cursors[lane], layout.attn_probs[lane], layout.attn_stats[lane],
                                ])?;
                                Ok(vec![Node { op: Operation::Tpc(bound.launch(binder, slots[11], &a_sm)?), after: vec![] }])
                            })?);
                            for h0 in (0..nkv_ch as u64).step_by(16) {
                                let h1 = (h0 + 16).min(nkv_ch as u64);
                                dags.push(session.prepare(|_| {
                                    let mut nodes = Vec::with_capacity((h1 - h0) as usize);
                                    for h_idx in h0..h1 {
                                        let pr_s = layout.attn_probs[lane].subspan(h_idx * p_step, p_step)?;
                                        let v_s = ly.v_cache[lane].subspan(h_idx * v_step, v_step)?;
                                        let pv_s = layout.attn_pv[lane].subspan(h_idx * pv_step, pv_step)?;
                                        let g = Fp32Gemm::new(
                                            GQ, KV_CHUNK, HEAD_DIM, BLayout::Kn,
                                            bf(pr_s, KV_CHUNK), bf(v_s, HEAD_DIM),
                                            Fp32Matrix::new(pv_s.address(), pv_s.bytes(), HEAD_DIM),
                                        )?;
                                        let after = if nodes.is_empty() { vec![] } else { vec![nodes.len() - 1] };
                                        nodes.push(Node { op: Operation::Fp32(g), after });
                                    }
                                    Ok(nodes)
                                })?);
                            }
                            dags.push(session.prepare(|binder| {
                                let a_comb = texts.programs[slots[12]].args(&[
                                    layout.attn_pv[lane], layout.attn_stats[lane], layout.attn_out[lane],
                                ])?;
                                let a_post = texts.programs[slots[13]].args(&[
                                    layout.attn_out[lane], qg_col, o_col,
                                ])?;
                                Ok(vec![
                                    Node { op: Operation::Tpc(bound.launch(binder, slots[12], &a_comb)?), after: vec![] },
                                    Node { op: Operation::Tpc(bound.launch(binder, slots[13], &a_post)?), after: vec![0] },
                                ])
                            })?);
                        }
                    } else {
                    for base_lane in (0..b_us).step_by(2) {
                        let end_lane = (base_lane + 2).min(b_us);
                        dags.push(session.prepare(|binder| {
                            let mut nodes: Vec<Node> = Vec::new();
                            let mut push = |op: Operation, after: Vec<usize>| -> usize {
                                let id = nodes.len();
                                nodes.push(Node { op, after });
                                id
                            };
                            for lane in base_lane..end_lane {
                                let qg_col = layout.qg_buf.subspan(lane as u64 * u64::from(QG_DIM) * 2, u64::from(QG_DIM) * 2)?;
                                let k_col = layout.k_proj_buf.subspan(lane as u64 * u64::from(KV_DIM) * 2, u64::from(KV_DIM) * 2)?;
                                let v_col = layout.v_proj_buf.subspan(lane as u64 * u64::from(KV_DIM) * 2, u64::from(KV_DIM) * 2)?;
                                let o_col = layout.o_in_buf.subspan(lane as u64 * u64::from(GDN_OUT) * 2, u64::from(GDN_OUT) * 2)?;

                                let a_prep = texts.programs[slots[10]].args(&[
                                    qg_col, k_col, v_col, ly.qn_w, ly.kn_w, layout.rope_c, layout.rope_s,
                                    layout.cursors[lane], layout.attn_qb[lane], ly.k_cache[lane], ly.v_cache[lane],
                                ])?;
                                let n_prep = push(Operation::Tpc(bound.launch(binder, slots[10], &a_prep)?), vec![]);

                                let q_step = u64::from(HEAD_DIM * GQ) * 2;
                                let k_step = u64::from(HEAD_DIM * KV_CHUNK) * 2;
                                let s_step = u64::from(KV_CHUNK * GQ) * 4;
                                let mut qk_prev = n_prep;
                                for h_idx in 0..nkv_ch as u64 {
                                    let q_s = layout.attn_qb[lane].subspan(h_idx * q_step, q_step)?;
                                    let k_s = ly.k_cache[lane].subspan(h_idx * k_step, k_step)?;
                                    let sc_s = layout.attn_scores[lane].subspan(h_idx * s_step, s_step)?;
                                    let g = Fp32Gemm::new(
                                        GQ, HEAD_DIM, KV_CHUNK, BLayout::Nk,
                                        bf(q_s, HEAD_DIM), bf(k_s, HEAD_DIM),
                                        Fp32Matrix::new(sc_s.address(), sc_s.bytes(), KV_CHUNK),
                                    )?;
                                    qk_prev = push(Operation::Fp32(g), vec![qk_prev]);
                                }

                                let a_sm = texts.programs[slots[11]].args(&[
                                    layout.attn_scores[lane], layout.cursors[lane], layout.attn_probs[lane], layout.attn_stats[lane],
                                ])?;
                                let n_sm = push(Operation::Tpc(bound.launch(binder, slots[11], &a_sm)?), vec![qk_prev]);

                                let p_step = u64::from(KV_CHUNK * GQ) * 2;
                                let v_step = u64::from(HEAD_DIM * KV_CHUNK) * 2;
                                let pv_step = u64::from(HEAD_DIM * GQ) * 4;
                                let mut pv_prev = n_sm;
                                for h_idx in 0..nkv_ch as u64 {
                                    let pr_s = layout.attn_probs[lane].subspan(h_idx * p_step, p_step)?;
                                    let v_s = ly.v_cache[lane].subspan(h_idx * v_step, v_step)?;
                                    let pv_s = layout.attn_pv[lane].subspan(h_idx * pv_step, pv_step)?;
                                    let g = Fp32Gemm::new(
                                        GQ, KV_CHUNK, HEAD_DIM, BLayout::Kn,
                                        bf(pr_s, KV_CHUNK), bf(v_s, HEAD_DIM),
                                        Fp32Matrix::new(pv_s.address(), pv_s.bytes(), HEAD_DIM),
                                    )?;
                                    pv_prev = push(Operation::Fp32(g), vec![pv_prev]);
                                }

                                let a_comb = texts.programs[slots[12]].args(&[
                                    layout.attn_pv[lane], layout.attn_stats[lane], layout.attn_out[lane],
                                ])?;
                                let n_comb = push(Operation::Tpc(bound.launch(binder, slots[12], &a_comb)?), vec![pv_prev]);

                                let a_post = texts.programs[slots[13]].args(&[
                                    layout.attn_out[lane], qg_col, o_col,
                                ])?;
                                push(Operation::Tpc(bound.launch(binder, slots[13], &a_post)?), vec![n_comb]);
                            }
                            Ok(nodes)
                        })?);
                    }
                    }
                } else {
                    let in_b = parity & 1;
                    let out_b = in_b ^ 1;
                    // 1. Shared QKVZ + BA projections
                    dags.push(session.prepare(|_| {
                        Ok(vec![
                            Node { op: bf16_gemm(b_u, HIDDEN, QKVZ_DIM, h_in, ly.w_qkvz, layout.qkvz_buf)?, after: vec![] },
                            Node { op: bf16_gemm(b_u, HIDDEN, BA_DIM, h_in, ly.w_ba, layout.ba_buf)?, after: vec![] },
                        ])
                    })?);

                    // 2. Per-lane GDN recurrence in chunks of 4 lanes (16 nodes/DAG)
                    for base_lane in (0..b_us).step_by(4) {
                        let end_lane = (base_lane + 4).min(b_us);
                        dags.push(session.prepare(|binder| {
                            let mut nodes: Vec<Node> = Vec::new();
                            let mut push = |op: Operation, after: Vec<usize>| -> usize {
                                let id = nodes.len();
                                nodes.push(Node { op, after });
                                id
                            };
                            for lane in base_lane..end_lane {
                                let qkvz_col = layout.qkvz_buf.subspan(lane as u64 * u64::from(QKVZ_DIM) * 2, u64::from(QKVZ_DIM) * 2)?;
                                let qkv_col = layout.qkvz_buf.subspan(lane as u64 * u64::from(QKVZ_DIM) * 2, u64::from(QKV_DIM) * 2)?;
                                let ba_col = layout.ba_buf.subspan(lane as u64 * u64::from(BA_DIM) * 2, u64::from(BA_DIM) * 2)?;
                                let o_col = layout.o_in_buf.subspan(lane as u64 * u64::from(GDN_OUT) * 2, u64::from(GDN_OUT) * 2)?;

                                let a_prep = texts.programs[slots[6]].args(&[
                                    qkv_col, ly.conv_w, ly.cs_bank[in_b][lane], ly.conv_b, layout.zero_slot,
                                    layout.gdn_q[lane], layout.gdn_k[lane], layout.gdn_v[lane],
                                    ly.cs_bank[out_b][lane], layout.gdn_cs_ckpt[lane],
                                ])?;
                                let n_prep = push(Operation::Tpc(bound.launch(binder, slots[6], &a_prep)?), vec![]);

                                let a_gate = texts.programs[slots[7]].args(&[
                                    ba_col, ly.a_log, ly.dt_bias, layout.gdn_eg[lane], layout.gdn_beta[lane],
                                ])?;
                                let n_gate = push(Operation::Tpc(bound.launch(binder, slots[7], &a_gate)?), vec![]);

                                let a_rec = texts.programs[slots[8]].args(&[
                                    ly.s_bank[in_b][lane], layout.gdn_q[lane], layout.gdn_k[lane], layout.gdn_v[lane],
                                    layout.gdn_eg[lane], layout.gdn_beta[lane], layout.zero_slot,
                                    layout.gdn_y[lane], ly.s_bank[out_b][lane], layout.gdn_s_ckpt[lane],
                                ])?;
                                let n_rec = push(Operation::Tpc(bound.launch(binder, slots[8], &a_rec)?), vec![n_prep, n_gate]);

                                let a_post = texts.programs[slots[9]].args(&[
                                    layout.gdn_y[lane], qkvz_col, ly.norm_w, o_col,
                                ])?;
                                push(Operation::Tpc(bound.launch(binder, slots[9], &a_post)?), vec![n_rec]);
                            }
                            Ok(nodes)
                        })?);
                    }
                }

                // 3. Shared O_proj -> add_norm -> MLP -> add_norm (8 nodes)
                dags.push(session.prepare(|binder| {
                    let mut nodes: Vec<Node> = Vec::new();
                    let mut push = |op: Operation, after: Vec<usize>| -> usize {
                        let id = nodes.len();
                        nodes.push(Node { op, after });
                        id
                    };
                    let n_o = push(bf16_gemm(b_u, GDN_OUT, HIDDEN, layout.o_in_buf, ly.w_o, layout.delta_buf[0])?, vec![]);
                    let a_an1 = texts.programs[slots[2]].args(&[x_in, layout.delta_buf[0], ly.w_post, x_mid, h_mid])?;
                    let n_an1 = push(Operation::Tpc(bound.launch(binder, slots[2], &a_an1)?), vec![n_o]);
                    let n_gate = push(bf16_gemm(b_u, HIDDEN, INTER, h_mid, ly.w_gate, layout.gate_buf)?, vec![n_an1]);
                    let n_up = push(bf16_gemm(b_u, HIDDEN, INTER, h_mid, ly.w_up, layout.up_buf)?, vec![n_an1]);
                    let a_silu = texts.programs[slots[3]].args(&[layout.gate_buf, layout.silu_buf])?;
                    let n_silu = push(Operation::Tpc(bound.launch(binder, slots[3], &a_silu)?), vec![n_gate]);
                    let a_mul = texts.programs[slots[4]].args(&[layout.silu_buf, layout.up_buf, layout.mlp_mid_buf])?;
                    let n_mul = push(Operation::Tpc(bound.launch(binder, slots[4], &a_mul)?), vec![n_silu, n_up]);
                    let n_down = push(bf16_gemm(b_u, INTER, HIDDEN, layout.mlp_mid_buf, ly.w_down, layout.delta_buf[1])?, vec![n_mul]);
                    let next_w = if l + 1 < N_LAYERS { layout.layers[l + 1].w_in } else { layout.w_final };
                    let a_an2 = texts.programs[slots[2]].args(&[x_mid, layout.delta_buf[1], next_w, x_out, h_out])?;
                    push(Operation::Tpc(bound.launch(binder, slots[2], &a_an2)?), vec![n_down]);
                    Ok(nodes)
                })?);

                Ok(dags)
            };
            let d0 = build_one(&mut session, 0).map_err(|e| format!("layer {l} p0: {e}"))?;
            let d1 = if is_full_layer(l) {
                Vec::new()
            } else {
                build_one(&mut session, 1).map_err(|e| format!("layer {l} p1: {e}"))?
            };
            layer_dags.push([d0, d1]);
        }

        let readout_dag = session.prepare(|b| {
            let n_lm = bf16_gemm(layout.lanes, HIDDEN, VOCAB, layout.h_buf[N_LAYERS & 1], layout.w_lm, layout.logits_out)?;
            let a_am = texts.programs[slots[5]].args(&[layout.logits_out, layout.argmax_out])?;
            Ok(vec![
                Node { op: n_lm, after: vec![] },
                Node { op: Operation::Tpc(bound.launch(b, slots[5], &a_am)?), after: vec![0] },
            ])
        }).map_err(|e| format!("readout_dag: {e}"))?;

        eprintln!(
            "[q3-batch] 64-layer DAGs ready (free_pages={})",
            session.free_command_pages()
        );

        let mut uploaded = owner.live.weight_upload();
        let t_up = Instant::now();
        let store = SafetensorsStore::open(model_dir)?;
        let packer = WeightPacker::new(&store, &spec);
        let (rc, rs) = packer.build_rope_tables(max_ctx as usize);
        session.upload_range(hbm, layout.offset(layout.rope_c), &rc)?;
        session.upload_range(hbm, layout.offset(layout.rope_s), &rs)?;
        session.upload_range(hbm, layout.offset(layout.zero_slot), &[0u8; 4])?;
        let mut upload = |name: &str, sp: Span| -> Result<()> {
            owner.lease.before_program()?;
            let data = packer.pack_weight(name)?;
            if data.len() as u64 != sp.bytes() {
                return Err(format!("weight {name} size mismatch: packed {} vs span {}", data.len(), sp.bytes()).into());
            }
            if name == "L0_w_in" {
                let adj = add_one_bf16(&data);
                session.upload_range(hbm, layout.offset(sp), &adj)?;
            } else if name.ends_with("_W_ba") {
                let tr = transpose_bf16(&data, BA_DIM as usize, HIDDEN as usize);
                session.upload_range(hbm, layout.offset(sp), &tr)?;
            } else {
                session.upload_range(hbm, layout.offset(sp), &data)?;
            }
            uploaded.completed(data.len());
            Ok(())
        };
        upload("embed_table", layout.embed_table)?;
        upload("w_final", layout.w_final)?;
        upload("W_lm", layout.w_lm)?;

        for (l, ly) in layout.layers.iter().enumerate() {
            let pfx = format!("L{l}_");
            upload(&format!("{pfx}w_in"), ly.w_in)?;
            upload(&format!("{pfx}w_post"), ly.w_post)?;
            if ly.is_full {
                upload(&format!("{pfx}W_qg"), ly.w_qg)?;
                upload(&format!("{pfx}W_k"), ly.w_k)?;
                upload(&format!("{pfx}W_v"), ly.w_v)?;
                upload(&format!("{pfx}qn_w"), ly.qn_w)?;
                upload(&format!("{pfx}kn_w"), ly.kn_w)?;
            } else {
                upload(&format!("{pfx}W_qkvz"), ly.w_qkvz)?;
                upload(&format!("{pfx}W_ba"), ly.w_ba)?;
                upload(&format!("{pfx}conv_w"), ly.conv_w)?;
                upload(&format!("{pfx}conv_b"), ly.conv_b)?;
                upload(&format!("{pfx}A_log"), ly.a_log)?;
                upload(&format!("{pfx}dt_bias"), ly.dt_bias)?;
                upload(&format!("{pfx}norm_w"), ly.norm_w)?;
            }
            upload(&format!("{pfx}W_o"), ly.w_o)?;
            upload(&format!("{pfx}W_gate"), ly.w_gate)?;
            upload(&format!("{pfx}W_up"), ly.w_up)?;
            upload(&format!("{pfx}W_down"), ly.w_down)?;
        }
        eprintln!("[q3-batch] weights uploaded in {:.2}s", t_up.elapsed().as_secs_f64());

        let zero_s = vec![0u8; (64u64 * 256 * u64::from(GDN_HV) * 4) as usize];
        let zero_cs = vec![0u8; (u64::from(QKV_DIM) * 3 * 4) as usize];

        owner.live.set_phase("idle", "ready");
        let mut eng = Self {
            session,
            owner,
            hbm,
            layout,
            embed_dag,
            layer_dags,
            readout_dag,
            parity: 0,
            eos_ids,
            zero_s,
            zero_cs,
        };
        for lane in 0..lanes as usize {
            eng.reset_lane(lane)?;
        }
        Ok(eng)
    }

    pub fn reset_lane(&mut self, lane: usize) -> Result<()> {
        let p = self.parity & 1;
        for ly in &self.layout.layers {
            if !ly.is_full {
                self.session
                    .upload_range(self.hbm, self.layout.offset(ly.s_bank[p][lane]), &self.zero_s)?;
                self.session
                    .upload_range(self.hbm, self.layout.offset(ly.cs_bank[p][lane]), &self.zero_cs)?;
            }
        }
        Ok(())
    }

    pub fn step_batch(&mut self, tok_ids: &[u32], cursors: &[i32], need_logits: bool) -> Result<()> {
        self.owner.lease.before_program()?;
        let b = self.layout.lanes as usize;
        assert_eq!(tok_ids.len(), b);
        assert_eq!(cursors.len(), b);
        let mut id_bytes = Vec::with_capacity(b * 4);
        for &t in tok_ids {
            id_bytes.extend_from_slice(&(t as i32).to_le_bytes());
        }
        self.session
            .upload_range(self.hbm, self.layout.offset(self.layout.tok_ids), &id_bytes)?;
        for (i, &c) in cursors.iter().enumerate() {
            let v = c.max(0).to_le_bytes();
            self.session
                .upload_range(self.hbm, self.layout.offset(self.layout.cursors[i]), &v)?;
        }
        self.session.run_streamed(&self.embed_dag)?;
        let p = self.parity & 1;
        for l in 0..N_LAYERS {
            let bank = if is_full_layer(l) { 0 } else { p };
            for dag in &self.layer_dags[l][bank] {
                self.session.run_streamed(dag)?;
            }
        }
        self.parity ^= 1;
        if need_logits {
            self.session.run_streamed(&self.readout_dag)?;
        }
        Ok(())
    }

    pub fn argmax_batch(&mut self) -> Result<Vec<u32>> {
        let b = self.layout.lanes as usize;
        let raw = self.session.download_range(
            self.hbm,
            self.layout.offset(self.layout.argmax_out),
            (b * 4) as u64,
        )?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
            .collect())
    }

    pub fn sample_batch_per_lane(&mut self, specs: &[Q3SampleSpec]) -> Result<Vec<(usize, u32)>> {
        let b = self.layout.lanes as usize;
        let v = VOCAB as usize;
        let raw = self.session.download_range(
            self.hbm,
            self.layout.offset(self.layout.logits_out),
            (b * v * 2) as u64,
        )?;
        let mut results = vec![(0usize, 0u32); specs.len()];
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(specs.len());
            for sp in specs {
                let row = &raw[sp.lane * v * 2..(sp.lane + 1) * v * 2];
                let (lane, t, tk, tp, sd) = (sp.lane, sp.temperature, sp.top_k, sp.top_p, sp.seed);
                handles.push(scope.spawn(move || (lane, sample_bf16_logits(row, t, tk, tp, sd))));
            }
            for (dst, h) in results.iter_mut().zip(handles) {
                *dst = h.join().expect("q3 sample worker panicked");
            }
        });
        Ok(results)
    }

    pub fn hbm_ledger(&self) -> [u64; 5] {
        self.owner.ledger
    }

    pub fn close(mut self) -> Result<()> {
        let _ = self.session.release(self.embed_dag);
        for [d0, d1] in self.layer_dags.drain(..) {
            for d in d0 { let _ = self.session.release(d); }
            for d in d1 { let _ = self.session.release(d); }
        }
        let _ = self.session.release(self.readout_dag);
        self.session.close()?;
        Ok(())
    }
}

pub struct Q3SampleSpec {
    pub lane: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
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
    let mut vals = Vec::with_capacity(VOCAB as usize);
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

pub struct Q3LaneAdmit {
    pub lane: usize,
    pub prompt: Vec<i32>,
    pub params: GenParams,
}

pub struct Q3LaneStepResult {
    pub tokens: Vec<(usize, i32)>,
    pub dones: Vec<(usize, GenReport)>,
}

struct ServerLane {
    prompt: Vec<u32>,
    params: GenParams,
    generated: Vec<i32>,
    pos: usize,
    started: Instant,
    first_tok_at: Option<Instant>,
    launches: u64,
}

pub struct Q3BatchLaneServer {
    engine: Q3BatchEngine,
    slots: Vec<Option<ServerLane>>,
    eos_ids: Vec<u32>,
    ledger: [u64; 5],
}

impl Q3BatchLaneServer {
    pub fn open(cfg: &EngineConfig, h6: &Path, lanes: u32) -> std::result::Result<Self, String> {
        Self::open_with_parent(cfg, h6, lanes, None)
    }

    pub(crate) fn open_with_parent(
        cfg: &crate::engine::EngineConfig,
        h6: &Path,
        lanes: u32,
        parent: Option<u32>,
    ) -> std::result::Result<Self, String> {
        let engine = Q3BatchEngine::open_with_parent(&cfg.model_dir, &cfg.kernels_dir, h6, lanes, cfg.max_ctx as u32, parent)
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
        admits: Vec<Q3LaneAdmit>,
        cancels: &[usize],
    ) -> Result<Q3LaneStepResult> {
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
                self.engine.reset_lane(admit.lane)?;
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
        let mut producing = Vec::new();
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if let Some(st) = slot {
                cursors[i] = st.pos as i32;
                st.launches += 1;
                if st.pos < st.prompt.len() {
                    tok_ids[i] = st.prompt[st.pos];
                    if st.pos + 1 == st.prompt.len() {
                        producing.push(i);
                    }
                } else {
                    tok_ids[i] = *st.generated.last().unwrap() as u32;
                    producing.push(i);
                }
            }
        }
        if producing.is_empty() && cursors.iter().all(|&c| c < 0) {
            self.engine.owner.completed();
            return Ok(Q3LaneStepResult { tokens: Vec::new(), dones });
        }
        for &i in &producing {
            let st = self.slots[i].as_ref().unwrap();
            let gi = st.generated.len();
            if st.params.force_tokens.as_ref().is_some_and(|f| gi < f.len()) {
                continue;
            }
            if st.params.temperature <= 0.0 {
                greedy_lanes.push(i);
            } else {
                sample_specs.push(Q3SampleSpec {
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
            let am = self.engine.argmax_batch()?;
            for &i in &greedy_lanes {
                picked[i] = am[i];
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
                    let gi = st.generated.len();
                    let tok = if let Some(forced) = st.params.force_tokens.as_ref().and_then(|f| f.get(gi)) {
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
        Ok(Q3LaneStepResult { tokens, dones })
    }

    fn finish_report(st: &ServerLane, stopped_by_eos: bool, stopped_by_cancel: bool) -> GenReport {
        let now = Instant::now();
        let ttft_ms = st
            .first_tok_at
            .map(|t| t.duration_since(st.started).as_secs_f64() * 1000.0)
            .unwrap_or_else(|| now.duration_since(st.started).as_secs_f64() * 1000.0);
        let decode_ms = st
            .first_tok_at
            .map(|t| now.duration_since(t).as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let mut r = GenReport::default();
        r.prompt_tokens = st.prompt.len();
        r.generated_tokens = st.generated.clone();
        r.ttft_ms = ttft_ms;
        r.prefill_tok_s = if ttft_ms > 0.0 { st.prompt.len() as f64 / (ttft_ms / 1000.0) } else { 0.0 };
        r.decode_ms = decode_ms;
        r.decode_tok_s = if decode_ms > 0.0 && st.generated.len() > 1 {
            (st.generated.len() - 1) as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        r.ms_per_step = if st.launches > 0 { (ttft_ms + decode_ms) / st.launches as f64 } else { 0.0 };
        r.stopped_by_eos = stopped_by_eos;
        r.stopped_by_cancel = stopped_by_cancel;
        r.launches = st.launches;
        r.tokens_per_launch = if st.launches > 0 { st.generated.len() as f64 / st.launches as f64 } else { 0.0 };
        r.method = "q3-direct-batch".to_string();
        r
    }

    pub fn close(self) -> Result<()> {
        self.engine.close()
    }
}

pub fn run_cli(args: &[String]) -> std::result::Result<(), String> {
    crate::signals::run_direct_command(|| run_guarded(args))
}

fn run_guarded(args: &[String]) -> std::result::Result<(), String> {
    let mut df_args = crate::dfusion::Arguments::default();
    let mut model_dir: Option<PathBuf> = None;
    let mut kernels_dir: Option<PathBuf> = None;
    let mut h6_path: Option<PathBuf> = None;
    let mut prompts_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut lanes: u32 = 16;
    let mut max_ctx: u32 = 4096;
    let mut max_new: u64 = 128;
    let mut temperature: f32 = 0.0;
    let mut top_k: u64 = 0;
    let mut top_p: f32 = 1.0;
    let mut seed: u64 = 42;
    let mut stop_on_eos = true;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> std::result::Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match a {
            "--model" => model_dir = Some(PathBuf::from(next(&mut i, a)?)),
            "--kernels" => kernels_dir = Some(PathBuf::from(next(&mut i, a)?)),
            "--h6" => h6_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--prompts" => prompts_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--out" => out_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--lanes" | "--parallel" => lanes = next(&mut i, a)?.parse().map_err(|e| format!("bad lanes: {e}"))?,
            "--max-ctx" => max_ctx = next(&mut i, a)?.parse().map_err(|e| format!("bad max-ctx: {e}"))?,
            "--max-new" => max_new = next(&mut i, a)?.parse().map_err(|e| format!("bad max-new: {e}"))?,
            "--temperature" => temperature = next(&mut i, a)?.parse().map_err(|e| format!("bad temperature: {e}"))?,
            "--top-k" => top_k = next(&mut i, a)?.parse().map_err(|e| format!("bad top-k: {e}"))?,
            "--top-p" => top_p = next(&mut i, a)?.parse().map_err(|e| format!("bad top-p: {e}"))?,
            "--seed" => seed = next(&mut i, a)?.parse().map_err(|e| format!("bad seed: {e}"))?,
            "--no-eos" => stop_on_eos = false,
            flag if flag.starts_with("--dfusion-") => df_args.set(flag, next(&mut i, flag)?)?,
            _ => return Err(format!("unknown --q3-direct-batch option: {a}")),
        }
        i += 1;
    }
    let model_dir = model_dir.ok_or("--q3-direct-batch requires --model <dir>")?;
    let kernels_dir = kernels_dir.ok_or("--q3-direct-batch requires --kernels <dir>")?;
    let h6_path = h6_path.ok_or("--q3-direct-batch requires --h6 <path>")?;

    let mut reqs: Vec<(String, Vec<i32>, u64)> = Vec::new();
    if let Some(ref p) = prompts_path {
        let f = File::open(p).map_err(|e| format!("open {}: {e}", p.display()))?;
        for (idx, line) in BufReader::new(f).lines().enumerate() {
            let line = line.map_err(|e| e.to_string())?;
            if line.trim().is_empty() {
                continue;
            }
            reqs.push(crate::engine::direct_owner::command::prompt(
                &line, idx, max_new, VOCAB as u64, u64::from(max_ctx), None,
            )?);
        }
    } else {
        for r in 0..lanes as usize {
            reqs.push((format!("bench_{r}"), vec![785, 6722, 315, 9625, 374], max_new));
        }
    }

    let mut cfg = EngineConfig::new(model_dir, kernels_dir);
    cfg.max_ctx = u64::from(max_ctx);
    cfg.lanes = u64::from(lanes);
    let teacher = BatchTeacher::open(df_args, &cfg, None)?;
    let mut srv = Q3BatchLaneServer::open(&cfg, &h6_path, lanes)?;
    let run = (|| -> std::result::Result<(), String> {
        let mut replies = crate::engine::direct_owner::command::Replies::new(
            lanes as usize, teacher.as_ref(), out_path.as_deref(),
        )?;
        let foreground = teacher.as_ref().map(BatchTeacher::foreground);
        let b = lanes as usize;
        let mut queue = reqs.into_iter().enumerate();
        let mut completed = 0usize;
        let mut total_prompt = 0u64;
        let mut total_gen = 0u64;
        let mut steps = 0u64;
        let t0 = Instant::now();

        loop {
            if crate::signals::term_requested() {
                return Err("stop requested during Direct batch".into());
            }
            let mut admits = Vec::new();
            for lane in 0..b {
                if replies.vacant(lane) {
                    if let Some((idx, (id, prompt, mn))) = queue.next() {
                        let params = GenParams {
                            max_new: mn, temperature, top_k, top_p, stop_on_eos,
                            seed: seed ^ ((idx as u64) << 16),
                            ..GenParams::default()
                        };
                        replies.assign(lane, id, &prompt)?;
                        admits.push(Q3LaneAdmit { lane, prompt, params });
                    }
                }
            }
            if replies.empty() {
                break;
            }
            let res = srv.step_lanes(admits, &[]).map_err(|e| e.to_string())?;
            steps += 1;
            for (lane, rep) in res.dones {
                replies.complete(lane, &rep)?;
                completed += 1;
                total_prompt += rep.prompt_tokens as u64;
                total_gen += rep.generated_tokens.len() as u64;
            }
        }
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gen_tps = total_gen as f64 / (wall_ms / 1000.0).max(1e-6);
        let tot_tps = (total_prompt + total_gen) as f64 / (wall_ms / 1000.0).max(1e-6);
        eprintln!(
            "[q3-batch] DONE: completed={completed} steps={steps} ({:.2} ms/step) prompt_tok={total_prompt} gen_tok={total_gen} wall={wall_ms:.1}ms gen_tps={gen_tps:.1} tok/s total_tps={tot_tps:.1} tok/s",
            wall_ms / steps.max(1) as f64
        );
        drop(foreground);
        if let Some(t) = &teacher {
            t.finish_steps(|first| {
                let admits = first.into_iter()
                    .map(|(prompt, params)| Q3LaneAdmit { lane: 0, prompt, params })
                    .collect();
                srv.step_lanes(admits, &[]).map(|s| s.dones).map_err(|e| e.to_string())
            })?;
        }
        Ok(())
    })();
    crate::engine::direct_owner::finish_command(run, srv.close())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q3_batch_gemm_shapes_build_cleanly() {
        let lay = Q3BatchLayout::build(0x1001_6000_8000_0000, 128 << 30, 16, 4096).unwrap();
        let ly0 = &lay.layers[0];
        let ly3 = &lay.layers[3];
        for b in [1u32, 8, 16, 32, 64] {
            let lay_b = Q3BatchLayout::build(0x1001_6000_8000_0000, 128 << 30, b, 4096).unwrap();
            bf16_gemm(b, HIDDEN, QKVZ_DIM, lay_b.h_buf[0], lay_b.layers[0].w_qkvz, lay_b.qkvz_buf).unwrap();
            bf16_gemm(b, HIDDEN, BA_DIM, lay_b.h_buf[0], lay_b.layers[0].w_ba, lay_b.ba_buf).unwrap();
            bf16_gemm(b, HIDDEN, QG_DIM, lay_b.h_buf[0], lay_b.layers[3].w_qg, lay_b.qg_buf).unwrap();
            bf16_gemm(b, HIDDEN, KV_DIM, lay_b.h_buf[0], lay_b.layers[3].w_k, lay_b.k_proj_buf).unwrap();
            bf16_gemm(b, GDN_OUT, HIDDEN, lay_b.o_in_buf, lay_b.layers[0].w_o, lay_b.delta_buf[0]).unwrap();
            bf16_gemm(b, HIDDEN, INTER, lay_b.h_buf[0], lay_b.layers[0].w_gate, lay_b.gate_buf).unwrap();
            bf16_gemm(b, INTER, HIDDEN, lay_b.mlp_mid_buf, lay_b.layers[0].w_down, lay_b.delta_buf[0]).unwrap();
            bf16_gemm(b, HIDDEN, VOCAB, lay_b.h_buf[0], lay_b.w_lm, lay_b.logits_out).unwrap();
        }
        let _ = (ly0, ly3);
    }

    #[test]
    fn q3_batch_layouts_fit_in_96gb_hbm() {
        for (lanes, ctx) in [(8, 4096), (16, 4096), (32, 4096), (64, 4096), (16, 8192), (32, 8192)] {
            let req = Q3BatchLayout::required_hbm_bytes(lanes, ctx).unwrap();
            let (report, total) = plan_report_batch(lanes, ctx).unwrap();
            assert_eq!(total, serving_bytes_batch(lanes, ctx).unwrap());
            assert!(report.matches_plan(total));
            assert_eq!(total, req + crate::engine::direct_owner::STOCK_RESERVE);
            assert!(report.totals()[3] > 0);
            assert!(
                req < (92u64 << 30),
                "lanes={lanes} ctx={ctx} needs {:.2} GiB",
                req as f64 / (1u64 << 30) as f64
            );
        }
    }
}
