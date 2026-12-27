//! Direct-SCAL session lifecycle, weight upload, DAG compilation, and single-token / block execution
//! for Muse Glimmer 1.5 30B (up to 1,048,576 context via 16,384-key online-softmax chunks).
use crate::engine::direct_prompt::{Plan as PromptPlan, Tail};
use super::{
    abi::{Bound, Slot, Texts},
    catalog::{Ends, Fp8Slots, Rows, Slots},
    layout::{
        Drafter, Formats,
        Fp8Acts, Fp8Layout, Kept, ModelLayout, PagesScratch, PfSlots, PrefillScratch,
        BLOCK_Q_ROWS, LBF16_BANK_BYTES, LBF16_TILE_GATE, LBF16_TILE_KV, LBF16_TILE_MLP_DOWN,
        LBF16_TILE_MLP_GU, LBF16_TILE_O, LBF16_TILE_Q, PF_PAGE, PF_PAGES, PF_SLOTS, PF_SLOTS8,
        PF_SWA_FUSED, PF_UNITS, T1_Q_ROWS,
    },
    product::Dense,
    head_columns, is_full_layer, Result, HEAD_BLOCK, HEAD_BLOCKS, HEAD_DIM, HIDDEN, INTER, KV_CHUNK, KV_DIM, MAX_CTX,
    N_KV_HEADS, N_LAYERS, OUT_MULT, PF_MLP_BLOCK, PF_MLP_BLOCKS, PF_M_ATTN, PF_SUB, PF_SUBS, PREFILL_ROWS, Q_DIM,
    ROPE_THETA, ROWS, SLIDING_WINDOW, SOFTCAP, SWA_RING,
    TAP_LAYERS, VOCAB, VOCAB_PAD,
};
use crate::engine::direct_windows::Stager;
#[cfg(not(feature = "rapid-family"))]
use crate::engine::direct_list::merge_pair as mg_merge_pair;
#[cfg(feature = "rapid-family")]
use super::rapid::merge_pair as mg_merge_pair;
use crate::engine::direct_pages::{
    grid::PageGrid,
    row_pipe::{self, RowMask, RowPageKernels, RowPageTexts, RowPipeline, RowUnit},
};
use crate::engine::direct_close::release_and_close;
use crate::engine::direct_prefix::{each, preparation_context, short_of_pages};
use crate::engine::direct_refusal::{Ended, Held};
use crate::engine::direct_row_list;
use crate::engine::direct_select::SelectTexts;
use crate::engine::direct_steer::{self, SteerKernel, SteerPlan, SteerRuntime, SteerSpans, SteerText};
use crate::engine::multi_card::relay::{Card as Hands, Relay, Turn};
use crate::engine::insight::direct::{stock, DirectPlan, Step, Taps, VerifiedArcs};
use crate::engine::shared::lease::Lease;
use crate::model_spec::ModelSpec;
use crate::nic::insight::InsightTap;
use crate::safetensors::{advise_dontneed, advise_sequential, SafetensorsStore};
use crate::engine::{
    draft_rows::Rows as BlockRows,
    direct_trace,
    direct_calibrate::{Calibration, Site},
    fp8_graph::site_widths,
    fp8_onescale::{self, Fp8Files}, fp8_pack,
    lbf16::{
        cache::{
            cache_file_path, checkpoint_fingerprint, default_cache_dir, load_mapped_tiled,
            peek_tiled_escape_counts, store_tiled, BudgetPermit, CacheKey, Lbf16HostBudget,
        },
        codec::{
            check_nk_escape_budget_le_bytes, check_tile_escape_budget_slices,
            encode_tiled_4e_bf16_bounded, encode_tiled_4e_bf16_le_bytes_with, Lbf16Tiled,
            TileLayout,
        },
        kernel::{
            authenticate_lbf16_4e, authenticate_lbf16_tile_join, lbf16_tile_join_index_space,
            load_lbf16_4e_elf, load_lbf16_tile_join_elf,
        },
        stream::{
            append_streamed_group, tile_max_esc_pairs, Lbf16BankTracker, Lbf16Binder,
            Lbf16MatrixSpans, Lbf16Output, Lbf16Projection, Lbf16SramPlan, Lbf16UploadedMatrix,
            ValidatedLbf16Matrix, LBF16_ESC_PAIR_BYTES,
        },
        LBF16_CACHE_LINE, LBF16_LUT_BYTES,
    },
};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagSession, PreparedDag, ResidentBuffer, StagedKernel},
    tpc::{Authenticated, Cache, Coefficients, IndexSpace, Tensor, H6_VERSION},
};
pub(super) use crate::engine::direct_load::{load_h6, zero_spans, ZERO_TILE};
use crate::engine::direct_load::{check_stop, packing::in_memory, Card, Pool, Source, WeightFiles};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

/// Shared paging grid for Muse Glimmer full-attention layers (4,096 keys/page, 4 pages/chunk, 1M max).
pub(super) const MG_GRID: PageGrid = PageGrid {
    page_keys: PF_PAGE as u64,
    pages_per_group: PF_PAGES as u64,
    max_context: MAX_CTX as u64,
};

/// The chunks (up to 327,680 tokens) every load reads in place, each by programs of its own. A later chunk of a
/// longer context has programs that copy it first (3-node eDMA stage and shared DAGs), which cost a step about
/// 0.7 ms a chunk more, and a decode step reads it in place too where the finished load has command pages left
/// (`ResidentModel::fill_in_place`). (A prompt tile takes 9 ms a chunk, beside which the copy does not show.)
pub(super) const INPLACE_CHUNKS: usize = 20;

pub(super) fn f32_to_bf16_bits(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7fc0;
    }
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

pub(super) fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// Bytes of one position's row of a RoPE table.
pub(super) const ROPE_ROW: usize = HEAD_DIM as usize * 2;

/// The rows of the cosine or the sine table from position `first` on.
pub(super) fn rope_rows(first: usize, sine: bool, out: &mut [u8]) {
    let half = (HEAD_DIM / 2) as usize;
    let inv_freq: Vec<f64> = (0..half).map(|i| 1.0 / ROPE_THETA.powf((2 * i) as f64 / f64::from(HEAD_DIM))).collect();
    for (i, row) in out.chunks_exact_mut(ROPE_ROW).enumerate() {
        let (low, high) = row.split_at_mut(half * 2);
        for ((l, h), f) in low.chunks_exact_mut(2).zip(high.chunks_exact_mut(2)).zip(&inv_freq) {
            let angle = (first + i) as f64 * f;
            let v = f32_to_bf16_bits(if sine { angle.sin() } else { angle.cos() } as f32).to_le_bytes();
            l.copy_from_slice(&v);
            h.copy_from_slice(&v);
        }
    }
}

/// The vocabulary matrix `src` at `dst`, zeros in the rows beyond it.
fn upload_padded_vocab<'env>(pool: &Pool<'_, 'env>, name: &str, dst: Span, src: &'env [u8]) -> Result<()> {
    let expected_src = VOCAB * HIDDEN as usize * 2;
    let expected_dst = VOCAB_PAD as usize * HIDDEN as usize * 2;
    if src.len() != expected_src || dst.bytes() as usize != expected_dst {
        return Err(format!(
            "vocab matrix size mismatch: src {} (expected {}), dst {} (expected {})",
            src.len(),
            expected_src,
            dst.bytes(),
            expected_dst
        )
        .into());
    }
    pool.copy(name, dst.subspan(0, expected_src as u64)?, Source::mapped(src))?;
    pool.zeros(name, dst.subspan(expected_src as u64, (expected_dst - expected_src) as u64)?)
}

/// The final norm is plain (no +1). The soft cap consumes the unscaled dot product.
#[derive(Clone, Copy, Debug)]
pub(super) struct HeadScale {
    cast: f32,
    mult: f32,
}

impl HeadScale {
    // TODO(rusty-bends-overhaul): the exact power-of-two casts cancel once, before the nonlinear cap.
    fn new(gain: &[f32], kb: i32) -> Result<Self> {
        let ka = crate::engine::lm_head::cast_scale(gain, false)?.k;
        let cast = 2f32.powi(ka);
        let mult = OUT_MULT * 2f32.powi(-(ka + kb));
        if !cast.is_normal() || !mult.is_normal() {
            return Err("invalid Muse Glimmer FP8 output scale".into());
        }
        Ok(Self { cast, mult })
    }
}

/// One conversion of the checkpoint's untied head, shared by all FP8 readers.
pub(super) struct Readout {
    codes: fp8_onescale::Codes,
    kb: i32,
    pub(super) scale: Option<HeadScale>,
}

impl Readout {
    // TODO(rusty-bends-overhaul): before card open, validate the source even on a checkpoint cache hit.
    pub(super) fn prepare(dir: &Path, spec: &ModelSpec, draft: Drafter, files: Option<&Fp8Files>) -> Result<Option<Self>> {
        if !spec.lm_head.is_fp8() && !draft.fp8() {
            return Ok(None);
        }
        let store = SafetensorsStore::open(dir)?;
        let lm = require_bf16(&store, "lm_head.weight", &[VOCAB as u64, HIDDEN.into()])?;
        let cache = files.and_then(|f| f.cache.as_deref());
        files.inspect(|f| f.label());
        check_stop()?;
        let (codes, kb) = fp8_onescale::load_matrix(cache, FP8_HEAD, VOCAB, HIDDEN as usize, || Ok(lm.into()))?;
        let scale = if spec.lm_head.is_fp8() {
            let norm = require_bf16(&store, &format!("{}norm.weight", spec.text_prefix), &[HIDDEN.into()])?;
            let gains: Vec<_> = norm.as_chunks::<2>().0.iter().map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b))).collect();
            Some(HeadScale::new(&gains, kb)?)
        } else {
            None
        };
        Ok(Some(Self { codes, kb, scale }))
    }
}

/// What every layout stores beside its layers: the vocabulary matrices, the final norm and the
/// RoPE tables, whose rows the threads compute.
// TODO(rusty-bends-overhaul): a RoPE table holds one row per position its span has room for.
pub(super) fn upload_shared<'env>(
    pool: &Pool<'_, 'env>,
    store: &'env SafetensorsStore,
    prefix: &str,
    [embed_tokens, lm_head, final_norm, rope_cos, rope_sin]: [Span; 5],
    draft: Option<&super::layout::DraftLayout>,
    readout: Option<Readout>,
) -> Result<Option<i32>> {
    let (h, v) = (u64::from(HIDDEN), VOCAB as u64);
    upload_padded_vocab(pool, "embed_tokens", embed_tokens, require_bf16(store, &format!("{prefix}embed_tokens.weight"), &[v, h])?)?;
    // TODO(rusty-bends-overhaul): each distinct head is written once, including its zero padding.
    let draft = draft.filter(|d| d.present);
    let target8 = readout.as_ref().is_some_and(|r| r.scale.is_some());
    let bf16 = if target8 { draft.filter(|d| !d.fp8).map(|d| d.lm_head) } else { Some(lm_head) };
    if let Some(dst) = bf16 {
        upload_padded_vocab(pool, "lm_head", dst, require_bf16(store, "lm_head.weight", &[v, h])?)?;
    }
    let mut draft_kb = None;
    if let Some(Readout { codes, kb, .. }) = readout {
        let dst = if target8 { lm_head } else { draft.ok_or("missing FP8 draft head")?.lm_head };
        let raw = v * h;
        if dst.bytes() != u64::from(VOCAB_PAD) * h {
            return Err("wrong FP8 vocabulary span".into());
        }
        pool.copy(FP8_HEAD, dst.subspan(0, raw)?, codes)?;
        pool.zeros(FP8_HEAD, dst.subspan(raw, dst.bytes() - raw)?)?;
        draft_kb = draft.filter(|d| d.fp8).map(|_| kb);
    }
    pool.copy("norm", final_norm, require_bf16(store, &format!("{prefix}norm.weight"), &[h])?)?;
    for (name, dst, sine) in [("rope_cos", rope_cos, false), ("rope_sin", rope_sin, true)] {
        pool.pack(name, dst, ROPE_ROW, move |at, out| {
            rope_rows(at / ROPE_ROW, sine, out);
            Ok(())
        })?;
    }
    Ok(draft_kb)
}

pub(super) fn require_bf16<'a>(store: &'a SafetensorsStore, key: &str, expected_shape: &[u64]) -> Result<&'a [u8]> {
    let t = store.get(key)?;
    if t.dtype != "BF16" || t.shape.as_slice() != expected_shape {
        return Err(format!(
            "{key}: expected BF16 {expected_shape:?}, found {} {:?}",
            t.dtype, t.shape
        )
        .into());
    }
    let bytes = store
        .tensor_bytes(key)?
        .ok_or_else(|| format!("{key}: unmapped safetensors tensor"))?;
    Ok(bytes)
}

/// The matrix `key` in BF16, from a checkpoint of either format.
fn matrix<'a>(store: &'a SafetensorsStore, key: &str, shape: [u64; 2]) -> Result<Source<'a>> {
    Ok(match fp8_pack::matrix_bf16(store, key, shape)? {
        Cow::Borrowed(mapped) => Source::mapped(mapped),
        Cow::Owned(made) => made.into(),
    })
}

/// Refuses a checkpoint with matrices this engine does not read, before the card is asked for.
// TODO(rusty-bends-overhaul): every matrix that `upload_layer` reads is one of these.
pub(super) fn check_matrices(model_dir: &Path, prefix: &str) -> std::result::Result<(), String> {
    let store = SafetensorsStore::open(model_dir).map_err(|e| format!("open safetensors: {e}"))?;
    let layers = (0..N_LAYERS).flat_map(|l| DENSE.map(|(name, n, k)| (format!("{prefix}layers.{l}.{name}.weight"), [n.into(), k.into()])));
    fp8_pack::check_matrices(&store, layers)
}

/// The matrices of one layer that a load converts to FP8, as `(name, rows, columns)`.
const DENSE: [(&str, u32, u32); 8] = [
    ("self_attn.q_proj", Q_DIM, HIDDEN), ("self_attn.k_proj", KV_DIM, HIDDEN), ("self_attn.v_proj", KV_DIM, HIDDEN),
    ("self_attn.gate_proj", Q_DIM, HIDDEN), ("self_attn.o_proj", HIDDEN, Q_DIM), ("mlp.gate_proj", INTER, HIDDEN),
    ("mlp.up_proj", INTER, HIDDEN), ("mlp.down_proj", HIDDEN, INTER),
];
/// Keep the original cache entry. Both readers use the same checkpoint matrix and quantizer.
const FP8_HEAD: &str = "draft_lm_head";

/// The steps of a load's weight upload, for the host memory they take ([`crate::hostmem::Stage`]). What is
/// copied from the checkpoint or the cache as it is lies in mapped files. `files` covers both readers.
/// `coded`: the checkpoint's matrices are FP8, so every one that is not in the cache is decoded;
/// `threads`: [`load_threads`](crate::engine::direct_load::packing::load_threads).
// TODO(rusty-bends-overhaul): every copy of a weight matrix that a load makes in memory is part of a step.
pub(super) fn host_steps(files: Option<&Fp8Files>, coded: bool, drafter: Drafter, formats: Formats, threads: usize) -> Vec<crate::hostmem::Stage> {
    let step = |what, scratch| crate::hostmem::Stage { what, keeps: 0, scratch };
    // (every checkpoint has its readout in BF16)
    let head = (formats.head_fp8 || drafter.fp8()).then(|| (FP8_HEAD, VOCAB as u64, u64::from(HIDDEN)));
    let layers = || (0..N_LAYERS).flat_map(|l| DENSE.map(|(name, n, k)| (format!("L{l}_{name}"), u64::from(n), u64::from(k))));
    let cache = files.and_then(|f| f.cache.as_deref());
    let converted = fp8_onescale::conversion(cache, layers().filter(|_| formats.fp8()), coded);
    let decoded = layers().filter(|_| !formats.fp8() && coded).map(|(_, n, k)| [2 * n * k, 0]);
    let all = fp8_onescale::conversion(cache, head.into_iter(), false).chain(converted).chain(decoded);
    let mut steps = vec![step("converting and sending weights", in_memory(all, threads))];
    if drafter.present() {
        // (its own matrices are smaller, and converted one at a time; the buffers of the step before are gone)
        steps.push(step("rearranging the drafter's fc.weight", u64::from(HIDDEN) * u64::from(super::DG_FC_IN) * 2));
    }
    steps
}

pub(super) fn load_fp8_files(
    cfg: &crate::engine::EngineConfig,
    spec: &ModelSpec,
) -> std::result::Result<Option<Fp8Files>, String> {
    // TODO(rusty-bends-overhaul): only the trunk needs an activation table. Either FP8 reader can use the cache.
    if !spec.fp8_weights && (spec.lm_head.is_fp8() || super::engine::drafter_fp8(cfg)) {
        return Ok(Some(Fp8Files::matrix_cache(cfg)));
    }
    Fp8Files::of(cfg, spec, "Direct Muse Glimmer: `gaudium --fp8-calibrate --model <dir> --prompt-file <f> --mg-direct <h6>`")
}

/// The `v_proj` row that row `r` of its lane-ordered copy holds: each KV head's 128 output rows
/// (`[N_KV_HEADS * 128, K]`) go into `[even 0..63, odd 64..127]` lane order, so
/// the sums of `PV256` feed `v_convert_f32_to_bf16_all_b` of the kernels that gate them directly, with
/// zero extra deinterleave kernel.
// TODO(rusty-bends-overhaul): prove v_lane_row is a bijection on rows within each
// 128-row KV head that maps row i -> 2*i and row 64+i -> 2*i+1 for i in 0..64.
fn v_lane_row(r: usize) -> usize {
    let head = HEAD_DIM as usize;
    let i = r % head;
    r - i + if i < head / 2 { 2 * i } else { 2 * (i - head / 2) + 1 }
}

/// `v_proj` in lane order ([`v_lane_row`]), from its rows of `row` bytes.
fn upload_v_lanes<'env>(pool: &Pool<'_, 'env>, name: &str, dst: Span, src: impl Into<Source<'env>>, row: usize) -> Result<()> {
    let src = src.into();
    let expected = KV_DIM as usize * row;
    if src.bytes().len() != expected || dst.bytes() != expected as u64 {
        return Err(format!("v_proj byte size {} != expected {expected}", src.bytes().len()).into());
    }
    pool.pack(name, dst, row, move |at, out| {
        for (i, out) in out.chunks_exact_mut(row).enumerate() {
            out.copy_from_slice(&src.bytes()[v_lane_row(at / row + i) * row..][..row]);
        }
        Ok(())
    })
}

// Single and batched attention use different KV layouts but store the same weights;
// single-lane paired-V sets `permute_v_lanes = true` after quantization (preserving `--fp8-cache`).
// TODO(rusty-bends-overhaul): K and V partition the projection span at the resolved element size.
#[allow(clippy::too_many_arguments)]
pub(super) fn upload_layer<'env, S>(
    pool: &Pool<'_, 'env>,
    store: &'env SafetensorsStore,
    l: usize,
    lp: &str,
    ls: &super::layout::LayerSpans<S>,
    fp8: Option<(&Fp8Files, Span)>,
    permute_v_lanes: bool,
    value_scale: Option<Span>,
) -> Result<()> {
    let h = u64::from(HIDDEN);
    let q = u64::from(Q_DIM);
    let kv = u64::from(KV_DIM);
    let inter = u64::from(INTER);
    for (suffix, dst) in [
        ("input_layernorm.weight", ls.in_norm),
        ("post_attention_layernorm.weight", ls.post_attn_norm),
        ("pre_feedforward_layernorm.weight", ls.pre_ff_norm),
        ("post_feedforward_layernorm.weight", ls.post_ff_norm),
    ] {
        let name = format!("{lp}{suffix}");
        pool.copy(&name, dst, require_bf16(store, &name, &[h])?)?;
    }
    let kv_part = |part: u64, code: u64| ls.kv_proj.subspan(part * kv * h * code, kv * h * code);
    if let Some((files, scale)) = fp8 {
        let ka = fp8_pack::layer_act(&files.act, l)?;
        let mut stored = None;
        let mut dense = |suffix: &str, dst: Span, shape: [u64; 2], permute_v: bool| -> Result<i32> {
            check_stop()?;
            let name = format!("L{l}_{}", suffix.trim_end_matches(".weight"));
            let (n, k) = (shape[0] as usize, shape[1] as usize);
            let mut read = None;
            let (w8, kb) = fp8_onescale::load_matrix(files.cache.as_deref(), &name, n, k, || {
                let bytes = fp8_pack::matrix_bf16(store, &format!("{lp}{suffix}"), shape)?;
                if let Cow::Borrowed(mapped) = bytes {
                    advise_sequential(mapped);
                    read = Some(mapped);
                }
                Ok(bytes)
            })?;
            if let Some(mapped) = read {
                advise_dontneed(mapped);
            }
            if permute_v && value_scale.is_some() {
                let norm = require_bf16(store, &format!("{lp}input_layernorm.weight"), &[h])?;
                let gain: Vec<f32> = norm.as_chunks::<2>().0.iter().map(|&b| 1.0 + bf16_bits_to_f32(u16::from_le_bytes(b))).collect();
                stored = Some(fp8_onescale::value_exponent(w8.as_bytes(), &gain, ka[0]).map_err(|e| format!("{name}: {e}"))?);
            }
            if permute_v {
                upload_v_lanes(pool, &name, dst, w8, k)?;
            } else {
                pool.copy(&name, dst, w8)?;
            }
            Ok(kb)
        };
        let kb = fp8_onescale::LayerKb {
            q: dense("self_attn.q_proj.weight", ls.q_proj, [q, h], false)?,
            k: dense("self_attn.k_proj.weight", kv_part(0, 1)?, [kv, h], false)?,
            v: dense("self_attn.v_proj.weight", kv_part(1, 1)?, [kv, h], permute_v_lanes)?,
            gate: dense("self_attn.gate_proj.weight", ls.gate_proj, [q, h], false)?,
            o: dense("self_attn.o_proj.weight", ls.o_proj, [h, q], false)?,
            mlp_gate: dense("mlp.gate_proj.weight", ls.mlp_gate, [inter, h], false)?,
            mlp_up: dense("mlp.up_proj.weight", ls.mlp_up, [inter, h], false)?,
            mlp_down: dense("mlp.down_proj.weight", ls.mlp_down, [h, inter], false)?,
        };
        let mut table = fp8_onescale::layer_table(l, ka, kb)?;
        if let Some(vs) = stored {
            fp8_onescale::store_values(l, &mut table, vs)?;
        }
        let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
        pool.copy(&format!("L{l} scales"), scale, bytes)?;
        if std::env::var_os("GAUDIUM_MG_FP8_TRACE").is_some() {
            eprintln!("[mg-direct] fp8 L{l} kb={kb:?} table={:?}", &table[..7]);
        }
        return Ok(());
    }

    for (suffix, dst, shape) in [
        ("self_attn.q_proj.weight", ls.q_proj, [q, h]),
        ("self_attn.gate_proj.weight", ls.gate_proj, [q, h]),
        ("self_attn.o_proj.weight", ls.o_proj, [h, q]),
        ("mlp.gate_proj.weight", ls.mlp_gate, [inter, h]),
        ("mlp.up_proj.weight", ls.mlp_up, [inter, h]),
        ("mlp.down_proj.weight", ls.mlp_down, [h, inter]),
        ("self_attn.k_proj.weight", kv_part(0, 2)?, [kv, h]),
    ] {
        let name = format!("{lp}{suffix}");
        pool.copy(&name, dst, matrix(store, &name, shape)?)?;
    }
    let name = format!("{lp}self_attn.v_proj.weight");
    let v_proj = matrix(store, &name, [kv, h])?;
    if let Some(scale) = value_scale {
        upload_value_table(pool, store, l, lp, scale, v_proj.bytes())?;
    }
    if permute_v_lanes {
        upload_v_lanes(pool, &name, kv_part(1, 2)?, v_proj, HIDDEN as usize * 2)
    } else {
        pool.copy(&name, kv_part(1, 2)?, v_proj)
    }
}

/// The BF16 and losslessly packed projections have the same bound. Work one row at a time
/// so the upload never needs a second copy of the matrix, including on a warm packed load.
// TODO(rusty-bends-overhaul): all V rows fit at V_STORE and the BF16 gate divides by twice that scale.
fn value_table(l: usize, norm: &[u8], weights: &[u8]) -> Result<Vec<u8>> {
    use fp8_onescale::sidx;
    let row = HIDDEN as usize * 2;
    if norm.len() != row || weights.len() != KV_DIM as usize * row {
        return Err("wrong shape for Muse Glimmer value scale".into());
    }
    let decode = |b| bf16_bits_to_f32(u16::from_le_bytes(b));
    let gain: Vec<_> = norm.as_chunks::<2>().0.iter().map(|&b| 1.0 + decode(b)).collect();
    let mut vs = i32::MAX;
    let mut row_f32 = vec![0.0; HIDDEN as usize];
    for w in weights.chunks_exact(row) {
        for (dst, &bits) in row_f32.iter_mut().zip(w.as_chunks::<2>().0) {
            *dst = decode(bits);
        }
        vs = vs.min(fp8_onescale::bound_exponent(&row_f32, &[&gain])?);
    }
    let mut table = [0.0; 64];
    table[sidx::ATTN_GATE as usize] = 1.0;
    table[sidx::AO as usize] = 1.0;
    fp8_onescale::store_values(l, &mut table, vs)?;
    Ok(table.iter().flat_map(|v| v.to_le_bytes()).collect())
}

fn upload_value_table<'env>(
    pool: &Pool<'_, 'env>, store: &'env SafetensorsStore, l: usize, lp: &str, scale: Span, v: &[u8],
) -> Result<()> {
    let norm = require_bf16(store, &format!("{lp}input_layernorm.weight"), &[HIDDEN.into()])?;
    pool.copy(&format!("L{l} scales"), scale, value_table(l, norm, v)?)?;
    Ok(())
}

pub(super) fn upload_all_weights(
    card: Card<'_>,
    layout: &ModelLayout,
    store: &SafetensorsStore,
    spec: &ModelSpec,
    fp8: Option<&Fp8Files>,
    readout: Option<Readout>,
) -> Result<Option<i32>> {
    if fp8.is_some() != layout.fp8.is_some() {
        return Err("FP8 weight upload needs the FP8 layout and its activation table".into());
    }
    fp8.inspect(|files| files.label());
    let p = &spec.text_prefix;
    card.load(|link| {
        link.pool(|pool| {
            let draft_lm_kb = upload_shared(pool, store, p,
                [layout.embed_tokens, layout.lm_head, layout.final_norm, layout.rope_cos, layout.rope_sin],
                Some(&layout.draft), readout)?;
            for (l, ls) in layout.layers.iter().enumerate().take(N_LAYERS) {
                let lp = format!("{p}layers.{l}.");
                let value_scale = layout.cache.values8().then_some(ls.scale);
                upload_layer(pool, store, l, &lp, ls, fp8.map(|files| (files, ls.scale)), true, value_scale)?;
            }
            Ok(draft_lm_kb)
        })
    })
}

/// Uploaded LBF16-4E v7 dense projection handles for one Muse Glimmer layer.
struct Lbf16LayerWeights {
    q_proj: Lbf16UploadedMatrix,
    kv_proj: Lbf16UploadedMatrix,
    gate_proj: Lbf16UploadedMatrix,
    o_proj: Lbf16UploadedMatrix,
    mlp_gate: Lbf16UploadedMatrix,
    mlp_up: Lbf16UploadedMatrix,
    mlp_down: Lbf16UploadedMatrix,
}

/// Staged LBF16-4E decompression and PerTile-join kernels plus uploaded layer handles,
/// alive only while preparing Direct-SCAL DAGs.
pub(super) struct Lbf16Ctx<'a> {
    auth_dec: Authenticated<'a>,
    staged_dec: StagedKernel,
    auth_join: Authenticated<'a>,
    staged_join: StagedKernel,
    layers: Vec<Lbf16LayerWeights>,
}

/// Only a fully checked checkpoint can be uploaded by either owner.
pub(super) struct Lbf16Source<'s> {
    dec: Vec<u8>,
    join: Vec<u8>,
    store: &'s SafetensorsStore,
    no_cache: bool,
}

impl<'s> Lbf16Source<'s> {
    // TODO(rusty-bends-overhaul): authenticate both kernels and bound every slab before card acquisition.
    pub(super) fn open(kernels: &Path, store: &'s SafetensorsStore, dir: &Path, spec: &ModelSpec, no_cache: bool) -> Result<Self> {
        if direct_trace::skip()?.is_some() {
            return Err("GAUDIUM_DIRECT_SKIP timing run is not supported with --precision lbf16".into());
        }
        let dec = load_lbf16_4e_elf(kernels)?;
        let join = load_lbf16_tile_join_elf(kernels)?;
        preflight_lbf16_weights(store, dir, spec, no_cache)?;
        Ok(Self { dec, join, store, no_cache })
    }

    pub(super) fn upload(&self, card: Card<'_>, layout: &ModelLayout, dir: &Path, spec: &ModelSpec, readout: Option<Readout>)
        -> Result<(Lbf16Ctx<'_>, Option<i32>)>
    {
        let auth_dec = authenticate_lbf16_4e(&self.dec)?;
        let staged_dec = card.session.stage_kernel(&auth_dec)?;
        let auth_join = authenticate_lbf16_tile_join(&self.join)?;
        let staged_join = card.session.stage_kernel(&auth_join)?;
        let live = card.live;
        live.set_phase("loading", "uploading Muse Glimmer LBF16 weights");
        let (layers, kb) = upload_lbf16_weights(card, layout, self.store, dir, spec, self.no_cache, readout)?;
        live.set_phase("loading", "preparing Direct-SCAL LBF16 programs");
        Ok((Lbf16Ctx { auth_dec, staged_dec, auth_join, staged_join, layers }, kb))
    }
}

/// One program uses the two banks in nondecreasing tile sizes. The next program starts fresh.
#[derive(Clone, Copy)]
pub(super) struct PackedStep<'a> {
    ctx: &'a Lbf16Ctx<'a>,
    banks: &'a Lbf16SramPlan,
    outs: [Span; 4],
}

impl<'a> PackedStep<'a> {
    pub(super) fn new(ctx: &'a Lbf16Ctx<'a>, banks: &'a Lbf16SramPlan, outs: [Span; 4]) -> Self {
        Self { ctx, banks, outs }
    }

    pub(super) fn bind<'b>(self, b: &'b DagBinder<'b>, layer: usize)
        -> PackedLayer<'b, impl Fn(&[Tensor], u32, IndexSpace) -> Result<Operation> + 'b>
    where 'a: 'b {
        let ctx = self.ctx;
        PackedLayer {
            weights: &ctx.layers[layer],
            banks: self.banks,
            outs: self.outs,
            dec: Lbf16Binder::card(b, ctx.staged_dec, &ctx.auth_dec),
            join: move |tensors: &[Tensor], width, sp| Ok(Operation::Tpc(
                b.tpc_launch(ctx.staged_join, &ctx.auth_join, tensors, &[width], sp, Cache::Prefetch)?)),
        }
    }
}

pub(super) struct PackedLayer<'a, F> {
    weights: &'a Lbf16LayerWeights,
    banks: &'a Lbf16SramPlan,
    outs: [Span; 4],
    dec: Lbf16Binder<'a, 'a>,
    join: F,
}

impl<F: Fn(&[Tensor], u32, IndexSpace) -> Result<Operation>> PackedLayer<'_, F> {
    // TODO(rusty-bends-overhaul): KV fits one tile, Q and gate have independent joins over all m rows.
    pub(super) fn pre(&self, nodes: &mut Vec<Node>, m: u32,
        a: Span, [q, kv, gate]: [Span; 3], after: &[usize]) -> Result<Vec<usize>>
    {
        let w = self.weights;
        self.emit(nodes, &mut Lbf16BankTracker::new(), after, &[
            Lbf16Spec { m, a, matrix: &w.q_proj, dst: q, tile_out: Some(self.outs[0]), after_a: after },
            Lbf16Spec { m, a, matrix: &w.kv_proj, dst: kv, tile_out: None, after_a: after },
            Lbf16Spec { m, a, matrix: &w.gate_proj, dst: gate, tile_out: Some(self.outs[1]), after_a: after },
        ])
    }

    // TODO(rusty-bends-overhaul): each join precedes its consumers; both MLP inputs live until SwiGLU.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn post(&self, nodes: &mut Vec<Node>, m: u32,
        [ao, o, norm, gate, up, act, down]: [Span; 7], after: &[usize],
        norms: impl IntoIterator<Item = Operation>, swiglu: Operation) -> Result<Vec<usize>>
    {
        let w = self.weights;
        let mut tracker = Lbf16BankTracker::new();
        let mut deps = self.emit(nodes, &mut tracker, after, &[
            Lbf16Spec { m, a: ao, matrix: &w.o_proj, dst: o, tile_out: Some(self.outs[0]), after_a: after },
        ])?;
        for op in norms {
            nodes.push(Node { op, after: deps });
            deps = vec![nodes.len() - 1];
        }
        let after = self.emit(nodes, &mut tracker, &deps, &[
            Lbf16Spec { m, a: norm, matrix: &w.mlp_gate, dst: gate, tile_out: Some(self.outs[1]), after_a: &deps },
            Lbf16Spec { m, a: norm, matrix: &w.mlp_up, dst: up, tile_out: Some(self.outs[2]), after_a: &deps },
        ])?;
        nodes.push(Node { op: swiglu, after });
        let deps = [nodes.len() - 1];
        self.emit(nodes, &mut tracker, &deps, &[
            Lbf16Spec { m, a: act, matrix: &w.mlp_down, dst: down, tile_out: Some(self.outs[3]), after_a: &deps },
        ])
    }

    /// Emit one concurrent group of LBF16-4E streamed NK projections into `nodes`, preserving
    /// contiguous `Cache::Resident` TPC execution and reassembling multi-tile `M > 1` outputs
    /// via `lbf16_tile_join_gaudi2.o`.
    ///
    /// Returns barrier node IDs (all emitted `tile_join` nodes if any, else the last <=2
    /// `lbf16_4e` TPC nodes dominating both ping-pong bank chains) so the next non-`lbf16_4e`
    /// TPC node cannot interleave with `Cache::Resident` launches.
    // TODO(rusty-bends-overhaul): every prior TPC in prev_tpc precedes tpc_0 (Prefetch), tpc_0
    // precedes every subsequent lbf16_4e TPC (Resident), and the returned barrier dominates all
    // lbf16_4e TPC nodes of this group.
    #[allow(clippy::too_many_arguments)]
    fn emit<const K: usize>(
        &self,
        nodes: &mut Vec<Node>,
        tracker: &mut Lbf16BankTracker,
        prev_tpc: &[usize],
        specs: &[Lbf16Spec<'_>; K],
    ) -> Result<Vec<usize>> {
        let mut per_tile_storage: [Vec<Span>; K] = std::array::from_fn(|_| Vec::new());
        let mut joins: Vec<(Span, Span, u32, u32, u32)> = Vec::new();
        for (idx, spec) in specs.iter().enumerate() {
            let tiles = spec.matrix.tiles();
            let n_total = spec.matrix.rows();
            if spec.matrix.layout() != TileLayout::Nk {
                return Err("Muse Glimmer LBF16 projections require TileLayout::Nk".into());
            }
            if spec.m > 1 && tiles.len() > 1 {
                let main_w = tiles[0].tile_rows();
                if main_w == 0 || !main_w.is_multiple_of(128) || !n_total.is_multiple_of(128) {
                    return Err(format!("LBF16 tile_join invalid tile geometry: n={n_total}, main_w={main_w}").into());
                }
                for (k, t) in tiles.iter().enumerate() {
                    let want_off = (k as u32) * main_w;
                    let want_w = if k + 1 < tiles.len() { main_w } else { n_total - want_off };
                    if t.tile_offset() != want_off || t.tile_rows() != want_w || !t.tile_rows().is_multiple_of(128) {
                        return Err(format!(
                            "LBF16 tile {k} layout [off={}, w={}] mismatches tile_join [off={want_off}, w={want_w}]",
                            t.tile_offset(), t.tile_rows()
                        )
                        .into());
                    }
                }
                let total_bytes = u64::from(spec.m) * u64::from(n_total) * 2;
                let scratch = spec
                    .tile_out
                    .ok_or("LBF16 multi-tile M > 1 projection missing PerTile staging buffer")?;
                let src_all = scratch.subspan(0, total_bytes)?;
                let mut spans = Vec::with_capacity(tiles.len());
                for t in tiles {
                    let off = u64::from(t.tile_offset()) * u64::from(spec.m) * 2;
                    let len = u64::from(t.tile_rows()) * u64::from(spec.m) * 2;
                    spans.push(src_all.subspan(off, len)?);
                }
                per_tile_storage[idx] = spans;
                joins.push((src_all, spec.dst, spec.m, n_total, main_w));
            }
        }

        let projs: [Lbf16Projection<'_>; K] = std::array::from_fn(|i| {
            let spec = &specs[i];
            let output = if per_tile_storage[i].is_empty() {
                Lbf16Output::Contiguous(spec.dst)
            } else {
                Lbf16Output::PerTile(&per_tile_storage[i])
            };
            Lbf16Projection {
                m: spec.m,
                a: spec.a,
                matrix: spec.matrix,
                output,
                after_a: spec.after_a,
            }
        });

        let results = append_streamed_group(nodes, &self.dec, self.banks, tracker, &projs)?;

        let mut all_tpcs: Vec<usize> = results
            .iter()
            .flat_map(|r| r.tpc_nodes.iter().copied())
            .collect();
        all_tpcs.sort_unstable();
        if let Some(&t0) = all_tpcs.first() {
            for &pt in prev_tpc {
                if !nodes[t0].after.contains(&pt) {
                    nodes[t0].after.push(pt);
                }
            }
        }
        if all_tpcs.len() >= 2 {
            let (t0, t1) = (all_tpcs[0], all_tpcs[1]);
            if !nodes[t1].after.contains(&t0) {
                nodes[t1].after.push(t0);
            }
        }
        let tpc_tails = &all_tpcs[all_tpcs.len().saturating_sub(2)..];

        if joins.is_empty() {
            return Ok(tpc_tails.to_vec());
        }

        let mut join_ids = Vec::with_capacity(joins.len());
        for (src_all, dst, m, n_total, main_w) in joins {
            let total_vecs = (m * n_total) / 128;
            let tensors = [
                Tensor::dense(src_all, &[128, total_vecs])?,
                Tensor::dense(dst, &[n_total, m])?,
            ];
            let sp = lbf16_tile_join_index_space(m, n_total)?;
            let op = (self.join)(&tensors, main_w, sp)?;
            let id = nodes.len();
            nodes.push(Node {
                op,
                after: tpc_tails.to_vec(),
            });
            join_ids.push(id);
        }
        Ok(join_ids)
    }
}

/// One projection inside a concurrent LBF16 streamed group (`[q, kv, gate]`, `[o]`,
/// `[mlp_gate, mlp_up]`, or `[mlp_down]`).
struct Lbf16Spec<'a> {
    m: u32,
    a: Span,
    matrix: &'a Lbf16UploadedMatrix,
    /// Final row-major `[N, M]` BF16 destination buffer.
    dst: Span,
    /// Disjoint PerTile BF16 staging buffer (`>= M * N * 2` bytes) used when `m > 1` and
    /// `matrix.tiles().len() > 1`; ignored for `m == 1` or single-tile matrices.
    tile_out: Option<Span>,
    after_a: &'a [usize],
}

#[derive(Clone, Copy)]
enum Lbf16MatSpec {
    Plain(&'static str, &'static str, u32, u32, u32),
    KvVlanes,
}

// Schedule the 3 large MLP projections first inside each parallel batch
// so smaller attention projections fill the tail with zero straggler bubble.
const LBF16_LAYER_MATS: [Lbf16MatSpec; 7] = [
    Lbf16MatSpec::Plain("mlp.gate_proj.weight", "mlp.gate_proj", INTER, HIDDEN, LBF16_TILE_MLP_GU),
    Lbf16MatSpec::Plain("mlp.up_proj.weight", "mlp.up_proj", INTER, HIDDEN, LBF16_TILE_MLP_GU),
    Lbf16MatSpec::Plain("mlp.down_proj.weight", "mlp.down_proj", HIDDEN, INTER, LBF16_TILE_MLP_DOWN),
    Lbf16MatSpec::Plain("self_attn.q_proj.weight", "self_attn.q_proj", Q_DIM, HIDDEN, LBF16_TILE_Q),
    Lbf16MatSpec::Plain("self_attn.gate_proj.weight", "self_attn.gate_proj", Q_DIM, HIDDEN, LBF16_TILE_GATE),
    Lbf16MatSpec::Plain("self_attn.o_proj.weight", "self_attn.o_proj", HIDDEN, Q_DIM, LBF16_TILE_O),
    Lbf16MatSpec::KvVlanes,
];

fn lbf16_mat_meta(l: usize, spec: Lbf16MatSpec) -> (String, u32, u32, u32) {
    match spec {
        Lbf16MatSpec::Plain(_, cname, n, k, tn) => (format!("L{l}_{cname}"), n, k, tn),
        Lbf16MatSpec::KvVlanes => (
            format!("L{l}_self_attn.kv_proj_vlanes"),
            2 * KV_DIM,
            HIDDEN,
            LBF16_TILE_KV,
        ),
    }
}

fn lbf16_mat_cache_key(
    store: &SafetensorsStore,
    lp: &str,
    l: usize,
    mat: Lbf16MatSpec,
    checkpoint_fp: &[u8; 32],
) -> std::result::Result<CacheKey, String> {
    let h = u64::from(HIDDEN);
    let kv = u64::from(KV_DIM);
    let (name, n, k, tile_n) = lbf16_mat_meta(l, mat);
    match mat {
        Lbf16MatSpec::Plain(suffix, _, n, k, tile_n) => {
            let full_key = format!("{lp}{suffix}");
            let bytes = require_bf16(store, &full_key, &[u64::from(n), u64::from(k)])
                .map_err(|e| e.to_string())?;
            Ok(CacheKey::for_sources(
                checkpoint_fp,
                name,
                n,
                k,
                tile_n,
                TileLayout::Nk,
                &[(&full_key, bytes)],
            ))
        }
        Lbf16MatSpec::KvVlanes => {
            let k_key = format!("{lp}self_attn.k_proj.weight");
            let v_key = format!("{lp}self_attn.v_proj.weight");
            let k_bytes = require_bf16(store, &k_key, &[kv, h]).map_err(|e| e.to_string())?;
            let v_bytes = require_bf16(store, &v_key, &[kv, h]).map_err(|e| e.to_string())?;
            Ok(CacheKey::for_sources(
                checkpoint_fp,
                name,
                n,
                k,
                tile_n,
                TileLayout::Nk,
                &[(&k_key, k_bytes), (&v_key, v_bytes)],
            ))
        }
    }
}

fn lbf16_advise_source_dontneed(store: &SafetensorsStore, lp: &str, mat: Lbf16MatSpec) {
    let h = u64::from(HIDDEN);
    let kv = u64::from(KV_DIM);
    match mat {
        Lbf16MatSpec::Plain(suffix, _, n, k, _) => {
            if let Ok(bytes) = require_bf16(store, &format!("{lp}{suffix}"), &[u64::from(n), u64::from(k)]) {
                advise_dontneed(bytes);
            }
        }
        Lbf16MatSpec::KvVlanes => {
            if let Ok(b) = require_bf16(store, &format!("{lp}self_attn.k_proj.weight"), &[kv, h]) {
                advise_dontneed(b);
            }
            if let Ok(b) = require_bf16(store, &format!("{lp}self_attn.v_proj.weight"), &[kv, h]) {
                advise_dontneed(b);
            }
        }
    }
}

/// Conservative host byte estimate for preparing one LBF16 matrix: compressed planes
/// (`~1.53 B/elem`) plus, when encoding from raw BF16, one reusable tile scratch buffer
/// (`tile_n * k * 2` B instead of a full-matrix `Vec<u16>`).
fn lbf16_job_peak_bytes(mat: Lbf16MatSpec, cold_encode: bool) -> u64 {
    let (_, n, k, tile_n) = lbf16_mat_meta(0, mat);
    let elems = u64::from(n) * u64::from(k);
    let compressed_est = (elems * 3) / 2 + (elems / 32) + (64 << 10);
    if cold_encode {
        let tile_scratch = u64::from(tile_n.min(n)) * u64::from(k) * 2;
        compressed_est.saturating_add(tile_scratch)
    } else {
        compressed_est
    }
}

fn process_vm_hwm_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

/// Host memory headroom kept free beside a single cold LBF16 encoding job so a tight cgroup
/// is refused cleanly before card open instead of being killed near its limit.
const LBF16_COLD_HOST_RESERVE: u64 = 64 << 20;

fn encode_lbf16_mat(
    store: &SafetensorsStore,
    lp: &str,
    spec: Lbf16MatSpec,
) -> std::result::Result<Lbf16Tiled, String> {
    let h = u64::from(HIDDEN);
    let kv = u64::from(KV_DIM);
    let (cname, _, _, _) = lbf16_mat_meta(0, spec);
    match spec {
        Lbf16MatSpec::Plain(suffix, _, n, k, tile_n) => {
            let full_key = format!("{lp}{suffix}");
            let bytes = require_bf16(store, &full_key, &[u64::from(n), u64::from(k)])
                .map_err(|e| e.to_string())?;
            // Zero-allocation escape-budget check before allocating any tile buffers or planes.
            if let Err(e) = check_nk_escape_budget_le_bytes(
                &cname,
                bytes,
                n as usize,
                k as usize,
                tile_n as usize,
                tile_max_esc_pairs,
            ) {
                advise_dontneed(bytes);
                return Err(e);
            }
            encode_tiled_4e_bf16_le_bytes_with(
                bytes,
                n as usize,
                k as usize,
                tile_n as usize,
                Some(&tile_max_esc_pairs),
                advise_dontneed,
            )
        }
        Lbf16MatSpec::KvVlanes => {
            let k_bytes = require_bf16(store, &format!("{lp}self_attn.k_proj.weight"), &[kv, h])
                .map_err(|e| e.to_string())?;
            let v_bytes = require_bf16(store, &format!("{lp}self_attn.v_proj.weight"), &[kv, h])
                .map_err(|e| e.to_string())?;
            let max_pairs = tile_max_esc_pairs(u64::from(2 * KV_DIM) * u64::from(HIDDEN));
            if let Err(e) = check_tile_escape_budget_slices(&cname, 0, &[k_bytes, v_bytes], max_pairs) {
                advise_dontneed(k_bytes);
                advise_dontneed(v_bytes);
                return Err(e);
            }
            let h_usize = HIDDEN as usize;
            let kv_usize = KV_DIM as usize;
            let mut w = Vec::with_capacity(2 * kv_usize * h_usize);
            w.extend(
                k_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| u16::from_le_bytes(c)),
            );
            let v_words = v_bytes.as_chunks::<2>().0;
            for r in 0..kv_usize {
                let src_row = v_lane_row(r);
                let row = &v_words[src_row * h_usize..(src_row + 1) * h_usize];
                w.extend(row.iter().map(|&c| u16::from_le_bytes(c)));
            }
            advise_dontneed(k_bytes);
            advise_dontneed(v_bytes);
            encode_tiled_4e_bf16_bounded(
                &w,
                (2 * KV_DIM) as usize,
                HIDDEN as usize,
                LBF16_TILE_KV as usize,
                Some(&tile_max_esc_pairs),
            )
        }
    }
}

/// Verify BEFORE opening the card that every tile of all 52 Muse Glimmer layers fits within
/// its LBF16 slab escape reserve (and populate valid cache entries on miss when caching is on).
///
/// Concurrent encoding jobs are bounded by real cgroup-available host memory via
/// [`Lbf16HostBudget`], refusing cleanly before opening the card if cold encoding is required
/// and even a single matrix cannot fit in the cgroup. Any over-budget tile is refused before
/// allocating output planes, before writing any cache file, and before acquiring the device.
fn preflight_lbf16_weights(
    store: &SafetensorsStore,
    model_dir: &Path,
    spec: &ModelSpec,
    no_cache: bool,
) -> Result<()> {
    // KvVlanes puts all 2 * KV_DIM rows into a single tile and HIDDEN is even, so checking
    // [k_bytes, v_bytes] preserves every aligned BF16 pair exactly under row permutation.
    const _: () = assert!(LBF16_TILE_KV == 2 * KV_DIM && HIDDEN % 2 == 0);
    let p = &spec.text_prefix;
    let fingerprint = checkpoint_fingerprint(model_dir)?;
    let no_cache = no_cache || crate::weight_patch::view::is_edited(model_dir);
    let cache_dir = (!no_cache).then(|| default_cache_dir(model_dir));
    let max_cold_job = lbf16_job_peak_bytes(LBF16_LAYER_MATS[0], true)
        .saturating_add(LBF16_COLD_HOST_RESERVE);
    let min_upload_job = if no_cache {
        max_cold_job
    } else {
        lbf16_job_peak_bytes(LBF16_LAYER_MATS[0], false)
    };
    // Admit the minimum single-matrix host footprint BEFORE opening the card even when the
    // disk cache is fully warm (the later upload check re-verifies after card open).
    crate::hostmem::HostMemory::read()
        .admit("Muse Glimmer LBF16 weight upload", min_upload_job)?;
    let budget = Lbf16HostBudget::from_host();
    let cold_admitted = std::sync::OnceLock::<std::result::Result<(), String>>::new();
    let h = u64::from(HIDDEN);
    let kv = u64::from(KV_DIM);

    let check_one = |l: usize, mat: Lbf16MatSpec| -> std::result::Result<(), String> {
        check_stop().map_err(|e| e.to_string())?;
        let lp = format!("{p}layers.{l}.");
        let (name, n, k, tile_n) = lbf16_mat_meta(l, mat);
        let slab = Lbf16MatrixSpans::slab_bytes_for_nk(n, k, tile_n)?;
        if let Some(dir) = cache_dir.as_deref() {
            let key = lbf16_mat_cache_key(store, &lp, l, mat, &fingerprint)?;
            let path = cache_file_path(dir, &key);
            if let Some(tiles) = peek_tiled_escape_counts(&path, &key).map_err(|e| e.to_string())? {
                lbf16_advise_source_dontneed(store, &lp, mat);
                let mut aligned_total = 0u64;
                for (t_idx, (elems, n_esc)) in tiles.into_iter().enumerate() {
                    let max_pairs = tile_max_esc_pairs(elems);
                    if u64::from(n_esc) > max_pairs {
                        return Err(format!(
                            "{name} cached tile {t_idx} requires {n_esc} escape pairs ({} B), exceeding LBF16 reserve of {max_pairs} pairs ({} B)",
                            u64::from(n_esc).saturating_mul(LBF16_ESC_PAIR_BYTES),
                            max_pairs.saturating_mul(LBF16_ESC_PAIR_BYTES)
                        ));
                    }
                    let align = |v: u64| v.next_multiple_of(LBF16_CACHE_LINE);
                    let tile_bytes = align(elems / 2)
                        + align(elems)
                        + align(LBF16_LUT_BYTES as u64)
                        + align(u64::from(n_esc).max(1) * LBF16_ESC_PAIR_BYTES);
                    aligned_total = aligned_total.saturating_add(tile_bytes);
                }
                if aligned_total > slab {
                    return Err(format!(
                        "{name} cached aligned footprint ({aligned_total} B) exceeds reserved slab ({slab} B)"
                    ));
                }
                return Ok(());
            }
            cold_admitted
                .get_or_init(|| {
                    crate::hostmem::HostMemory::read()
                        .admit("Muse Glimmer LBF16 cold weight encoding", max_cold_job)
                        .map(|_| ())
                })
                .clone()?;
            let Some(_permit) = budget.acquire(lbf16_job_peak_bytes(mat, true)) else {
                return Ok(());
            };
            let tiled = encode_lbf16_mat(store, &lp, mat)?;
            Lbf16MatrixSpans::check_tiled_fits_slab(&tiled, n, k, tile_n)
                .map_err(|e| format!("{name}: {e}"))?;
            store_tiled(&path, &key, &tiled).map_err(|e| e.to_string())?;
            return Ok(());
        }
        match mat {
            Lbf16MatSpec::Plain(suffix, _, n, k, tile_n) => {
                let full_key = format!("{lp}{suffix}");
                let bytes = require_bf16(store, &full_key, &[u64::from(n), u64::from(k)])
                    .map_err(|e| e.to_string())?;
                let res = check_nk_escape_budget_le_bytes(
                    &name,
                    bytes,
                    n as usize,
                    k as usize,
                    tile_n as usize,
                    tile_max_esc_pairs,
                );
                advise_dontneed(bytes);
                res
            }
            Lbf16MatSpec::KvVlanes => {
                let k_bytes = require_bf16(store, &format!("{lp}self_attn.k_proj.weight"), &[kv, h])
                    .map_err(|e| e.to_string())?;
                let v_bytes = require_bf16(store, &format!("{lp}self_attn.v_proj.weight"), &[kv, h])
                    .map_err(|e| e.to_string())?;
                let max_pairs = tile_max_esc_pairs(u64::from(2 * KV_DIM) * u64::from(HIDDEN));
                let res = check_tile_escape_budget_slices(&name, 0, &[k_bytes, v_bytes], max_pairs);
                advise_dontneed(k_bytes);
                advise_dontneed(v_bytes);
                res
            }
        }
    };

    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 14);
    let mut jobs = Vec::with_capacity(N_LAYERS * LBF16_LAYER_MATS.len());
    for l in 0..N_LAYERS {
        for &mat in &LBF16_LAYER_MATS {
            jobs.push((l, mat));
        }
    }
    let next_job = std::sync::atomic::AtomicUsize::new(0);
    let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let stop_flag = std::sync::atomic::AtomicBool::new(false);
    crate::threads::scope(|sc| {
        for _ in 0..threads.min(jobs.len()) {
            sc.spawn(|| loop {
                if stop_flag.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                let idx = next_job.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= jobs.len() {
                    break;
                }
                let (l, mat) = jobs[idx];
                if let Err(e) = check_one(l, mat) {
                    stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                    budget.cancel();
                    let mut slot = first_err.lock().unwrap();
                    if slot.is_none() {
                        *slot = Some(e);
                    }
                    break;
                }
            });
        }
    })?;
    if let Some(e) = first_err.into_inner().unwrap() {
        return Err(e.into());
    }
    Ok(())
}

/// Compress (or reload from atomic `*.lbf16` disk cache) and upload all 52 Muse Glimmer layers
/// in `LBF16-4E` v7 format, returning uploaded device handles plus optional FP8 drafter `lm_head` kb.
fn upload_lbf16_weights(
    card: Card<'_>,
    layout: &ModelLayout,
    store: &SafetensorsStore,
    model_dir: &Path,
    spec: &ModelSpec,
    no_cache: bool,
    readout: Option<Readout>,
) -> Result<(Vec<Lbf16LayerWeights>, Option<i32>)> {
    if layout.lbf16.is_none() {
        return Err("LBF16 weight upload needs the LBF16 layout".into());
    }
    let p = &spec.text_prefix;
    let fingerprint = checkpoint_fingerprint(model_dir)?;
    let no_cache = no_cache || crate::weight_patch::view::is_edited(model_dir);
    let cache_dir = (!no_cache).then(|| default_cache_dir(model_dir));
    let min_upload_job = if no_cache {
        lbf16_job_peak_bytes(LBF16_LAYER_MATS[0], true).saturating_add(LBF16_COLD_HOST_RESERVE)
    } else {
        lbf16_job_peak_bytes(LBF16_LAYER_MATS[0], false)
    };
    let budget = Lbf16HostBudget::try_from_host(
        "Muse Glimmer LBF16 weight upload",
        min_upload_job,
    )?;
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 14);
    let t_start = std::time::Instant::now();
    let mut cache_hits = 0usize;
    let mut cache_misses = 0usize;
    let mut actual_hbm = 0u64;
    let mut raw_bf16 = 0u64;
    let mut total_esc_pairs = 0u64;

    let (layers, draft_lm_kb) = card.load(|link| {
        link.pool(|pool| {
            let draft_lm_kb = upload_shared(pool, store, p,
                [layout.embed_tokens, layout.lm_head, layout.final_norm, layout.rope_cos, layout.rope_sin],
                Some(&layout.draft), readout)?;
            let h = u64::from(HIDDEN);
            let mut layer_handles = Vec::with_capacity(N_LAYERS);

            let prepare_mat = |l: usize, spec: Lbf16MatSpec| -> std::result::Result<(String, ValidatedLbf16Matrix, bool, u64), String> {
                check_stop()?;
                let lp = format!("{p}layers.{l}.");
                let ls = &layout.layers[l];
                let (name, n, k, tile_n) = lbf16_mat_meta(l, spec);
                let dst = match spec {
                    Lbf16MatSpec::Plain(_, cname, _, _, _) => match cname {
                        "mlp.gate_proj" => ls.mlp_gate,
                        "mlp.up_proj" => ls.mlp_up,
                        "mlp.down_proj" => ls.mlp_down,
                        "self_attn.q_proj" => ls.q_proj,
                        "self_attn.gate_proj" => ls.gate_proj,
                        _ => ls.o_proj,
                    },
                    Lbf16MatSpec::KvVlanes => ls.kv_proj,
                };
                let raw = u64::from(n) * u64::from(k) * 2;
                if let Some(dir) = cache_dir.as_deref() {
                    let key = lbf16_mat_cache_key(store, &lp, l, spec, &fingerprint)?;
                    let path = cache_file_path(dir, &key);
                    if let Some(mapped) = load_mapped_tiled(&path, &key).map_err(|e| e.to_string())? {
                        lbf16_advise_source_dontneed(store, &lp, spec);
                        Lbf16MatrixSpans::check_mapped_fits_slab(&mapped, n, k, tile_n)
                            .map_err(|e| format!("{name}: {e}"))?;
                        let (validated, _end) =
                            Lbf16MatrixSpans::subspan_validated_mapped(dst, 0, mapped)
                                .map_err(|e| format!("{name}: {e}"))?;
                        return Ok((name, validated, true, raw));
                    }
                    let tiled = encode_lbf16_mat(store, &lp, spec)?;
                    Lbf16MatrixSpans::check_tiled_fits_slab(&tiled, n, k, tile_n)
                        .map_err(|e| format!("{name}: {e}"))?;
                    store_tiled(&path, &key, &tiled).map_err(|e| e.to_string())?;
                    let (validated, _end) = Lbf16MatrixSpans::subspan_validated(dst, 0, tiled)
                        .map_err(|e| format!("{name}: {e}"))?;
                    return Ok((name, validated, false, raw));
                }
                let tiled = encode_lbf16_mat(store, &lp, spec)?;
                Lbf16MatrixSpans::check_tiled_fits_slab(&tiled, n, k, tile_n)
                    .map_err(|e| format!("{name}: {e}"))?;
                let (validated, _end) = Lbf16MatrixSpans::subspan_validated(dst, 0, tiled)
                    .map_err(|e| format!("{name}: {e}"))?;
                Ok((name, validated, false, raw))
            };

            // Ordered-dispatch pipeline bounded by real cgroup-available host memory:
            // permits are acquired in exact consumer order (0..total_jobs) so progress is
            // guaranteed for every budget >= 0 (at least one job always runs) while both
            // running jobs and waiting results stay charged until consumed into `pool`.
            let total_jobs = N_LAYERS * LBF16_LAYER_MATS.len();
            type PreparedItem<'b> = (
                std::result::Result<(String, ValidatedLbf16Matrix, bool, u64), String>,
                BudgetPermit<'b>,
            );
            type QueuedJob<'b> = (usize, usize, Lbf16MatSpec, BudgetPermit<'b>);

            let work_state: std::sync::Mutex<(std::collections::VecDeque<QueuedJob<'_>>, bool)> =
                std::sync::Mutex::new((std::collections::VecDeque::new(), false));
            let work_cv = std::sync::Condvar::new();
            let done_slots: std::sync::Mutex<Vec<Option<PreparedItem<'_>>>> =
                std::sync::Mutex::new((0..total_jobs).map(|_| None).collect());
            let done_cv = std::sync::Condvar::new();
            let cancelled = std::sync::atomic::AtomicBool::new(false);

            let cancel_all = || {
                cancelled.store(true, std::sync::atomic::Ordering::SeqCst);
                budget.cancel();
                {
                    let mut w = work_state.lock().unwrap();
                    w.1 = true;
                    w.0.clear();
                }
                work_cv.notify_all();
                done_cv.notify_all();
            };

            let upload_res: Result<()> = crate::threads::scope_result(|sc| {
                // Dispatcher acquires permits strictly in consumer order 0..total_jobs.
                sc.spawn(|| {
                    for idx in 0..total_jobs {
                        if cancelled.load(std::sync::atomic::Ordering::Acquire) {
                            break;
                        }
                        let l = idx / LBF16_LAYER_MATS.len();
                        let spec = LBF16_LAYER_MATS[idx % LBF16_LAYER_MATS.len()];
                        let peak = lbf16_job_peak_bytes(spec, no_cache);
                        let Some(permit) = budget.acquire(peak) else {
                            break;
                        };
                        let mut w = work_state.lock().unwrap();
                        if w.1 || cancelled.load(std::sync::atomic::Ordering::Acquire) {
                            break;
                        }
                        w.0.push_back((idx, l, spec, permit));
                        work_cv.notify_one();
                    }
                    let mut w = work_state.lock().unwrap();
                    w.1 = true;
                    work_cv.notify_all();
                });

                // Workers validate/mmap or encode matrices and retain permits until consumed.
                for _ in 0..threads.min(total_jobs) {
                    sc.spawn(|| loop {
                        let item = {
                            let mut w = work_state.lock().unwrap();
                            loop {
                                if let Some(job) = w.0.pop_front() {
                                    break Some(job);
                                }
                                if w.1 {
                                    break None;
                                }
                                let Some(state) = crate::threads::wait_for_signal(&work_cv, w) else {
                                    break None;
                                };
                                w = state;
                            }
                        };
                        let Some((idx, l, spec, mut permit)) = item else {
                            break;
                        };
                        if cancelled.load(std::sync::atomic::Ordering::Acquire) {
                            drop(permit);
                            break;
                        }
                        let res = prepare_mat(l, spec);
                        let retained = match &res {
                            Ok((_, validated, _, _)) => validated.retained_host_bytes(),
                            Err(_) => 0,
                        };
                        permit.shrink_to(retained);
                        {
                            let mut slots = done_slots.lock().unwrap();
                            slots[idx] = Some((res, permit));
                        }
                        done_cv.notify_one();
                    });
                }

                // Consumer drains layers 0..N_LAYERS in deterministic order and releases each
                // permit immediately after feeding its matrix into `pool`.
                let mut err: Option<Box<dyn std::error::Error>> = None;
                'layers: for l in 0..N_LAYERS {
                    if let Err(e) = check_stop() {
                        err = Some(e.into());
                        cancel_all();
                        break;
                    }
                    let ls = &layout.layers[l];
                    let lp = format!("{p}layers.{l}.");
                    for (suffix, dst) in [
                        ("input_layernorm.weight", ls.in_norm),
                        ("post_attention_layernorm.weight", ls.post_attn_norm),
                        ("pre_feedforward_layernorm.weight", ls.pre_ff_norm),
                        ("post_feedforward_layernorm.weight", ls.post_ff_norm),
                    ] {
                        let name = format!("{lp}{suffix}");
                        let bytes = match require_bf16(store, &name, &[h]) {
                            Ok(b) => b,
                            Err(e) => {
                                err = Some(e);
                                cancel_all();
                                break 'layers;
                            }
                        };
                        if let Err(e) = pool.copy(&name, dst, bytes) {
                            err = Some(e);
                            cancel_all();
                            break 'layers;
                        }
                    }

                    if layout.cache.values8() {
                        let v = require_bf16(store, &format!("{lp}self_attn.v_proj.weight"), &[KV_DIM.into(), HIDDEN.into()]);
                        if let Err(e) = v.and_then(|v| upload_value_table(pool, store, l, &lp, ls.scale, v)) {
                            err = Some(e);
                            cancel_all();
                            break;
                        }
                    }
                    let mut uploaded: [Option<Lbf16UploadedMatrix>; 7] =
                        std::array::from_fn(|_| None);
                    for slot in 0..LBF16_LAYER_MATS.len() {
                        let idx = l * LBF16_LAYER_MATS.len() + slot;
                        let ready = {
                            let mut slots = done_slots.lock().unwrap();
                            loop {
                                if let Some(item) = slots[idx].take() {
                                    break Some(item);
                                }
                                if cancelled.load(std::sync::atomic::Ordering::Acquire) {
                                    break None;
                                }
                                let Some(state) = crate::threads::wait_for_signal(&done_cv, slots) else {
                                    break None;
                                };
                                slots = state;
                            }
                        };
                        let Some((res, permit)) = ready else {
                            err = Some("LBF16 worker pipeline cancelled".into());
                            cancel_all();
                            break 'layers;
                        };
                        let (name, validated, hit, raw) = match res {
                            Ok(v) => v,
                            Err(e) => {
                                drop(permit);
                                err = Some(e.into());
                                cancel_all();
                                break 'layers;
                            }
                        };
                        if hit {
                            cache_hits += 1;
                        } else {
                            cache_misses += 1;
                        }
                        raw_bf16 += raw;
                        total_esc_pairs += validated.esc_pairs();
                        actual_hbm += validated.hbm_bytes();
                        let packed = validated.pack_into_pool(&name, pool);
                        drop(permit);
                        match packed {
                            Ok(handle) => uploaded[slot] = Some(handle),
                            Err(e) => {
                                err = Some(e);
                                cancel_all();
                                break 'layers;
                            }
                        }
                    }
                    layer_handles.push(Lbf16LayerWeights {
                        mlp_gate: uploaded[0].take().unwrap(),
                        mlp_up: uploaded[1].take().unwrap(),
                        mlp_down: uploaded[2].take().unwrap(),
                        q_proj: uploaded[3].take().unwrap(),
                        gate_proj: uploaded[4].take().unwrap(),
                        o_proj: uploaded[5].take().unwrap(),
                        kv_proj: uploaded[6].take().unwrap(),
                    });
                }
                if let Some(e) = err {
                    return Err(e);
                }
                Ok(())
            });
            upload_res?;
            Ok((layer_handles, draft_lm_kb))
        })
    })?;

    let saved_pct = if raw_bf16 > 0 {
        (1.0 - (actual_hbm as f64 / raw_bf16 as f64)) * 100.0
    } else {
        0.0
    };
    let vm_hwm = process_vm_hwm_bytes()
        .map(|b| format!(", VmHWM={:.2} GiB", b as f64 / (1u64 << 30) as f64))
        .unwrap_or_default();
    eprintln!(
        "[mg-direct] LBF16-4E dense weights uploaded in {:.1} s (hits={cache_hits}, misses={cache_misses}, \
         {:.2} GiB compressed vs {:.2} GiB raw BF16, -{:.2}%, esc_pairs={total_esc_pairs}, \
         host_budget={:.2} GiB, host_peak={:.2} GiB{vm_hwm})",
        t_start.elapsed().as_secs_f64(),
        actual_hbm as f64 / (1u64 << 30) as f64,
        raw_bf16 as f64 / (1u64 << 30) as f64,
        saved_pct,
        budget.budget_bytes() as f64 / (1u64 << 30) as f64,
        budget.peak_used_bytes() as f64 / (1u64 << 30) as f64,
    );
    Ok((layers, draft_lm_kb))
}

/// Number of consecutive full 16K KV chunks fused into one pipelined decode DAG (`quad_chunks`).
const DECODE_QUAD_CHUNKS: usize = 4;

/// Fused decode plan for one tile height (`T = 1` or `T = 16`), using shared
/// `direct_pages::row_pipe` queries-as-rows attention (paired-V `PV256`, SRAM ping-pong,
/// zero dead query padding, no K/V re-staging of the chunks that have programs of their own).
pub(super) struct DecodePlan {
    pub(super) embed: PreparedDag,
    /// 13 groups (each 1 fused DAG for BF16/FP8, or per-half monotonic DAGs for LBF16;
    /// group 0 starts at L0; groups 1..13 start with `full_post(4g - 1)`).
    pub(super) groups: Vec<Vec<PreparedDag>>,
    /// The final full layer's post (`L51_post`), without or with final readout.
    pub(super) tail_no_readout: PreparedDag,
    pub(super) tail_readout: PreparedDag,
    /// Direct in-place chunk-0 page DAGs per full layer (`chunk0[g][pages - 1]`, `first = true`).
    pub(super) chunk0: Vec<[PreparedDag; PF_PAGES]>,
    /// Direct in-place 4-chunk pipelined DAGs per full layer (`quad_chunks[g][q]`, chunks `4q..4q+4`,
    /// with `first = true` on `c = 0` when `q == 0`).
    pub(super) quad_chunks: Vec<Vec<PreparedDag>>,
    /// Direct in-place single-chunk (4-page) DAGs per full layer, by chunk: those that no quad stands for ([`alone`]).
    pub(super) single_chunks: Vec<BTreeMap<usize, PreparedDag>>,
    /// Shared eDMA-staged page DAGs (`pages = 1..=4`, `first = false`), prepared only for >327K contexts.
    pub(super) staged_pages: Option<[PreparedDag; PF_PAGES]>,
}

/// The programs of a full layer's attention over some chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkRun {
    /// So many pages of chunk 0.
    First(usize),
    /// Four chunks from four times this one.
    Quad(usize),
    Single(usize),
    /// A copy of the chunk, then so many pages of it.
    Staged(usize, usize),
}

/// Whether chunk `c` has steps that read it by itself where the first `quads` quads exist: once the last chunk of
/// a quad holds a key the quad reads it.
const fn alone(c: usize, quads: usize) -> bool {
    c % DECODE_QUAD_CHUNKS != DECODE_QUAD_CHUNKS - 1 || c / DECODE_QUAD_CHUNKS >= quads
}

/// The programs that read the keys up to `end`, of a layer with the first `quads` quads and the single chunks `single`.
// TODO(rusty-bends-overhaul): every page of keys below `end` is read by one program, and the chunks ascend.
fn chunk_runs(end: u32, quads: usize, single: impl Fn(usize) -> bool, mut run: impl FnMut(ChunkRun)) {
    let mut c = 0;
    while c / DECODE_QUAD_CHUNKS < quads && MG_GRID.group_pages(end, c + DECODE_QUAD_CHUNKS - 1) > 0 {
        run(ChunkRun::Quad(c / DECODE_QUAD_CHUNKS));
        c += DECODE_QUAD_CHUNKS;
    }
    loop {
        let pages = MG_GRID.group_pages(end, c);
        if pages == 0 {
            break;
        }
        run(if c == 0 { ChunkRun::First(pages) } else if single(c) { ChunkRun::Single(c) } else { ChunkRun::Staged(c, pages) });
        c += 1;
    }
}

impl DecodePlan {
    pub(super) fn append_full_layer<'a>(
        &'a self,
        g: usize,
        end: u32,
        edma_stage: &'a [Vec<PreparedDag>],
        seq: &mut Vec<&'a PreparedDag>,
    ) {
        let (quads, single) = (&self.quad_chunks[g], &self.single_chunks[g]);
        // (a load without staged programs has every chunk of its context in place)
        chunk_runs(end, quads.len(), |c| self.staged_pages.is_none() || single.contains_key(&c), |run| match run {
            ChunkRun::First(pages) => seq.push(&self.chunk0[g][pages - 1]),
            ChunkRun::Quad(q) => seq.push(&quads[q]),
            ChunkRun::Single(c) => seq.push(&single[&c]),
            ChunkRun::Staged(c, pages) => {
                seq.push(&edma_stage[g][c - 1]);
                seq.extend(self.staged_pages.as_ref().map(|staged| &staged[pages - 1]));
            }
        });
    }

    /// Prepares the programs of every full layer that read quad `q`, or chunk `c`, in place: all or none.
    fn add_in_place(&mut self, session: &mut DagSession, rk: &RowPageKernels<'_>, views: &StepViews<'_>, run: ChunkRun) -> Result<()> {
        let made = each(session, 0..self.groups.len(), |session, g| {
            let layer = 4 * g + PF_SWA_FUSED;
            match run {
                ChunkRun::Quad(q) => prepare_decode_quad_dag(session, rk, &views.all.0, views.all.1, layer, q * DECODE_QUAD_CHUNKS),
                ChunkRun::Single(c) => prepare_decode_chunk_dag(session, rk, views, Some((layer, c)), PF_PAGES, false),
                _ => Err("not a program in place".into()),
            }
        }, |session, dag| Ok(session.release(dag)?))?;
        for (g, dag) in made.into_iter().enumerate() {
            match run {
                ChunkRun::Single(c) => drop(self.single_chunks[g].insert(c, dag)),
                _ => self.quad_chunks[g].push(dag),
            }
        }
        Ok(())
    }

    pub(super) fn append<'a>(
        &'a self,
        end: u32,
        include_embed: bool,
        readout: bool,
        edma_stage: &'a [Vec<PreparedDag>],
        seq: &mut Vec<&'a PreparedDag>,
    ) {
        if include_embed {
            seq.push(&self.embed);
        }
        for g in 0..self.groups.len() {
            for d in &self.groups[g] {
                seq.push(d);
            }
            self.append_full_layer(g, end, edma_stage, seq);
        }
        seq.push(if readout {
            &self.tail_readout
        } else {
            &self.tail_no_readout
        });
    }

    /// Every program, to be released.
    pub(super) fn all(self) -> impl Iterator<Item = PreparedDag> {
        let Self { embed, tail_no_readout, tail_readout, groups, chunk0, quad_chunks, single_chunks, staged_pages } = self;
        let layers = groups.into_iter().flatten().chain(chunk0.into_iter().flatten()).chain(quad_chunks.into_iter().flatten());
        [embed, tail_no_readout, tail_readout]
            .into_iter()
            .chain(layers)
            .chain(single_chunks.into_iter().flat_map(BTreeMap::into_values))
            .chain(staged_pages.into_iter().flatten())
    }
}

/// Per-layer block DAGs prepared ONLY for `--calibrate-fp8` (never allocated in normal runs).
pub(super) enum CalibLayer {
    Swa(PreparedDag),
    Full {
        group: usize,
        pre: PreparedDag,
        post: PreparedDag,
    },
}

pub(super) struct CalibDags {
    pub(super) layers: Vec<CalibLayer>,
}

impl CalibDags {
    /// Every program, to be released.
    fn all(self) -> impl Iterator<Item = PreparedDag> {
        self.layers.into_iter().flat_map(|l| {
            let (first, second) = match l {
                CalibLayer::Swa(d) => (d, None),
                CalibLayer::Full { pre, post, .. } => (pre, Some(post)),
            };
            std::iter::once(first).chain(second)
        })
    }
}

/// Prints what `programs`, which run one after the other, take on the device's clock and on the host, by kind, and the
/// dispatches of the first program of each kind.
fn profile_programs(session: &mut DagSession, at: &str, programs: &[(&str, &PreparedDag)]) {
    use direct_trace::{capture, Split};
    // Device start and end of every program and the gaps between them (50 MHz ticks), with the host's own time around each:
    // [count, span, gap to the one before, host].
    let mut host: BTreeMap<&str, (u32, f64, f64, f64)> = BTreeMap::new();
    let dags: Vec<&PreparedDag> = programs.iter().map(|p| p.1).collect();
    match session.run_sequence_traced(&dags) {
        Ok(seq) => {
            for (&(kind, _), run) in programs.iter().zip(&seq.runs) {
                let e = host.entry(kind).or_default();
                let h = &run.host;
                let spent = h.validation + h.mme_setup + h.mme_apply + h.mme_reset + h.encoding + h.submission
                    + h.counters + h.clear_readback + h.mme_check + h.mme_readback;
                e.0 += 1;
                if let Some(m) = run.device {
                    e.1 += m.span_ticks as f64 / 50.0;
                    e.2 += m.gap_ticks.unwrap_or(0) as f64 / 50.0;
                }
                e.3 += spent.as_secs_f64() * 1e6;
            }
            eprintln!("[mg-pf-prof] {at} marked sequence wall_ms={:.2}", seq.wall.as_secs_f64() * 1e3);
        }
        Err(e) => eprintln!("[mg-pf-prof] {at} no program markers: {e}"),
    }
    // Each distinct program is captured once; repeats are scaled by their count.
    let mut unique: Vec<(&str, &PreparedDag, u64)> = Vec::new();
    for &(kind, dag) in programs {
        match unique.iter_mut().find(|u| std::ptr::eq(u.1, dag)) {
            Some(u) => u.2 += 1,
            None => unique.push((kind, dag, 1)),
        }
    }
    let mut dev: BTreeMap<&str, Split> = BTreeMap::new();
    let mut shown = std::collections::BTreeSet::new();
    for (kind, dag, times) in unique {
        // Not every program can be traced; the host times above still stand.
        let (split, steps) = match capture(session, dag) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("[mg-pf-prof] {at} {kind}: no device trace: {e}");
                continue;
            }
        };
        dev.entry(kind).or_default().add(&split, times);
        if shown.insert(kind) {
            for s in steps {
                let (start, end) = (s.start as f64 / 50.0, s.end as f64 / 50.0);
                eprintln!("[mg-pf-step] {at} {kind} {} {:?} {start:.2} {end:.2}", s.engine, s.nodes);
            }
        }
    }
    for (kind, (n, span, gap, us)) in &host {
        let line = format!("[mg-pf-prof] {at} {kind}: programs={n} device_ms={:.2} gap_ms={:.2} host_ms={:.2}", span / 1e3, gap / 1e3, us / 1e3);
        match dev.get(kind) {
            Some(split) => eprintln!("{line} {split}"),
            None => eprintln!("{line}"),
        }
    }
}

/// Common view of T=1 or T=16 scratch and kernel slots for shared decode DAG builders.
pub(super) struct DecodeView {
    block: bool,
    t: u32,
    q_rows: u32,
    cursor: Span,
    /// Where the rows of a block stand and what they see. None: a single row.
    table: Option<Span>,
    res: [Span; 3],
    kept: Option<Kept>,
    nrm_a: Span,
    nrm_b: Span,
    q_buf: Span,
    kv_buf: Span,
    gate_buf: Span,
    q_grouped: Span,
    ao_flat: Span,
    o_buf: Span,
    mlp_gate: Span,
    mlp_up: Span,
    mlp_act: Span,
    mlp_down: Span,
    taps_cat: Option<Span>,
    f8: F8,
    s_rmsnorm: Slot,
    s_post_norm_add: Slot,
    s_attn_prep_rope: Slot,
    s_attn_prep_nope: Slot,
    rows: Rows,
    ends: Ends,
    s_swiglu: Slot,
    s_copy: Option<Slot>,
    s_copy_q: Slot,
    f8_norm_in: Option<Slot>,
    f8_swiglu: Option<Slot>,
}

/// The rows of a step's programs. The matrix products and the kernels that take each row by itself run
/// once over the rows of every lane; the attention over a lane's own caches runs for each lane.
pub(super) struct StepViews<'a> {
    all: (DecodeView, &'a ModelLayout),
    /// By lane, its rows of `all`. A step of one lane has the same view there.
    lanes: Vec<(DecodeView, &'a ModelLayout)>,
    /// What the attention of the window layers of a program gives, of all rows, where several lanes write
    /// it: a program may write a buffer again only as a whole.
    outs: Option<[Span; PF_SWA_FUSED]>,
}

impl<'a> StepViews<'a> {
    /// A step of one lane: of a drafted block's rows (`block`), or of one row.
    fn one(block: bool, slots: Slots, layout: &'a ModelLayout) -> Self {
        let view = || (DecodeView::new(block, slots, layout), layout);
        Self { all: view(), lanes: vec![view()], outs: None }
    }

    /// Of a drafted block of each of `lanes`, whose rows lie one lane behind the other in the buffers of
    /// `all`; `wide`: the kernels over so many rows.
    // TODO(rusty-bends-overhaul): the rows of `all` are those of `lanes`, each once and in their order.
    pub(super) fn joint([one, wide]: [Slots; 2], all: &'a ModelLayout, lanes: &'a [ModelLayout], outs: [Span; PF_SWA_FUSED]) -> Self {
        let mut whole = DecodeView::new(true, wide, all);
        whole.t = ROWS * lanes.len() as u32;
        Self { all: (whole, all), lanes: lanes.iter().map(|l| (DecodeView::new(true, one, l), l)).collect(), outs: Some(outs) }
    }

    // TODO(rusty-bends-overhaul): even in a joint step q_rows counts the rows of one lane's head.
    fn query_head_bytes(&self) -> u64 {
        u64::from(self.all.0.q_rows * HEAD_DIM) * self.all.1.cache.query().bytes()
    }

    /// Where the attention's output goes at `window`'s place in a program: of all rows, and of each lane.
    // TODO(rusty-bends-overhaul): the lanes' parts are disjoint and fill the whole.
    fn attention_out(&self, window: Option<usize>) -> Result<(Span, Vec<Span>)> {
        let of = |v: &DecodeView| f8_in(v.f8, |a| a.ao, v.ao_flat);
        let Some(whole) = window.and_then(|idx| self.outs.map(|outs| outs[idx])) else {
            return Ok((of(&self.all.0), self.lanes.iter().map(|(v, _)| of(v)).collect()));
        };
        let each = whole.bytes() / self.lanes.len() as u64;
        let lanes = (0..self.lanes.len() as u64).map(|i| Ok(whole.subspan(i * each, each)?)).collect::<Result<_>>()?;
        Ok((whole, lanes))
    }

    /// What the programs write more than once.
    pub(super) fn reuse(&self) -> Vec<Span> {
        self.all.0.reuse(self.all.1)
    }
}

impl DecodeView {
    fn new(block: bool, slots: Slots, layout: &ModelLayout) -> Self {
        if block {
            let sc = &layout.block;
            let f8 = fp8_ctx(slots, layout, |l| l.block);
            Self {
                block: true,
                t: ROWS,
                q_rows: BLOCK_Q_ROWS,
                cursor: sc.cursor,
                table: Some(sc.rows),
                res: [sc.res_a, sc.res_b, sc.res_c],
                kept: sc.kept,
                nrm_a: sc.nrm_a,
                nrm_b: sc.nrm_b,
                q_buf: sc.q_buf,
                kv_buf: sc.kv_buf,
                gate_buf: sc.gate_buf,
                q_grouped: sc.q_grouped,
                ao_flat: sc.ao_flat,
                o_buf: sc.o_buf,
                mlp_gate: sc.mlp_gate,
                mlp_up: sc.mlp_up,
                mlp_act: sc.mlp_act,
                mlp_down: sc.mlp_down,
                taps_cat: Some(sc.taps_cat),
                f8,
                s_rmsnorm: slots.rmsnorm_rows,
                s_post_norm_add: slots.post_norm_add_rows,
                s_attn_prep_rope: slots.attn_prep_vp_rope_rows,
                s_attn_prep_nope: slots.attn_prep_vp_nope_rows,
                rows: Rows::Block,
                ends: slots.ends,
                s_swiglu: slots.swiglu_rows,
                s_copy: Some(slots.copy_rows),
                s_copy_q: slots.copy_q_rows,
                f8_norm_in: f8.map(|f| f.0.norm_in_rows),
                f8_swiglu: f8.map(|f| f.0.swiglu_rows),
            }
        } else {
            let sc = &layout.scratch;
            let f8 = fp8_ctx(slots, layout, |l| l.t1);
            Self {
                block: false,
                t: 1,
                q_rows: T1_Q_ROWS,
                cursor: sc.cursor,
                table: None,
                res: [sc.res_a, sc.res_b, sc.res_c],
                kept: sc.kept,
                nrm_a: sc.nrm_a,
                nrm_b: sc.nrm_b,
                q_buf: sc.q_buf,
                kv_buf: sc.kv_buf,
                gate_buf: sc.gate_buf,
                q_grouped: sc.q_grouped,
                ao_flat: sc.ao_flat,
                o_buf: sc.o_buf,
                mlp_gate: sc.mlp_gate,
                mlp_up: sc.mlp_up,
                mlp_act: sc.mlp_act,
                mlp_down: sc.mlp_down,
                taps_cat: None,
                f8,
                s_rmsnorm: slots.rmsnorm_layer,
                s_post_norm_add: slots.post_norm_add,
                s_attn_prep_rope: slots.attn_prep_vp_rope_t1,
                s_attn_prep_nope: slots.attn_prep_vp_nope_t1,
                rows: Rows::One,
                ends: slots.ends,
                s_swiglu: slots.swiglu,
                s_copy: None,
                s_copy_q: slots.copy_q_t1,
                f8_norm_in: f8.map(|f| f.0.norm_in),
                f8_swiglu: f8.map(|f| f.0.swiglu),
            }
        }
    }

    fn layer_io(&self, layout: &ModelLayout, layer: usize) -> (Span, Span, Span) {
        if self.block {
            layout.block.layer_io(layer)
        } else {
            layout.scratch.layer_io(layer)
        }
    }

    fn reuse(&self, layout: &ModelLayout) -> Vec<Span> {
        let pg = &layout.pages;
        let mut r = vec![
            if self.block { layout.block.logits_out } else { layout.scratch.logits_out },
            self.res[0], self.res[1], self.res[2],
            self.nrm_a, self.nrm_b,
            self.q_buf, self.kv_buf, self.gate_buf, self.q_grouped,
            self.ao_flat, self.o_buf,
            self.mlp_gate, self.mlp_up, self.mlp_act, self.mlp_down,
        ];
        if let Some((_, a)) = self.f8 {
            r.extend([a.nrm_a, a.nrm_b, a.ao, a.act]);
        }
        if let Some(lb) = &layout.lbf16 {
            r.extend(lb.sram_banks);
        }
        r.extend(pg.decode_scores);
        r.extend(pg.decode_probs);
        r
    }
}

// TODO(rusty-bends-overhaul): the last verified position is inside the allocated KV cache.
fn verifier_end(base: u32, max_kv: u32) -> Result<u32> {
    let end = base.checked_add(ROWS).filter(|&e| e <= max_kv)
        .ok_or("verifier block exceeds target context")?;
    Ok(end)
}

pub(super) fn build_embed_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<Vec<Node>> {
    let sc = &layout.scratch;
    let args = texts.programs[slots.embed].args(&[layout.embed_tokens, sc.tok_id, sc.res_a])?;
    let cur_lines = layout.pages.group_cursors_view(layout.kv_chunks)?;
    Ok(vec![
        Node {
            op: Operation::Tpc(bound.launch(b, slots.embed, &args)?),
            after: vec![],
        },
        Node {
            op: row_pipe::cursors(b, rk, sc.cursor, cur_lines, layout.kv_chunks, KV_CHUNK)?,
            after: vec![],
        },
    ])
}

/// The cast and the multiplier must describe the same checkpoint and the same projection.
// TODO(rusty-bends-overhaul): an FP8 input has exactly one byte per hidden value and its own output span.
pub(super) fn head_norm(
    launch: impl Fn(Slot, &[Span], &[u32]) -> Result<Operation>,
    slot: Slot,
    [res, norm, hidden]: [Span; 3],
    input: Option<Span>,
    scale: Option<HeadScale>,
) -> Result<(Node, Span, f32)> {
    let eps = super::RMS_EPS.to_bits();
    let (op, src, mult) = match (scale, input) {
        (Some(s), Some(dst)) if dst.bytes() * 2 == hidden.bytes() =>
            (launch(slot, &[res, norm, hidden, dst], &[eps, 0, s.cast.to_bits()])?, dst, s.mult),
        (None, None) => (launch(slot, &[res, norm, hidden], &[eps, 0])?, hidden, OUT_MULT),
        _ => return Err("output layer scale and activation layout disagree".into()),
    };
    Ok((Node { op, after: vec![] }, src, mult))
}

pub(super) fn build_readout_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<Vec<Node>> {
    let sc = &layout.scratch;
    let slot = slots.head_norm8.map_or(slots.rmsnorm_final, |s| s[0]);
    let (norm, input, mult) = head_norm(bound.binder(b), slot, [sc.final_residual(), layout.final_norm, sc.nrm_a], sc.head_input, slots.head_scale)?;
    let mut nodes = vec![norm];
    let spans = [input, layout.lm_head, sc.logits_raw, sc.logits_out];
    let dense = |n| Dense::proj(sc.head_input.is_some(), 1, HIDDEN, n);
    append_head_nodes(&mut nodes, bound.binder(b), &slots.head_cap[0], dense, spans, [mult, SOFTCAP])?;
    let list = texts.programs[slots.row_list[0]].args(&[sc.logits_out, sc.list])?;
    nodes.push(Node { op: Operation::Tpc(bound.launch(b, slots.row_list[0], &list)?), after: vec![] });
    Ok(nodes)
}

/// Appends the readout of the vocabulary by blocks of its columns: the products `dense` over the rows `input` and the blocks of
/// `weights`, and the factor and cap `scale` of each block's logits into the whole rows `out`. A block's cap stands behind the
/// product of the next block, which it runs beside; `raw` holds the products one behind the other.
///
/// The rows of two blocks lie between each other, and the SDK takes a launch for the writer of all bytes from its first to its last
/// one. So every cap declares the whole of `out` and waits for the cap before it, `out` belongs to the spans that the program
/// writes more than once, and a reader waits for the last cap alone. `launch` binds a kernel to its views.
pub(super) fn append_head_nodes(
    nodes: &mut Vec<Node>,
    launch: impl Fn(Slot, &[Span], &[u32]) -> Result<Operation>,
    caps: &[Slot; HEAD_BLOCKS],
    dense: impl Fn(u32) -> Dense,
    [input, weights, raw, out]: [Span; 4],
    scale: [f32; 2],
) -> Result<()> {
    let column = |s: Span| s.bytes() / u64::from(VOCAB_PAD);
    let mut before = None;
    let mut settle = |nodes: &mut Vec<Node>, cap: Option<Operation>| {
        if let Some(op) = cap {
            nodes.push(Node { op, after: before.replace(nodes.len()).into_iter().collect() });
        }
    };
    let mut held = None;
    for (j, &slot) in caps.iter().enumerate() {
        let (first, columns) = (HEAD_BLOCK * j as u32, head_columns(j));
        let block = |s: Span| s.subspan(u64::from(first) * column(s), u64::from(columns) * column(s));
        let one = block(raw)?;
        for op in dense(columns).products([input, block(weights)?, one])? {
            nodes.push(Node { op, after: vec![] });
        }
        settle(nodes, held.take());
        held = Some(launch(slot, &[one, out], &[scale[0].to_bits(), scale[1].to_bits(), VOCAB as u32, first])?);
    }
    settle(nodes, held);
    Ok(())
}

/// Puts the operations of `part`, whose edges count from its own first one, behind `nodes`.
pub(super) fn append_part(nodes: &mut Vec<Node>, part: Vec<Node>) {
    let first = nodes.len();
    nodes.extend(part.into_iter().map(|mut n| {
        n.after.iter_mut().for_each(|a| *a += first);
        n
    }));
}

/// The embeddings of the rows of `all`, and each lane's position in every chunk of its caches.
pub(super) fn build_block_embed_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    all: &ModelLayout,
    lanes: &[ModelLayout],
) -> Result<Vec<Node>> {
    let sc = &all.block;
    let args = texts.programs[slots.embed_rows].args(&[all.embed_tokens, sc.tok_ids, sc.res_a])?;
    let mut nodes = vec![Node { op: Operation::Tpc(bound.launch(b, slots.embed_rows, &args)?), after: vec![] }];
    for l in lanes {
        let lines = l.pages.group_cursors_view(l.kv_chunks)?;
        nodes.push(Node { op: row_pipe::cursors(b, rk, l.block.cursor, lines, l.kv_chunks, KV_CHUNK)?, after: vec![] });
    }
    Ok(nodes)
}

/// The readout of the `rows` rows of a drafted step, with kernels over so many.
pub(super) fn build_block_readout_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    rows: u32,
) -> Result<Vec<Node>> {
    let sc = &layout.block;
    let slot = slots.head_norm8.map_or(slots.rmsnorm_plain_rows, |s| s[1]);
    let (norm, input, mult) = head_norm(bound.binder(b), slot, [sc.final_residual(), layout.final_norm, sc.nrm_a], sc.head_input, slots.head_scale)?;
    let mut nodes = vec![norm];
    let spans = [input, layout.lm_head, sc.logits_raw, sc.logits_out];
    let dense = |n| Dense::proj(sc.head_input.is_some(), rows, HIDDEN, n);
    append_head_nodes(&mut nodes, bound.binder(b), &slots.head_cap[1], dense, spans, [mult, SOFTCAP])?;
    let lists = texts.programs[slots.row_list[1]].args(&[sc.logits_out, sc.lists])?;
    nodes.push(Node { op: Operation::Tpc(bound.launch(b, slots.row_list[1], &lists)?), after: vec![] });
    Ok(nodes)
}

/// Build validated tensor args for `mg_attn_prep_vp_gaudi2.o` on a full-attention layer with
/// dynamic `kv_chunks` (`k_cache [128, 16384, 2, kv_chunks]`, `v_cache [256, 4096, kv_chunks*4]`).
#[allow(clippy::too_many_arguments)]
pub(super) fn attn_prep_vp_nope_args(
    prog: super::abi::Program,
    t: u32,
    q_dims: &[u32],
    layout: &ModelLayout,
    q_buf: Span,
    kv_buf: Span,
    cursor: Span,
    scale: Span,
    q_grouped: Span,
    k_cache: Span,
    v_cache: Span,
) -> Result<Vec<g2cf_exec::tpc::Tensor>> {
    let kc = layout.kv_chunks;
    let vp = kc * PF_PAGES as u32;
    let k_dims = [HEAD_DIM, KV_CHUNK, N_KV_HEADS, kc];
    let v_dims = [2 * HEAD_DIM, PF_PAGE, vp];
    let q_in = [Q_DIM, t];
    let kv_in = [2 * KV_DIM, t];
    let rope_dims = [HEAD_DIM, MAX_CTX];
    let table = [64];
    let mut args: Vec<(Span, &[u32])> = vec![
        (q_buf, &q_in),
        (kv_buf, &kv_in),
        (cursor, &[1]),
        (layout.rope_cos, &rope_dims),
        (layout.rope_sin, &rope_dims),
    ];
    if layout.cache.values8() {
        args.push((scale, &table));
    }
    args.extend([(q_grouped, q_dims), (k_cache, &k_dims[..]), (v_cache, &v_dims)]);
    prog.args_with_dims(&args, prog.sig.scalars)
}

/// Operands of a paired-KV prep of a sliding-window layer: `inputs` (Q, KV, cursor, RoPE cos and
/// sin), the layer's scale table when the values are stored as FP8, a drafted block's table (`block`), `outputs` (Q rows, K and V
/// caches).
pub(super) fn attn_prep_vp_rope_views(values8: bool, inputs: [Span; 5], scale: Span, block: Option<Span>, outputs: [Span; 3]) -> Vec<Span> {
    inputs.into_iter().chain(values8.then_some(scale)).chain(block).chain(outputs).collect()
}

/// Append input norm (unless the last kernel of the layer below made it: `normed`), Q/KV/gate projections, and Q/K norm + RoPE +
/// paired-KV scatter for one decode layer.
#[allow(clippy::too_many_arguments)]
fn append_decode_pre_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    views: &StepViews<'_>,
    texts: &Texts,
    layer: usize,
    normed: bool,
    lbf16: Option<PackedStep<'_>>,
) -> Result<()> {
    let (v, layout) = (&views.all.0, views.all.1);
    let ls = &layout.layers[layer];
    let fp8 = v.f8.is_some();
    let (inp, _, _) = v.layer_io(layout, layer);
    let nrm_in = f8_in(v.f8, |a| a.nrm_a, v.nrm_a);
    let norm_id = if !normed {
        let op_norm = scaled_op(b, bound, texts, v.s_rmsnorm, v.f8_norm_in, &[inp, ls.in_norm], ls.scale, &[nrm_in])?;
        let id = nodes.len();
        nodes.push(Node { op: op_norm, after: vec![] });
        Some(id)
    } else {
        None
    };
    let prep_after = if let Some(step) = lbf16 {
        step.bind(b, layer).pre(nodes, v.t, v.nrm_a, [v.q_buf, v.kv_buf, v.gate_buf], norm_id.as_slice())?
    } else {
        for op in Dense::proj(fp8, v.t, HIDDEN, Q_DIM).products([nrm_in, ls.q_proj, v.q_buf])? {
            nodes.push(Node { op, after: vec![] });
        }
        for op in Dense::proj(fp8, v.t, HIDDEN, 512).products([nrm_in, ls.kv_proj, v.kv_buf])? {
            nodes.push(Node { op, after: vec![] });
        }
        for op in Dense::proj(fp8, v.t, HIDDEN, Q_DIM).products([nrm_in, ls.gate_proj, v.gate_buf])? {
            nodes.push(Node { op, after: vec![] });
        }
        Vec::new()
    };
    let full = is_full_layer(layer);
    for (v, layout) in &views.lanes {
        let ls = &layout.layers[layer];
        let prep_slot = if full { v.s_attn_prep_nope } else { v.s_attn_prep_rope };
        let args = if full {
            attn_prep_vp_nope_args(
                texts.programs[prep_slot],
                v.t,
                &[HEAD_DIM, v.q_rows, N_KV_HEADS],
                layout,
                v.q_buf,
                v.kv_buf,
                v.cursor,
                ls.scale,
                v.q_grouped,
                ls.k_cache,
                ls.v_cache,
            )?
        } else {
            texts.programs[prep_slot].args(&attn_prep_vp_rope_views(
                layout.cache.values8(),
                [v.q_buf, v.kv_buf, v.cursor, layout.rope_cos, layout.rope_sin],
                ls.scale,
                v.table,
                [v.q_grouped, ls.k_cache, ls.v_cache],
            ))?
        };
        nodes.push(Node { op: Operation::Tpc(bound.launch(b, prep_slot, &args)?), after: prep_after.clone() });

        // For Context Radar, copy the kept layer's dense [128, 16*T, 2] query planes before the next layer overwrites q_grouped.
        if let Some(kq) = v.kept.and_then(|k| k.query(layer)).filter(|_| full) {
            let active = v.q_grouped.bytes() / u64::from(N_KV_HEADS);
            for head in 0..u64::from(N_KV_HEADS) {
                let src = v.q_grouped.subspan(head * active, active)?;
                let dst = kq.subspan(head * active, active)?;
                let cargs = texts.programs[v.s_copy_q].args(&[src, dst])?;
                nodes.push(Node { op: Operation::Tpc(bound.launch(b, v.s_copy_q, &cargs)?), after: vec![] });
            }
        }
    }
    Ok(())
}

/// Append sliding-window attention of one decode layer over its ring using `direct_pages::row_pipe`
/// (zero K/V staging, zero query padding, SRAM score/prob/partial ping-pong).
#[allow(clippy::too_many_arguments)]
fn append_decode_swa_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    rk: &RowPageKernels<'_>,
    views: &StepViews<'_>,
    layer: usize,
    idx_in_group: usize,
) -> Result<()> {
    let (v, pg) = (&views.all.0, &views.all.1.pages);
    let q_head_bytes = views.query_head_bytes();
    let mut pipe = RowPipeline::new(rk, v.q_rows, HEAD_DIM, pg.decode_scores, pg.decode_probs)?;
    for (v, layout) in &views.lanes {
        let (ls, pg) = (&layout.layers[layer], &layout.pages);
        for head in 0..N_KV_HEADS as usize {
            pipe.unit(b, nodes, &RowUnit {
                queries: v.q_grouped.subspan(head as u64 * q_head_bytes, q_head_bytes)?,
                keys: ls.k_swa_head(head)?,
                key_rows: SWA_RING,
                values_pair: ls.v_cache,
                partial: pg.decode_swa_part_unit(idx_in_group, v.q_rows, head)?,
                stats: pg.decode_swa_stats_unit(idx_in_group, v.q_rows, head)?,
                mask: RowMask::Ring {
                    cursor: v.cursor,
                    block_t: v.t,
                    t0: 0,
                    window: SLIDING_WINDOW,
                    ring: SWA_RING,
                },
                block: v.table,
            }, None, None)?;
        }
    }
    pipe.finish(nodes);
    Ok(())
}

/// Append the end of the attention over its sums (of values and of weights, as `row_pipe` leaves them; `window`: the place of a
/// window layer's among those of its program), o_proj, post-attn norm,
/// MLP, post-ff norm, optional activation steering, and optional DFlash2 residual tap copy. `next`: the layer whose projections
/// follow in the same program; its input norm comes with this layer's last one, unless steering changes the rows between.
#[allow(clippy::too_many_arguments)]
fn append_decode_post_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    views: &StepViews<'_>,
    texts: &Texts,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    layer: usize,
    window: Option<usize>,
    next: Option<usize>,
    lbf16: Option<PackedStep<'_>>,
) -> Result<()> {
    let (v, layout) = (&views.all.0, views.all.1);
    let ls = &layout.layers[layer];
    let fp8 = v.f8.is_some();
    let (inp, mid, out) = v.layer_io(layout, layer);
    let (ao_dst, ao_lanes) = views.attention_out(window)?;
    let ends_of = |v: &DecodeView| EndKernels { b, bound, texts, bf16: v.ends, fp8: v.f8.map(|f| f.0.ends), rows: v.rows };
    let gate_start = nodes.len();
    for ((v, layout), out) in views.lanes.iter().zip(ao_lanes) {
        let pg = &layout.pages;
        let sums = window.map_or_else(|| pg.decode_sums(v.q_rows), |idx| pg.decode_swa_sums(idx, v.q_rows))?;
        nodes.push(Node { op: ends_of(v).attn_out(layer, sums, v.gate_buf, ls.scale, out)?, after: vec![] });
    }
    let ends = ends_of(v);
    if let Some(step) = lbf16 {
        let res = ends.resnorm(false, [v.o_buf, ls.post_attn_norm, inp, ls.pre_ff_norm], ls.scale, [mid, v.nrm_b])?;
        let swi = scaled_op(b, bound, texts, v.s_swiglu, None, &[v.mlp_gate, v.mlp_up], ls.scale, &[v.mlp_act])?;
        // One barrier for all lane gates keeps the unpacker's dependency list bounded.
        for id in gate_start + 1..nodes.len() {
            nodes[id].after.push(id - 1);
        }
        let after = [nodes.len() - 1];
        let down_barrier = step.bind(b, layer).post(nodes, v.t,
            [ao_dst, v.o_buf, v.nrm_b, v.mlp_gate, v.mlp_up, v.mlp_act, v.mlp_down], &after, [res], swi)?;
        let op_end = if let Some(n) = next.filter(|_| ends_with_next_norm(steer, layer)) {
            let above = &layout.layers[n];
            ends.resnorm(true, [v.mlp_down, ls.post_ff_norm, mid, above.in_norm], above.scale, [out, v.nrm_a])?
        } else {
            let args = texts.programs[v.s_post_norm_add].args(&[v.mlp_down, ls.post_ff_norm, mid, out])?;
            Operation::Tpc(bound.launch(b, v.s_post_norm_add, &args)?)
        };
        nodes.push(Node { op: op_end, after: down_barrier });
    } else {
        for op in Dense::proj(fp8, v.t, Q_DIM, HIDDEN).products([ao_dst, ls.o_proj, v.o_buf])? {
            nodes.push(Node { op, after: vec![] });
        }
        let nrm_mlp = f8_in(v.f8, |a| a.nrm_b, v.nrm_b);
        let op = ends.resnorm(false, [v.o_buf, ls.post_attn_norm, inp, ls.pre_ff_norm], ls.scale, [mid, nrm_mlp])?;
        nodes.push(Node { op, after: vec![] });
        for op in Dense::proj(fp8, v.t, HIDDEN, INTER).products([nrm_mlp, ls.mlp_gate, v.mlp_gate])? {
            nodes.push(Node { op, after: vec![] });
        }
        for op in Dense::proj(fp8, v.t, HIDDEN, INTER).products([nrm_mlp, ls.mlp_up, v.mlp_up])? {
            nodes.push(Node { op, after: vec![] });
        }
        let act_dst = f8_in(v.f8, |a| a.act, v.mlp_act);
        let op_swi = scaled_op(b, bound, texts, v.s_swiglu, v.f8_swiglu, &[v.mlp_gate, v.mlp_up], ls.scale, &[act_dst])?;
        nodes.push(Node { op: op_swi, after: vec![] });
        for op in Dense::proj(fp8, v.t, INTER, HIDDEN).products([act_dst, ls.mlp_down, v.mlp_down])? {
            nodes.push(Node { op, after: vec![] });
        }
        let op = if let Some(n) = next.filter(|_| ends_with_next_norm(steer, layer)) {
            let above = &layout.layers[n];
            let input = f8_in(v.f8, |a| a.nrm_a, v.nrm_a);
            ends.resnorm(true, [v.mlp_down, ls.post_ff_norm, mid, above.in_norm], above.scale, [out, input])?
        } else {
            let args = texts.programs[v.s_post_norm_add].args(&[v.mlp_down, ls.post_ff_norm, mid, out])?;
            Operation::Tpc(bound.launch(b, v.s_post_norm_add, &args)?)
        };
        nodes.push(Node { op, after: vec![] });
    }
    let final_out = match steer {
        Some((sk, sl, st)) if sl == layer => {
            let steer_out = if v.block {
                layout.block.steer.ok_or("missing block steer span")?.2
            } else {
                layout.scratch.steer.ok_or("missing t1 steer span")?.2
            };
            nodes.push(Node {
                op: sk.launch(b, [out, st.r, st.doses, steer_out], HIDDEN, v.t / views.lanes.len() as u32, views.lanes.len() as u32)?,
                after: vec![],
            });
            steer_out
        }
        _ => out,
    };
    if let (Some(taps_cat), Some(s_copy)) = (v.taps_cat, v.s_copy) {
        if let Some(tap_idx) = TAP_LAYERS.iter().position(|&l| l == layer) {
            let slice_bytes = u64::from(HIDDEN) * u64::from(v.t) * 2;
            let dst = taps_cat.subspan(tap_idx as u64 * slice_bytes, slice_bytes)?;
            let a5 = texts.programs[s_copy].args(&[final_out, dst])?;
            nodes.push(Node { op: Operation::Tpc(bound.launch(b, s_copy, &a5)?), after: vec![] });
        }
    }
    Ok(())
}

/// The operations of one decode chunk (`pages` pages, `1..=4`, of 2 KV heads each) reading either directly
/// from `layout.layers[layer]` (`src = Some((layer, chunk))`) or from the eDMA staging buffer
/// (`src = None`), and folding online into `(decode_ao_acc, decode_stats_acc)`.
fn decode_chunk_nodes(
    b: &DagBinder<'_>,
    rk: &RowPageKernels<'_>,
    views: &StepViews<'_>,
    src: Option<(usize, usize)>,
    pages: usize,
    first: bool,
) -> Result<Vec<Node>> {
    let (v, pg) = (&views.all.0, &views.all.1.pages);
    let q_head_bytes = views.query_head_bytes();
    let mut pipe = RowPipeline::new(rk, v.q_rows, HEAD_DIM, pg.decode_scores, pg.decode_probs)?;
    let mut nodes = Vec::with_capacity(views.lanes.len() * (pages * N_KV_HEADS as usize * 3 + 1));
    for page in 0..pages {
        for (v, layout) in &views.lanes {
            let pg = &layout.pages;
            let (cursor, values_pair) = match src {
                Some((l, c)) => (pg.group_cursor(c)?, layout.layers[l].v_page(c, page)?),
                None => (pg.stage_cursor_scalar()?, pg.stage_v_page(page)?),
            };
            for head in 0..N_KV_HEADS as usize {
                pipe.unit(b, &mut nodes, &RowUnit {
                    queries: v.q_grouped.subspan(head as u64 * q_head_bytes, q_head_bytes)?,
                    keys: match src {
                        Some((l, c)) => layout.layers[l].k_page(c, head, page)?,
                        None => pg.stage_k_page(head, page)?,
                    },
                    key_rows: PF_PAGE,
                    values_pair,
                    partial: pg.decode_part_unit(0, v.q_rows, page, head)?,
                    stats: pg.decode_stats_unit(0, v.q_rows, page, head)?,
                    mask: RowMask::Causal {
                        cursor,
                        block_t: v.t,
                        coff: 0,
                        pbase: page as u32 * PF_PAGE,
                    },
                    block: v.table,
                }, None, None)?;
            }
        }
    }
    pipe.finish(&mut nodes);
    for (v, layout) in &views.lanes {
        let pg = &layout.pages;
        nodes.push(Node {
            op: row_pipe::combine_vp_acc(
                b,
                rk,
                v.q_rows,
                N_KV_HEADS,
                pages as u32,
                first,
                pg.decode_part_view(0, v.q_rows, pages)?,
                pg.decode_stats_view(0, v.q_rows, pages)?,
                pg.decode_ao_acc_view(v.q_rows)?,
                pg.decode_stats_acc_view(v.q_rows)?,
            )?,
            after: vec![],
        });
    }
    Ok(nodes)
}

/// One decode chunk program of [`decode_chunk_nodes`].
pub(super) fn prepare_decode_chunk_dag(
    session: &mut DagSession,
    rk: &RowPageKernels<'_>,
    views: &StepViews<'_>,
    src: Option<(usize, usize)>,
    pages: usize,
    first: bool,
) -> Result<PreparedDag> {
    let (v, pg) = (&views.all.0, &views.all.1.pages);
    let reuse = vec![
        pg.decode_scores[0],
        pg.decode_scores[1],
        pg.decode_probs[0],
        pg.decode_probs[1],
    ];
    let what = match src {
        Some((l, c)) => format!("decode_chunk(t={},l={},c={},pages={},first={})", v.t, l, c, pages, first),
        None => format!("decode_staged(t={},pages={},first={})", v.t, pages, first),
    };
    Ok(session.prepare_tiled_windows_reusing(&reuse, |b| {
        let nodes = decode_chunk_nodes(b, rk, views, src, pages, first)?;
        Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &[], &what)?, direct_trace::skip()?))
    }).map_err(|e| preparation_context(e, |e| format!("{what} prep: {e}")))?)
}

/// What every operation of a window layer, of a full-attention layer with one page of keys, and of the readout takes by itself, in
/// a step of one row or of a block, for the timing run. `sram` is the whole pool.
#[allow(clippy::too_many_arguments)]
fn time_decode_ops(
    session: &mut DagSession,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    block: bool,
    sram: Span,
) -> Result<()> {
    let views = StepViews::one(block, slots, layout);
    let v = &views.all.0;
    let buffers = [g2cf_exec::arena::Arena::hbm(layout.base, layout.total_bytes)?.backing(), sram];
    for (what, layer) in [("window layer", Some(0)), ("full layer", Some(PF_SWA_FUSED)), ("readout", None)] {
        let mut seen = Vec::new();
        let dag = session.prepare_tiled_windows_reusing(&buffers, |b| {
            seen = match layer {
                Some(l) => {
                    let mut nodes = Vec::with_capacity(48);
                    append_decode_pre_nodes(&mut nodes, b, bound, &views, texts, l, false, None)?;
                    let window = (!is_full_layer(l)).then_some(0);
                    if window.is_some() {
                        append_decode_swa_nodes(&mut nodes, b, rk, &views, l, 0)?;
                    } else {
                        nodes.extend(decode_chunk_nodes(b, rk, &views, Some((l, 0)), 1, true)?);
                    }
                    append_decode_post_nodes(&mut nodes, b, bound, &views, texts, None, l, window, Some(l + 1), None)?;
                    nodes
                }
                None if block => build_block_readout_nodes(b, bound, slots, texts, layout, ROWS)?,
                None => build_readout_nodes(b, bound, slots, texts, layout)?,
            };
            Ok(seen[..1].to_vec())
        })?;
        session.release(dag)?;
        let what = format!("{what} t={}", v.t);
        direct_trace::solo(session, &what, &seen, &[], &buffers)?;
        direct_trace::group(session, &what, seen.clone(), &buffers)?;
        let Some(l) = layer else { continue };
        // The products that read one input, apart and as one product over the weights that lie one behind the other.
        let ls = &layout.layers[l];
        let end = seen.len();
        for (what, products, reader, input, weights, outs) in [
            ("q, kv, gate", 1..4, 4, f8_in(v.f8, |a| a.nrm_a, v.nrm_a), &[ls.q_proj, ls.kv_proj, ls.gate_proj][..], &[v.q_buf, v.kv_buf, v.gate_buf][..]),
            ("MLP gate, up", end - 5..end - 3, end - 3, f8_in(v.f8, |a| a.nrm_b, v.nrm_b), &[ls.mlp_gate, ls.mlp_up], &[v.mlp_gate, v.mlp_up]),
        ] {
            let what = format!("{what} t={}", v.t);
            let bare = |n: &Node| Node { op: n.op.clone(), after: vec![] };
            direct_trace::group(session, &format!("{what} apart"), products.chain([reader]).map(|i| bare(&seen[i])).collect(), &buffers)?;
            let [w, c] = [adjoined(buffers[0], weights)?, adjoined(buffers[0], outs)?];
            let columns = u32::try_from(c.bytes() / 2 / u64::from(v.t))?;
            let g = if v.f8.is_some() {
                crate::engine::direct_dense::fp8_nk(v.t, HIDDEN, columns, [input, w, c])
            } else {
                crate::engine::direct_dense::bf16_nk(v.t, HIDDEN, columns, [input, w, c])
            }
            .map_err(|e| format!("{what} as one product: {e:?}"))?;
            let one = Node { op: Operation::Gemm(g), after: vec![] };
            direct_trace::group(session, &format!("{what} as one"), vec![one, bare(&seen[reader])], &buffers)?;
        }
    }
    Ok(())
}

/// The one span that `parts` of `whole` make, each beginning where the one before ends.
fn adjoined(whole: Span, parts: &[Span]) -> Result<Span> {
    let first = parts.first().ok_or("no spans to join")?;
    let mut bytes = 0;
    for p in parts {
        if p.address() != first.address() + bytes {
            return Err("spans to join have a gap between them".into());
        }
        bytes += p.bytes();
    }
    Ok(whole.subspan(first.address() - whole.address(), bytes)?)
}

/// One direct in-place 4-chunk decode DAG for full layer `layer`, chunks `c0..c0 + DECODE_QUAD_CHUNKS`:
/// zero K/V staging, alternates two SRAM `(ao_part, stats)` chunk buffers so chunk `i`'s
/// `combine_vp_acc` runs completely in parallel with chunk `i + 1`'s `Q K^T`, `softmax`, and `P V`.
/// Each chunk folds identically via `combine_vp_acc(nch = 4, first = false)` for exact bit-identity
/// with 4 standalone chunk programs.
#[allow(clippy::too_many_arguments)]
fn prepare_decode_quad_dag(
    session: &mut DagSession,
    rk: &RowPageKernels<'_>,
    v: &DecodeView,
    layout: &ModelLayout,
    layer: usize,
    c0: usize,
) -> Result<PreparedDag> {
    let pg = &layout.pages;
    let ls = &layout.layers[layer];
    let ao_acc = pg.decode_ao_acc_view(v.q_rows)?;
    let st_acc = pg.decode_stats_acc_view(v.q_rows)?;
    let reuse = vec![
        pg.decode_scores[0],
        pg.decode_scores[1],
        pg.decode_probs[0],
        pg.decode_probs[1],
        ao_acc,
        st_acc,
    ];
    let q_head_bytes = v.q_grouped.bytes() / u64::from(N_KV_HEADS);
    let what = format!("decode_quad(t={},l={},c0={})", v.t, layer, c0);
    Ok(session.prepare_tiled_windows_reusing(&reuse, |b| {
        let mut pipe = RowPipeline::new(rk, v.q_rows, HEAD_DIM, pg.decode_scores, pg.decode_probs)?;
        let mut nodes = Vec::with_capacity(DECODE_QUAD_CHUNKS * (PF_PAGES * N_KV_HEADS as usize * 3 + 1));
        let mut prev_combine: Option<usize> = None;
        let emit_combine = |nodes: &mut Vec<Node>, prev: &mut Option<usize>, slot_i: usize| -> Result<()> {
            let comb_id = nodes.len();
            let first = c0 == 0 && slot_i == 0;
            nodes.push(Node {
                op: row_pipe::combine_vp_acc(
                    b,
                    rk,
                    v.q_rows,
                    N_KV_HEADS,
                    PF_PAGES as u32,
                    first,
                    pg.decode_part_view(slot_i, v.q_rows, PF_PAGES)?,
                    pg.decode_stats_view(slot_i, v.q_rows, PF_PAGES)?,
                    ao_acc,
                    st_acc,
                )?,
                after: (*prev).into_iter().collect(),
            });
            *prev = Some(comb_id);
            Ok(())
        };
        for i in 0..DECODE_QUAD_CHUNKS {
            let chunk = c0 + i;
            let cur_span = pg.group_cursor(chunk)?;
            for page in 0..PF_PAGES {
                let v_page = ls.v_page(chunk, page)?;
                for head in 0..N_KV_HEADS as usize {
                    pipe.unit(b, &mut nodes, &RowUnit {
                        queries: v.q_grouped.subspan(head as u64 * q_head_bytes, q_head_bytes)?,
                        keys: ls.k_page(chunk, head, page)?,
                        key_rows: PF_PAGE,
                        values_pair: v_page,
                        partial: pg.decode_part_unit(i, v.q_rows, page, head)?,
                        stats: pg.decode_stats_unit(i, v.q_rows, page, head)?,
                        mask: RowMask::Causal {
                            cursor: cur_span,
                            block_t: v.t,
                            coff: 0,
                            pbase: page as u32 * PF_PAGE,
                        },
                        block: v.table,
                    }, None, None)?;
                    // Chunk `i`'s first unit releases chunk `i - 1`'s final P V without an MME
                    // bubble; emit chunk `i - 1`'s combine immediately so it overlaps chunk `i`.
                    if i > 0 && page == 0 && head == 0 {
                        emit_combine(&mut nodes, &mut prev_combine, i - 1)?;
                    }
                }
            }
        }
        pipe.finish(&mut nodes);
        emit_combine(&mut nodes, &mut prev_combine, DECODE_QUAD_CHUNKS - 1)?;
        Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &[], &what)?, direct_trace::skip()?))
    }).map_err(|e| preparation_context(e, |e| format!("{what} prep: {e}")))?)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DecodePart {
    Group(usize),
    Post(usize),
    Pre(usize),
}

// TODO(rusty-bends-overhaul): a packed program ends before smaller tiles reuse a bank.
// The full layer's post follows its chunks in the next group or the final readout.
pub(super) fn decode_parts(g: usize, packed: bool) -> Vec<DecodePart> {
    use DecodePart::*;
    if !packed {
        return vec![Group(g)];
    }
    let full = 4 * g + PF_SWA_FUSED;
    let before = (g > 0).then(|| Post(4 * g - 1));
    before.into_iter().chain((4 * g..full).flat_map(|l| [Pre(l), Post(l)])).chain([Pre(full)]).collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_decode_part(
    session: &mut DagSession,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    views: &StepViews<'_>,
    texts: &Texts,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    reuse: &[Span],
    part: DecodePart,
    lbf16_arg: Option<PackedStep<'_>>,
) -> Result<PreparedDag> {
    let skip = direct_trace::skip()?;
    Ok(match part {
        DecodePart::Group(g) => {
            check_stop()?;
            prepare_decode_group(session, bound, rk, views, texts, steer, reuse, g)?
        }
        DecodePart::Post(l) => {
            check_stop()?;
            let is_full = is_full_layer(l);
            let what = format!("decode_lbf16_{}_post(t={},l={l})", if is_full { "full" } else { "swa" }, views.all.0.t);
            session.prepare_tiled_windows_reusing(reuse, |b| {
                let mut nodes = Vec::with_capacity(112);
                append_decode_post_nodes(&mut nodes, b, bound, views, texts, steer, l, (!is_full).then_some(0), Some(l + 1), lbf16_arg)?;
                Ok(direct_trace::thin(direct_trace::edges(b, nodes, reuse, &[], &what)?, skip))
            }).map_err(|e| preparation_context(e, |e| format!("{what} prep: {e}")))?
        }
        DecodePart::Pre(l) => {
            let is_full = is_full_layer(l);
            let what = format!("decode_lbf16_{}_pre(t={},l={l})", if is_full { "full" } else { "swa" }, views.all.0.t);
            session.prepare_tiled_windows_reusing(reuse, |b| {
                let mut nodes = Vec::with_capacity(48);
                append_decode_pre_nodes(&mut nodes, b, bound, views, texts, l, l > 0 && ends_with_next_norm(steer, l - 1), lbf16_arg)?;
                if !is_full {
                    append_decode_swa_nodes(&mut nodes, b, rk, views, l, 0)?;
                }
                Ok(direct_trace::thin(direct_trace::edges(b, nodes, reuse, &[], &what)?, skip))
            }).map_err(|e| preparation_context(e, |e| format!("{what} prep: {e}")))?
        }
    })
}

/// Group `g` of four layers: the end of the full-attention layer below it, its window layers, and its full-attention layer up to the
/// queries.
#[allow(clippy::too_many_arguments)]
fn prepare_decode_group(
    session: &mut DagSession,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    views: &StepViews<'_>,
    texts: &Texts,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    reuse: &[Span],
    g: usize,
) -> Result<PreparedDag> {
    let base_l = 4 * g;
    let full_l = base_l + PF_SWA_FUSED;
    let skip = direct_trace::skip()?;
    let what = format!("decode_group(t={},g={})", views.all.0.t, g);
    Ok(session.prepare_tiled_windows_reusing(reuse, |b| {
        let mut nodes = Vec::with_capacity(192);
        let mut marks = Vec::new();
        let mut prev_tail: Option<usize> = None;
        if g > 0 {
            let prev_full = base_l - 1;
            marks.push((0, format!("layer {prev_full} full post")));
            append_decode_post_nodes(&mut nodes, b, bound, views, texts, steer, prev_full, None, Some(base_l), None)?;
            prev_tail = Some(nodes.len() - 1);
        }
        for (idx, l) in (base_l..full_l).enumerate() {
            let start = nodes.len();
            marks.push((start, format!("layer {l} swa pre")));
            append_decode_pre_nodes(&mut nodes, b, bound, views, texts, l, l > 0 && ends_with_next_norm(steer, l - 1), None)?;
            if let Some(t) = prev_tail {
                nodes[start].after.push(t);
            }
            marks.push((nodes.len(), format!("layer {l} swa attn")));
            append_decode_swa_nodes(&mut nodes, b, rk, views, l, idx)?;
            marks.push((nodes.len(), format!("layer {l} swa post")));
            append_decode_post_nodes(&mut nodes, b, bound, views, texts, steer, l, Some(idx), Some(l + 1), None)?;
            prev_tail = Some(nodes.len() - 1);
        }
        let start = nodes.len();
        marks.push((start, format!("layer {full_l} full pre")));
        append_decode_pre_nodes(&mut nodes, b, bound, views, texts, full_l, ends_with_next_norm(steer, full_l - 1), None)?;
        if let Some(t) = prev_tail {
            nodes[start].after.push(t);
        }
        Ok(direct_trace::thin(direct_trace::edges(b, nodes, reuse, &marks, &what)?, skip))
    }).map_err(|e| preparation_context(e, |e| format!("{what} prep: {e}")))?)
}

/// The end of the last layer of a drafted step, and the readout of its rows with the kernels `wide`.
pub(super) fn prepare_decode_end(
    session: &mut DagSession,
    bound: &Bound<'_>,
    wide: Slots,
    views: &StepViews<'_>,
    texts: &Texts,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    reuse: &[Span],
    packed: Option<PackedStep<'_>>,
) -> Result<PreparedDag> {
    let (v, layout) = (&views.all.0, views.all.1);
    let what = format!("decode_tail_readout(t={})", v.t);
    Ok(session.prepare_tiled_windows_reusing(reuse, |b| {
        let mut nodes = Vec::with_capacity(32);
        append_decode_post_nodes(&mut nodes, b, bound, views, texts, steer, N_LAYERS - 1, None, None, packed)?;
        let first = nodes.len();
        append_part(&mut nodes, build_block_readout_nodes(b, bound, wide, texts, layout, v.t)?);
        nodes[first].after.push(first - 1);
        Ok(direct_trace::thin(direct_trace::edges(b, nodes, reuse, &[], &what)?, direct_trace::skip()?))
    }).map_err(|e| preparation_context(e, |e| format!("{what} prep: {e}")))?)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_decode_plan(
    session: &mut DagSession,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    block: bool,
) -> Result<DecodePlan> {
    prepare_decode_plan_with(session, bound, rk, slots, texts, layout, steer, block, None)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_decode_plan_with(
    session: &mut DagSession,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    block: bool,
    lbf16: Option<&Lbf16Ctx<'_>>,
) -> Result<DecodePlan> {
    let views = StepViews::one(block, slots, layout);
    let v = &views.all.0;
    let skip = direct_trace::skip()?;
    let reuse = views.reuse();
    let n_groups = N_LAYERS / 4;
    let inplace = (layout.kv_chunks as usize).min(INPLACE_CHUNKS);
    let lbf16_plan = match (lbf16, layout.lbf16) {
        (Some(ctx), Some(lb)) => Some((ctx, Lbf16SramPlan::from_banks(lb.sram_banks)?, lb.block_tile_out)),
        (None, None) => None,
        _ => return Err("LBF16 decode plan requires matching LBF16 layout and weights".into()),
    };
    let lbf16_arg = lbf16_plan.as_ref().map(|(ctx, banks, outs)| PackedStep::new(ctx, banks, *outs));

    // (one list, in the order they are prepared, so that a program that fails gives back all before it)
    #[derive(Clone, Copy)]
    enum Part {
        Embed,
        Layer(DecodePart),
        Tail,
        Readout,
        First(usize, usize),
        Quad(usize, usize),
        Single(usize, usize),
        Staged(usize),
    }
    let full = |g: usize| 4 * g + PF_SWA_FUSED;
    let group = |g| decode_parts(g, lbf16_arg.is_some()).into_iter().map(Part::Layer);
    let n_quads = inplace / DECODE_QUAD_CHUNKS;
    let singles: Vec<usize> = (1..inplace).filter(|&c| alone(c, n_quads)).collect();
    let staged = layout.kv_chunks as usize > INPLACE_CHUNKS;
    let mut parts = vec![Part::Embed];
    parts.extend((0..n_groups).flat_map(group));
    parts.extend([Part::Tail, Part::Readout]);
    for g in 0..n_groups {
        parts.extend((1..=PF_PAGES).map(|pages| Part::First(g, pages)));
        parts.extend((0..n_quads).map(|q| Part::Quad(g, q)));
        parts.extend(singles.iter().map(|&c| Part::Single(g, c)));
    }
    if staged {
        parts.extend((1..=PF_PAGES).map(Part::Staged));
    }

    let last_l = N_LAYERS - 1;
    let made = each(session, parts, |session, part| Ok(match part {
        Part::Embed => session.prepare(|b| {
            if block {
                build_block_embed_nodes(b, bound, rk, slots, texts, layout, std::slice::from_ref(layout))
            } else {
                build_embed_nodes(b, bound, rk, slots, texts, layout)
            }
        })?,
        Part::Layer(part) => prepare_decode_part(session, bound, rk, &views, texts, steer, &reuse, part, lbf16_arg)?,
        Part::Tail => session.prepare_tiled_windows_reusing(&reuse, |b| {
            let mut nodes = Vec::with_capacity(if lbf16_arg.is_some() { 112 } else { 24 });
            append_decode_post_nodes(&mut nodes, b, bound, &views, texts, steer, last_l, None, None, lbf16_arg)?;
            let what = format!("decode_tail(t={})", v.t);
            Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &[], &what)?, skip))
        })?,
        Part::Readout if block && lbf16_arg.is_none() => prepare_decode_end(session, bound, slots, &views, texts, steer, &reuse, None)?,
        Part::Readout => session.prepare_tiled_windows_reusing(&reuse, |b| {
            let mut nodes = Vec::with_capacity(if lbf16_arg.is_some() { 120 } else { 32 });
            append_decode_post_nodes(&mut nodes, b, bound, &views, texts, steer, last_l, None, None, lbf16_arg)?;
            let r_start = nodes.len();
            append_part(&mut nodes, if block {
                build_block_readout_nodes(b, bound, slots, texts, layout, v.t)?
            } else {
                build_readout_nodes(b, bound, slots, texts, layout)?
            });
            nodes[r_start].after.push(r_start - 1);
            let what = format!("decode_tail_readout(t={})", v.t);
            Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &[], &what)?, skip))
        })?,
        Part::First(g, pages) => {
            check_stop()?;
            prepare_decode_chunk_dag(session, rk, &views, Some((full(g), 0)), pages, true)?
        }
        Part::Quad(g, q) => prepare_decode_quad_dag(session, rk, v, layout, full(g), q * DECODE_QUAD_CHUNKS)?,
        Part::Single(g, c) => prepare_decode_chunk_dag(session, rk, &views, Some((full(g), c)), PF_PAGES, false)?,
        Part::Staged(pages) => prepare_decode_chunk_dag(session, rk, &views, None, pages, false)?,
    }), |session, dag| Ok(session.release(dag)?))?;

    let mut made = made.into_iter();
    fn pages_of(made: &mut impl Iterator<Item = PreparedDag>) -> Result<[PreparedDag; PF_PAGES]> {
        made.take(PF_PAGES).collect::<Vec<_>>().try_into().map_err(|_| "a chunk of other pages".into())
    }
    const LACKS: &str = "a decode plan without a program";
    let embed = made.next().ok_or(LACKS)?;
    let groups: Vec<Vec<_>> = (0..n_groups).map(|g| made.by_ref().take(group(g).len()).collect()).collect();
    let (tail_no_readout, tail_readout) = (made.next().ok_or(LACKS)?, made.next().ok_or(LACKS)?);
    let (mut chunk0, mut quad_chunks, mut single_chunks) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n_groups {
        chunk0.push(pages_of(&mut made)?);
        quad_chunks.push(made.by_ref().take(n_quads).collect());
        single_chunks.push(singles.iter().copied().zip(made.by_ref()).collect());
    }
    let staged_pages = if staged { Some(pages_of(&mut made)?) } else { None };

    Ok(DecodePlan {
        embed,
        groups,
        tail_no_readout,
        tail_readout,
        chunk0,
        quad_chunks,
        single_chunks,
        staged_pages,
    })
}

fn prepare_calib_dags(
    session: &mut DagSession,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<CalibDags> {
    let views = StepViews::one(true, slots, layout);
    let reuse = views.reuse();
    let mut layers = Vec::with_capacity(N_LAYERS);
    for l in 0..N_LAYERS {
        check_stop()?;
        if is_full_layer(l) {
            let pre = session.prepare_tiled_windows_reusing(&reuse, |b| {
                let mut nodes = Vec::with_capacity(24);
                append_decode_pre_nodes(&mut nodes, b, bound, &views, texts, l, false, None)?;
                Ok(direct_trace::edges(b, nodes, &reuse, &[], &format!("calib_pre[{l}]"))?)
            })?;
            let post = session.prepare_tiled_windows_reusing(&reuse, |b| {
                let mut nodes = Vec::with_capacity(24);
                append_decode_post_nodes(&mut nodes, b, bound, &views, texts, None, l, None, None, None)?;
                Ok(direct_trace::edges(b, nodes, &reuse, &[], &format!("calib_post[{l}]"))?)
            })?;
            layers.push(CalibLayer::Full { group: l / 4, pre, post });
        } else {
            let dag = session.prepare_tiled_windows_reusing(&reuse, |b| {
                let mut nodes = Vec::with_capacity(48);
                append_decode_pre_nodes(&mut nodes, b, bound, &views, texts, l, false, None)?;
                append_decode_swa_nodes(&mut nodes, b, rk, &views, l, 0)?;
                append_decode_post_nodes(&mut nodes, b, bound, &views, texts, None, l, Some(0), None, None)?;
                Ok(direct_trace::edges(b, nodes, &reuse, &[], &format!("calib_swa[{l}]"))?)
            })?;
            layers.push(CalibLayer::Swa(dag));
        }
    }
    Ok(CalibDags { layers })
}


/// Two-tile staggered half-layer 512-row prefill DAGs (`Tile A` at `base`, `Tile B` at `base + 512`),
/// reusing `PrefillDags`'s full-attention page programs while pairing one tile's MME-heavy dense
/// post+pre (`SRAM [0..16.25 MiB)`) with the other tile's TPC-heavy SWA attention (`SRAM [16.25..36.25 MiB)`)
/// via shared `engine::direct_list::merge_pair`.
/// What one tile does in a program of a pair of prompt tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stream {
    /// A window layer: its rows go into the ring, its attention reads the ring.
    Window(usize),
    /// All between the attention of a layer (`None`: the embedding) and that of the next one, whose rows it
    /// puts into the caches if that one sees the whole prompt.
    Between(Option<usize>, Option<usize>),
}

impl Stream {
    /// The layers whose K/V rows it reads, and those whose it writes.
    // TODO(rusty-bends-overhaul): no program of a prompt pair but the pages of a full-attention layer
    // touches any other layer's rows.
    pub(super) fn rows(self) -> [Option<usize>; 2] {
        match self {
            Self::Window(l) => [Some(l); 2],
            Self::Between(_, next) => [None, next.filter(|&l| is_full_layer(l))],
        }
    }
}

/// The programs of group `g` of a prompt pair: what tile A does in each, and tile B, which runs half a layer
/// behind it.
pub(super) fn pair_group(g: usize) -> [[Stream; 2]; 7] {
    use Stream::{Between, Window};
    let [l0, l1, l2, l3] = [0, 1, 2, 3].map(|i| 4 * g + i);
    let first = Between(l0.checked_sub(1), Some(l0));
    let next = Some(l3 + 1).filter(|&l| l < N_LAYERS);
    let [b01, b12, b23] = [(l0, l1), (l1, l2), (l2, l3)].map(|(a, b)| Between(Some(a), Some(b)));
    [[Window(l0), first], [b01, Window(l0)], [Window(l1), b01], [b12, Window(l1)], [Window(l2), b12], [b23, Window(l2)], [Between(Some(l3), next), b23]]
}

pub(super) struct PrefillPairDags {
    pub(super) embed_pair: PreparedDag,
    /// Leading solo `PRE(0)` of Tile A.
    pub(super) lead_a: PreparedDag,
    /// The seven programs of each group ([`pair_group`]). The pages of its full-attention layer follow the
    /// sixth one for tile A and the last one for tile B.
    pub(super) groups: Vec<[PreparedDag; 7]>,
    /// Trailing solo `FULL_POST(51)` of Tile B.
    pub(super) tail_b: PreparedDag,
}

impl PrefillPairDags {
    /// Every program, to be released.
    fn all(self) -> impl Iterator<Item = PreparedDag> {
        let Self { embed_pair, lead_a, tail_b, groups } = self;
        [embed_pair, lead_a, tail_b].into_iter().chain(groups.into_iter().flatten())
    }
}

pub(super) fn pf_pair_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GAUDIUM_MG_PF_PAIR").map_or(true, |v| v.trim() != "0"))
}

/// Scratch view of one 512-row prefill tile (used by both single-tile and two-tile paired prefill).
#[derive(Clone, Copy)]
struct PfTileView {
    pf: PrefillScratch,
    f8: F8,
    swa_slots: PfSlots,
    swa_part: Span,
    swa_stats: Span,
    full_q_grouped: Span,
}

impl PfTileView {
    /// The tile of the programs that take one alone. `slot`: the window layer's place in its group, which has partial
    /// outputs, statistics and a gated output of its own.
    fn single(slots: Slots, layout: &ModelLayout, slot: usize) -> Self {
        let pg = &layout.pages;
        let mut pf = layout.prefill;
        pf.ao_flat = pf.ao_flat_swa[slot];
        let f8 = fp8_ctx(slots, layout, |l| Fp8Acts { ao: l.pf_ao_swa[slot], ..l.prefill });
        PfTileView {
            pf,
            f8,
            swa_slots: pg.pf_swa_slots,
            swa_part: pg.pf_swa_part[slot],
            swa_stats: pg.pf_swa_stats[slot],
            full_q_grouped: pf.q_grouped,
        }
    }

    fn dense_reuse(&self) -> Vec<Span> {
        let pf = &self.pf;
        let mut r = vec![
            pf.res_a, pf.res_b, pf.res_c, pf.nrm_a, pf.nrm_b,
            pf.q_buf, pf.kv_buf, pf.gate_buf, pf.ao_flat, pf.o_buf,
            pf.mlp_gate, pf.mlp_up, pf.mlp_act, pf.mlp_down,
        ];
        if let Some((_, a)) = self.f8 {
            r.extend([a.nrm_a, a.nrm_b, a.ao, a.act]);
        }
        r
    }

    fn swa_reuse(&self) -> Vec<Span> {
        let mut r = vec![self.pf.q_grouped];
        r.extend(self.swa_slots.all());
        r
    }

    fn ao_in(&self) -> Span {
        self.f8.map_or(self.pf.ao_flat, |(_, a)| a.ao)
    }
}

/// Push a node and its estimated duration (tenths of a microsecond) for `direct_list` merging.
fn push_est(nodes: &mut Vec<Node>, est: &mut Vec<u32>, op: Operation, tenths_us: u32) {
    nodes.push(Node { op, after: vec![] });
    est.push(tenths_us.max(1));
}

fn push_prods_est(
    nodes: &mut Vec<Node>,
    est: &mut Vec<u32>,
    ops: Vec<Operation>,
    total_tenths_us: u32,
) {
    let each = (total_tenths_us / (ops.len().max(1) as u32)).max(1);
    for op in ops {
        push_est(nodes, est, op, each);
    }
}

/// Fused windowed-streaming DAGs for 512-row prefill on `direct_pages::row_pipe`.
pub(super) struct PrefillDags {
    pub(super) embed_dag: PreparedDag,
    /// 13 groups (1 fused DAG per group for BF16/FP8, or per-half monotonic DAGs for LBF16).
    pub(super) pf_group_pre: Vec<Vec<PreparedDag>>,
    /// Direct in-place chunk-0 page DAGs per full layer (`pf_chunk0[g][pages - 1]`, `first = true`).
    pub(super) pf_chunk0: Vec<[PreparedDag; PF_PAGES]>,
    /// Direct in-place full-chunk (4-page) DAGs per full layer (`pf_full_chunk[g][c - 1]`, `c in 1..inplace`).
    pub(super) pf_full_chunk: Vec<Vec<PreparedDag>>,
    /// 3-node eDMA stage DAGs (`pf_edma_stage[g][c - 1]`, `c in 1..kv_chunks`), used only for
    /// partial tail chunks (`pages in 1..=3`) in prefill and `c >= INPLACE_CHUNKS` (>327K).
    pub(super) pf_edma_stage: Vec<Vec<PreparedDag>>,
    /// Shared eDMA-staged page DAGs (`pages = 1..=4`, `first = false`).
    pub(super) pf_pages_staged: [PreparedDag; PF_PAGES],
    /// 13 programs: the end of the attention and the post half of each full layer.
    pub(super) pf_post: Vec<PreparedDag>,
}

impl PrefillDags {
    /// Every program, to be released.
    pub(super) fn all(self) -> impl Iterator<Item = PreparedDag> {
        let Self { embed_dag, pf_group_pre, pf_post, pf_chunk0, pf_full_chunk, pf_edma_stage, pf_pages_staged } = self;
        std::iter::once(embed_dag)
            .chain(pf_group_pre.into_iter().flatten())
            .chain(pf_post)
            .chain(pf_chunk0.into_iter().flatten())
            .chain(pf_full_chunk.into_iter().chain(pf_edma_stage).flatten())
            .chain(pf_pages_staged)
    }
}

fn pf_scratch_reuse(layout: &ModelLayout) -> Vec<Span> {
    let pf = &layout.prefill;
    let pg = &layout.pages;
    let mut reuse = vec![
        pf.res_a, pf.res_b, pf.res_c, pf.nrm_a, pf.nrm_b,
        pf.q_buf, pf.kv_buf, pf.gate_buf, pf.q_grouped,
        pf.o_buf, pf.mlp_gate, pf.mlp_up, pf.mlp_act, pf.mlp_down,
    ];
    if let Some(f) = &layout.fp8 {
        reuse.extend([f.prefill.nrm_a, f.prefill.nrm_b, f.prefill.act]);
    }
    if let Some(lb) = &layout.lbf16 {
        reuse.extend(lb.pf_hbm_banks);
    }
    reuse.extend(pg.pf_swa_slots.all());
    reuse
}

/// FP8 producer programs and A-operand buffers of one tile height, `Some` exactly with FP8 weights.
type F8 = Option<(Fp8Slots, Fp8Acts)>;

fn fp8_ctx(slots: Slots, layout: &ModelLayout, pick: impl Fn(&Fp8Layout) -> Fp8Acts) -> F8 {
    Some((slots.fp8?, pick(layout.fp8.as_ref()?)))
}

/// The FP8 twin of a BF16 MME A-operand buffer when the weights are FP8.
fn f8_in(f8: F8, pick: impl Fn(&Fp8Acts) -> Span, bf16: Span) -> Span {
    f8.map_or(bf16, |(_, a)| pick(&a))
}

/// Insert the scale table when the selected projection or attention output program takes one.
// TODO(rusty-bends-overhaul): the scale input precedes the outputs, including for BF16 gates over FP8 values.
#[allow(clippy::too_many_arguments)]
fn scaled_op(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    texts: &Texts,
    bf16: Slot,
    fp8: Option<Slot>,
    ins: &[Span],
    scale: Span,
    outs: &[Span],
) -> Result<Operation> {
    let slot = fp8.unwrap_or(bf16);
    let scale = [scale];
    let scaled = texts.programs[slot].sig.ops.len() == ins.len() + outs.len() + 1;
    let spans = [ins, if scaled { &scale } else { &[] }, outs].concat();
    let args = texts.programs[slot].args(&spans)?;
    Ok(Operation::Tpc(bound.launch(b, slot, &args)?))
}

fn build_pf_embed_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<Vec<Node>> {
    let pf = &layout.prefill;
    let args = texts.programs[slots.pf_embed].args(&[layout.embed_tokens, pf.tok_ids, pf.res_a])?;
    let cur_lines = layout.pages.group_cursors_view(layout.kv_chunks)?;
    Ok(vec![
        Node {
            op: Operation::Tpc(bound.launch(b, slots.pf_embed, &args)?),
            after: vec![],
        },
        Node {
            op: row_pipe::cursors(b, rk, pf.cursors[0], cur_lines, layout.kv_chunks, KV_CHUNK)?,
            after: vec![],
        },
    ])
}

/// The projections into a layer's attention. `normed`: the end of the layer below, in the same program, has left this
/// layer's normed input (`append_pf_post_nodes_tv` with `next`).
#[allow(clippy::too_many_arguments)]
fn append_pf_pre_gemms_tv(
    nodes: &mut Vec<Node>,
    est: &mut Vec<u32>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    tv: &PfTileView,
    layer: usize,
    normed: bool,
) -> Result<()> {
    let ls = &layout.layers[layer];
    let f8 = tv.f8;
    let fp8 = f8.is_some();
    let pf = &tv.pf;
    let unit = if fp8 { 1 } else { 2 };
    let input = f8_in(f8, |a| a.nrm_a, pf.nrm_a);
    if !normed {
        let norm = f8.map(|f| f.0.pf_norm_in);
        let ins = [pf.layer_io(layer).0, ls.in_norm];
        push_est(nodes, est, scaled_op(b, bound, texts, slots.pf_rmsnorm, norm, &ins, ls.scale, &[input])?, 205);
    }
    for (width, weights, out, time) in [
        (Q_DIM, ls.q_proj, pf.q_buf, 355),
        (512, ls.kv_proj, pf.kv_buf, 63),
        (Q_DIM, ls.gate_proj, pf.gate_buf, 355),
    ] {
        let products = Dense::proj(fp8, PREFILL_ROWS, HIDDEN, width).products([input, weights, out])?;
        push_prods_est(nodes, est, products, time * unit);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn append_pf_attn_prep_tv(
    nodes: &mut Vec<Node>,
    est: &mut Vec<u32>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    tv: &PfTileView,
    layer: usize,
) -> Result<()> {
    let ls = &layout.layers[layer];
    let pf = &tv.pf;
    let full = is_full_layer(layer);
    let prep_slot = if full {
        slots.pf_attn_prep_vp_nope
    } else {
        slots.pf_attn_prep_vp_rope
    };
    let args = if full {
        attn_prep_vp_nope_args(
            texts.programs[prep_slot],
            PREFILL_ROWS,
            &[HEAD_DIM, PF_M_ATTN, N_KV_HEADS, PF_SUBS as u32],
            layout,
            pf.q_buf,
            pf.kv_buf,
            pf.cursors[0],
            ls.scale,
            tv.full_q_grouped,
            ls.k_cache,
            ls.v_cache,
        )?
    } else {
        texts.programs[prep_slot].args(&attn_prep_vp_rope_views(
            layout.cache.values8(),
            [pf.q_buf, pf.kv_buf, pf.cursors[0], layout.rope_cos, layout.rope_sin],
            ls.scale,
            None,
            [pf.q_grouped, ls.k_cache, ls.v_cache],
        ))?
    };
    push_est(nodes, est, Operation::Tpc(bound.launch(b, prep_slot, &args)?), 164);
    Ok(())
}

/// Query rows of sub-block `s` for KV head `head` in the key format.
// TODO(rusty-bends-overhaul): one sub-block splits evenly into disjoint query planes by KV head.
fn pf_unit_queries(pf: &PrefillScratch, s: usize, head: usize) -> Result<Span> {
    let block = pf.q_sub(s)?;
    let bytes = block.bytes() / u64::from(N_KV_HEADS);
    Ok(block.subspan(head as u64 * bytes, bytes)?)
}

/// The kernels that end the halves of a layer, at the rows of one kind of program.
struct EndKernels<'a, 'b, 'k> {
    b: &'a DagBinder<'b>,
    bound: &'a Bound<'k>,
    texts: &'a Texts,
    bf16: Ends,
    fp8: Option<Ends>,
    rows: Rows,
}

impl EndKernels<'_, '_, '_> {
    /// The sums of values and of weights of `layer`'s attention, gated, as the input `out` of the output projection.
    fn attn_out(&self, layer: usize, [part, stats]: [Span; 2], gate: Span, scale: Span, out: Span) -> Result<Operation> {
        let slot = |e: Ends| e.attn_out(self.rows, !is_full_layer(layer));
        scaled_op(self.b, self.bound, self.texts, slot(self.bf16), self.fp8.map(slot), &[part, stats, gate], scale, &[out])
    }

    /// The rows after a half layer and the input of the half behind it: the layer above's attention (`above`) or this one's MLP.
    fn resnorm(&self, above: bool, ins: [Span; 4], scale: Span, outs: [Span; 2]) -> Result<Operation> {
        let slot = |e: Ends| e.resnorm(self.rows, above);
        scaled_op(self.b, self.bound, self.texts, slot(self.bf16), self.fp8.map(slot), &ins, scale, &outs)
    }
}

/// The end of a layer's attention: the sums over its pages, gated, as the input of the output projection.
#[allow(clippy::too_many_arguments)]
fn append_pf_attn_out_tv(
    nodes: &mut Vec<Node>,
    est: &mut Vec<u32>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    tv: &PfTileView,
    layer: usize,
) -> Result<()> {
    let sums = if is_full_layer(layer) { [layout.pages.pf_ao_acc, layout.pages.pf_stats_acc] } else { [tv.swa_part, tv.swa_stats] };
    let ends = EndKernels { b, bound, texts, bf16: slots.ends, fp8: tv.f8.map(|f| f.0.ends), rows: Rows::Tile };
    let op = ends.attn_out(layer, sums, tv.pf.gate_buf, layout.layers[layer].scale, tv.ao_in())?;
    push_est(nodes, est, op, 162);
    Ok(())
}

/// Sliding-window attention of one prefill SWA layer over its ring using `direct_pages::row_pipe`:
/// reads natural `k_cache` and paired `v_cache` directly in place (zero staging/transpose).
#[allow(clippy::too_many_arguments)]
fn append_pf_swa_nodes_tv(
    nodes: &mut Vec<Node>,
    est: &mut Vec<u32>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    tv: &PfTileView,
    layer: usize,
) -> Result<()> {
    if layout.cache.values8() {
        append_pf_swa_units::<PF_SLOTS8>(nodes, est, b, rk, layout, tv, layer)?;
    } else {
        append_pf_swa_units::<PF_SLOTS>(nodes, est, b, rk, layout, tv, layer)?;
    }
    append_pf_attn_out_tv(nodes, est, b, bound, slots, texts, layout, tv, layer)
}

/// The attention units of [`append_pf_swa_nodes_tv`] on the first `SLOTS` score and weight slots.
fn append_pf_swa_units<const SLOTS: usize>(
    nodes: &mut Vec<Node>,
    est: &mut Vec<u32>,
    b: &DagBinder<'_>,
    rk: &RowPageKernels<'_>,
    layout: &ModelLayout,
    tv: &PfTileView,
    layer: usize,
) -> Result<()> {
    let ls = &layout.layers[layer];
    let pf = &tv.pf;
    let [scores, weights] = tv.swa_slots.first::<SLOTS>();
    let mut pipe = RowPipeline::new(rk, PF_M_ATTN, HEAD_DIM, scores, weights)?;
    let part_unit = |unit: u32| -> Result<Span> {
        let bytes = u64::from(PF_M_ATTN) * 256 * 4;
        Ok(tv.swa_part.subspan(u64::from(unit) * bytes, bytes)?)
    };
    let stats_unit = |unit: u32| -> Result<Span> {
        let bytes = u64::from(PF_M_ATTN) * 128 * 4;
        Ok(tv.swa_stats.subspan(u64::from(unit) * bytes, bytes)?)
    };
    for s in 0..PF_SUBS {
        for head in 0..N_KV_HEADS as usize {
            let unit = s as u32 * N_KV_HEADS + head as u32;
            let before = nodes.len();
            pipe.unit(
                b,
                nodes,
                &RowUnit {
                    queries: pf_unit_queries(pf, s, head)?,
                    keys: ls.k_swa_head(head)?,
                    key_rows: SWA_RING,
                    values_pair: ls.v_cache,
                    partial: part_unit(unit)?,
                    stats: stats_unit(unit)?,
                    mask: RowMask::Ring {
                        cursor: pf.cursors[0],
                        block_t: PF_SUB,
                        t0: s as u32 * PF_SUB,
                        window: SLIDING_WINDOW,
                        ring: SWA_RING,
                    },
                    block: None,
                },
                None,
                None,
            )?;
            for n in &nodes[before..] {
                est.push(match n.op {
                    Operation::Tpc(_) => 85,
                    Operation::Fp32(_) => 39,
                    _ => 50,
                });
            }
        }
    }
    let before = nodes.len();
    pipe.finish(nodes);
    for _ in before..nodes.len() {
        est.push(39);
    }
    Ok(())
}

/// Block `j` of the MLP's columns, of a weight in `[N, K]` order or of the buffer its products fill one after another.
fn mlp_block(all: Span, j: usize) -> Result<Span> {
    let bytes = all.bytes() / PF_MLP_BLOCKS as u64;
    Ok(all.subspan(j as u64 * bytes, bytes)?)
}

/// Whether the last kernel of `layer` may also make the input norm of the layer above. Not where steering follows the layer: the
/// one above reads the steered rows.
fn ends_with_next_norm(steer: Option<(&SteerKernel, usize, &SteerSpans)>, layer: usize) -> bool {
    steer.is_none_or(|(_, steered, _)| steered != layer)
}

/// The output projection and the MLP of a layer. `next`: the layer whose projections follow in the same program; the last norm
/// here is then its input norm (`append_pf_pre_gemms_tv` with `normed`). Returns the copy for the drafter, if the layer is one
/// it reads: nothing in the program waits for it, so an edge to it is needed before a write to the layer's output.
#[allow(clippy::too_many_arguments)]
fn append_pf_post_nodes_tv(
    nodes: &mut Vec<Node>,
    est: &mut Vec<u32>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    tv: &PfTileView,
    layer: usize,
    next: Option<usize>,
) -> Result<Option<usize>> {
    let ls = &layout.layers[layer];
    let f8 = tv.f8;
    let fp8 = f8.is_some();
    let unit = if fp8 { 1 } else { 2 };
    let pf = &tv.pf;
    let (inp, mid, out) = pf.layer_io(layer);
    let mlp_in = f8_in(f8, |a| a.nrm_b, pf.nrm_b);
    let act = f8_in(f8, |a| a.act, pf.mlp_act);
    let dense = |nodes: &mut Vec<Node>, est: &mut Vec<u32>, k, n, spans, time: u32| -> Result<()> {
        push_prods_est(nodes, est, Dense::proj(fp8, PREFILL_ROWS, k, n).products(spans)?, time * unit);
        Ok(())
    };
    dense(nodes, est, Q_DIM, HIDDEN, [tv.ao_in(), ls.o_proj, pf.o_buf], 353)?;
    let ends = EndKernels { b, bound, texts, bf16: slots.ends, fp8: f8.map(|f| f.0.ends), rows: Rows::Tile };
    push_est(nodes, est, ends.resnorm(false, [pf.o_buf, ls.post_attn_norm, inp, ls.pre_ff_norm], ls.scale, [mid, mlp_in])?, 156);
    let mut before = None;
    for j in 0..PF_MLP_BLOCKS {
        let ins = [mlp_block(pf.mlp_gate, j)?, mlp_block(pf.mlp_up, j)?];
        for (weights, out) in [ls.mlp_gate, ls.mlp_up].into_iter().zip(ins) {
            dense(nodes, est, HIDDEN, PF_MLP_BLOCK, [mlp_in, mlp_block(weights, j)?, out], 563)?;
        }
        let swiglu = f8.map(|f| f.0.pf_swiglu[j]);
        push_est(nodes, est, scaled_op(b, bound, texts, slots.pf_swiglu[j], swiglu, &ins, ls.scale, &[act])?, 168);
        let id = nodes.len() - 1;
        nodes[id].after.extend(before.replace(id));
    }
    dense(nodes, est, INTER, HIDDEN, [act, ls.mlp_down, pf.mlp_down], 1654)?;
    if let Some(n) = next.filter(|_| ends_with_next_norm(steer, layer)) {
        let above = &layout.layers[n];
        let input = f8_in(f8, |a| a.nrm_a, pf.nrm_a);
        push_est(nodes, est, ends.resnorm(true, [pf.mlp_down, ls.post_ff_norm, mid, above.in_norm], above.scale, [out, input])?, 156);
    } else {
        let args = texts.programs[slots.pf_post_norm_add].args(&[pf.mlp_down, ls.post_ff_norm, mid, out])?;
        push_est(nodes, est, Operation::Tpc(bound.launch(b, slots.pf_post_norm_add, &args)?), 266);
    }
    let out = match steer {
        Some((kernel, steered, at)) if steered == layer => {
            let (_, steer_out) = pf.steer.ok_or("missing prefill steer span")?;
            push_est(nodes, est, kernel.launch(b, [out, at.r, at.doses, steer_out], HIDDEN, PREFILL_ROWS, 1)?, 150);
            steer_out
        }
        _ => out,
    };
    let Some(tap_idx) = TAP_LAYERS.iter().position(|&l| l == layer) else {
        return Ok(None);
    };
    let slice_bytes = u64::from(HIDDEN) * u64::from(PREFILL_ROWS) * 2;
    let dst = pf.taps_cat.subspan(tap_idx as u64 * slice_bytes, slice_bytes)?;
    let args = texts.programs[slots.pf_copy].args(&[out, dst])?;
    push_est(nodes, est, Operation::Tpc(bound.launch(b, slots.pf_copy, &args)?), 100);
    Ok(Some(nodes.len() - 1))
}

/// One 512-row prefill page program (`pages` pages, `1..=4`, of 16 units each) on the SRAM score and
/// weight slots, reading directly in place (`src = Some((layer, chunk))`) or from eDMA staging
/// (`src = None`), and folding online into `(pf_ao_acc, pf_stats_acc)`.
fn prepare_pf_pages_dag(
    session: &mut DagSession,
    rk: &RowPageKernels<'_>,
    layout: &ModelLayout,
    src: Option<(usize, usize)>,
    pages: usize,
    first: bool,
) -> Result<PreparedDag> {
    let reuse: Vec<Span> = layout.pages.pf_slots.all().collect();
    let what = match src {
        Some((l, c)) => format!("pf_pages(l={l},c={c},p={pages},first={first})"),
        None => format!("pf_pages_staged(p={pages},first={first})"),
    };
    Ok(session.prepare_tiled_windows_reusing(&reuse, |b| {
        let nodes = pf_page_nodes(b, rk, layout, src, pages, first)?;
        Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &[], &what)?, direct_trace::skip()?))
    }).map_err(|e| preparation_context(e, |e| format!("{what} prep: {e}")))?)
}

/// The operations of [`prepare_pf_pages_dag`].
fn pf_page_nodes(
    b: &DagBinder<'_>,
    rk: &RowPageKernels<'_>,
    layout: &ModelLayout,
    src: Option<(usize, usize)>,
    pages: usize,
    first: bool,
) -> Result<Vec<Node>> {
    if layout.cache.values8() {
        pf_page_nodes_on::<PF_SLOTS8>(b, rk, layout, src, pages, first)
    } else {
        pf_page_nodes_on::<PF_SLOTS>(b, rk, layout, src, pages, first)
    }
}

/// [`pf_page_nodes`] on the first `SLOTS` score and weight slots. One merge adds up a row's pages in their order, after the last
/// unit: several smaller ones beside the units cost more time in launches than they save.
fn pf_page_nodes_on<const SLOTS: usize>(
    b: &DagBinder<'_>,
    rk: &RowPageKernels<'_>,
    layout: &ModelLayout,
    src: Option<(usize, usize)>,
    pages: usize,
    first: bool,
) -> Result<Vec<Node>> {
    let pf = &layout.prefill;
    let pg = &layout.pages;
    let [scores, probs] = pg.pf_slots.first::<SLOTS>();
    let mut pipe = RowPipeline::new(rk, PF_M_ATTN, HEAD_DIM, scores, probs)?;
    let mut nodes = Vec::with_capacity(pages * PF_UNITS as usize * 3 + 1);
    let cur_span = match src {
        Some((_, c)) => pg.group_cursor(c)?,
        None => pg.stage_cursor_scalar()?,
    };
    for page in 0..pages {
        let v_page = match src {
            Some((l, c)) => layout.layers[l].v_page(c, page)?,
            None => pg.stage_v_page(page)?,
        };
        for unit in 0..PF_UNITS {
            let (s, head) = ((unit / N_KV_HEADS) as usize, (unit % N_KV_HEADS) as usize);
            let k_page = match src {
                Some((l, c)) => layout.layers[l].k_page(c, head, page)?,
                None => pg.stage_k_page(head, page)?,
            };
            pipe.unit(b, &mut nodes, &RowUnit {
                queries: pf_unit_queries(pf, s, head)?,
                keys: k_page,
                key_rows: PF_PAGE,
                values_pair: v_page,
                partial: pg.pf_part_unit(page, unit)?,
                stats: pg.pf_stats_unit(page, unit)?,
                mask: RowMask::Causal {
                    cursor: cur_span,
                    block_t: PF_SUB,
                    coff: s as u32 * PF_SUB,
                    pbase: page as u32 * PF_PAGE,
                },
                block: None,
            }, None, None)?;
        }
    }
    pipe.finish(&mut nodes);
    let [part, stats, acc, stats_acc] = pg.pf_merge(pages)?;
    let op = row_pipe::combine_vp_acc(b, rk, PF_M_ATTN, PF_UNITS, pages as u32, first, part, stats, acc, stats_acc)?;
    nodes.push(Node { op, after: vec![] });
    Ok(nodes)
}

/// 3-node eDMA stage DAGs for chunks `1..kv_chunks` of every full layer (copies K chunk,
/// paired-V chunk, and the chunk's 128-byte cursor line into `pg.stage_*`).
fn prepare_pf_edma_stage_dags(session: &mut DagSession, layout: &ModelLayout) -> Result<Vec<Vec<PreparedDag>>> {
    let pg = &layout.pages;
    let mut all = Vec::with_capacity(N_LAYERS / 4);
    for l in (0..N_LAYERS).filter(|&l| is_full_layer(l)) {
        check_stop()?;
        let ls = &layout.layers[l];
        let mut stages = Vec::with_capacity((layout.kv_chunks as usize).saturating_sub(1));
        for c in 1..layout.kv_chunks as usize {
            let k_src = ls.k_chunk(c)?;
            let v_src = ls.v_chunk(c)?;
            let cur_src = pg.group_cursor_line(c)?;
            stages.push(session.prepare(|_| {
                let ops = row_pipe::stage_chunk_edma(
                    k_src,
                    pg.stage_k,
                    v_src,
                    pg.stage_v,
                    cur_src,
                    pg.stage_cursor,
                )?;
                Ok(ops.into_iter().map(|op| Node { op, after: vec![] }).collect())
            }).map_err(|e| preparation_context(e, |e| format!("pf_edma_stage[{l},{c}] prep: {e}")))?);
        }
        all.push(stages);
    }
    Ok(all)
}

#[allow(clippy::too_many_arguments)]
fn append_pf_pre_nodes_lbf16(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
    normed: bool,
    ctx: &Lbf16Ctx<'_>,
    banks: &Lbf16SramPlan,
    tile_outs: [Span; 4],
) -> Result<()> {
    let ls = &layout.layers[layer];
    let pf = &layout.prefill;
    let (inp, _, _) = pf.layer_io(layer);
    let after_nrm_buf;
    let after_nrm: &[usize] = if !normed {
        let op_nrm = scaled_op(b, bound, texts, slots.pf_rmsnorm, None, &[inp, ls.in_norm], ls.scale, &[pf.nrm_a])?;
        let nrm_id = nodes.len();
        nodes.push(Node { op: op_nrm, after: vec![] });
        after_nrm_buf = [nrm_id];
        &after_nrm_buf
    } else {
        &[]
    };
    let barrier = PackedStep::new(ctx, banks, tile_outs).bind(b, layer).pre(nodes, PREFILL_ROWS,
        pf.nrm_a, [pf.q_buf, pf.kv_buf, pf.gate_buf], after_nrm)?;
    let full = is_full_layer(layer);
    let prep_slot = if full { slots.pf_attn_prep_vp_nope } else { slots.pf_attn_prep_vp_rope };
    let args = if full {
        attn_prep_vp_nope_args(
            texts.programs[prep_slot],
            PREFILL_ROWS,
            &[HEAD_DIM, PF_M_ATTN, N_KV_HEADS, PF_SUBS as u32],
            layout,
            pf.q_buf,
            pf.kv_buf,
            pf.cursors[0],
            ls.scale,
            pf.q_grouped,
            ls.k_cache,
            ls.v_cache,
        )?
    } else {
        texts.programs[prep_slot].args(&attn_prep_vp_rope_views(
            layout.cache.values8(),
            [pf.q_buf, pf.kv_buf, pf.cursors[0], layout.rope_cos, layout.rope_sin],
            ls.scale,
            None,
            [pf.q_grouped, ls.k_cache, ls.v_cache],
        ))?
    };
    nodes.push(Node {
        op: Operation::Tpc(bound.launch(b, prep_slot, &args)?),
        after: barrier,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn append_pf_post_nodes_lbf16(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    layer: usize,
    ao_in: Span,
    after_ao: &[usize],
    next: Option<usize>,
    ctx: &Lbf16Ctx<'_>,
    banks: &Lbf16SramPlan,
    tile_outs: [Span; 4],
) -> Result<()> {
    let ls = &layout.layers[layer];
    let pf = &layout.prefill;
    let (inp, mid, out) = pf.layer_io(layer);
    let ends = EndKernels { b, bound, texts, bf16: slots.ends, fp8: None, rows: Rows::Tile };
    let res = ends.resnorm(false, [pf.o_buf, ls.post_attn_norm, inp, ls.pre_ff_norm], ls.scale, [mid, pf.nrm_b])?;
    let swi = scaled_op(b, bound, texts, slots.pf_swiglu_whole, None, &[pf.mlp_gate, pf.mlp_up], ls.scale, &[pf.mlp_act])?;
    let down_barrier = PackedStep::new(ctx, banks, tile_outs).bind(b, layer).post(nodes, PREFILL_ROWS,
        [ao_in, pf.o_buf, pf.nrm_b, pf.mlp_gate, pf.mlp_up, pf.mlp_act, pf.mlp_down], after_ao, [res], swi)?;
    let op_end = if let Some(n) = next.filter(|_| ends_with_next_norm(steer, layer)) {
        let above = &layout.layers[n];
        ends.resnorm(true, [pf.mlp_down, ls.post_ff_norm, mid, above.in_norm], above.scale, [out, pf.nrm_a])?
    } else {
        let a4 = texts.programs[slots.pf_post_norm_add].args(&[pf.mlp_down, ls.post_ff_norm, mid, out])?;
        Operation::Tpc(bound.launch(b, slots.pf_post_norm_add, &a4)?)
    };
    nodes.push(Node { op: op_end, after: down_barrier });
    let final_out = match steer {
        Some((sk, sl, st)) if sl == layer => {
            let steer_out = pf.steer.ok_or("missing prefill steer span")?.1;
            nodes.push(Node {
                op: sk.launch(b, [out, st.r, st.doses, steer_out], HIDDEN, PREFILL_ROWS, 1)?,
                after: vec![],
            });
            steer_out
        }
        _ => out,
    };
    if let Some(tap_idx) = TAP_LAYERS.iter().position(|&l| l == layer) {
        let slice_bytes = u64::from(HIDDEN) * u64::from(PREFILL_ROWS) * 2;
        let dst = pf.taps_cat.subspan(tap_idx as u64 * slice_bytes, slice_bytes)?;
        let a5 = texts.programs[slots.pf_copy].args(&[final_out, dst])?;
        nodes.push(Node {
            op: Operation::Tpc(bound.launch(b, slots.pf_copy, &a5)?),
            after: vec![],
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_prefill_dags_with(
    session: &mut DagSession,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    lbf16: Option<&Lbf16Ctx<'_>>,
) -> Result<PrefillDags> {
    let embed_dag = session.prepare(|b| build_pf_embed_nodes(b, bound, rk, slots, texts, layout))?;
    let skip = direct_trace::skip()?;
    let pf_reuse = pf_scratch_reuse(layout);
    let n_groups = N_LAYERS / 4;
    let inplace = (layout.kv_chunks as usize).min(INPLACE_CHUNKS);
    let lbf16_plan = match (lbf16, layout.lbf16) {
        (Some(ctx), Some(lb)) => Some((ctx, Lbf16SramPlan::from_banks(lb.pf_hbm_banks)?, lb.pf_tile_out)),
        (None, None) => None,
        _ => return Err("LBF16 prefill DAGs require matching LBF16 layout and weights".into()),
    };

    let mut pf_group_pre = Vec::with_capacity(n_groups);
    let mut pf_post = Vec::with_capacity(n_groups);
    let mut pf_chunk0 = Vec::with_capacity(n_groups);
    let mut pf_full_chunk = Vec::with_capacity(n_groups);
    for g in 0..n_groups {
        check_stop()?;
        let base_l = 4 * g;
        let full_l = base_l + PF_SWA_FUSED;
        if let Some((ctx, banks, tile_outs)) = lbf16_plan.as_ref() {
            let mut grp_dags = Vec::with_capacity(7);
            let tv = PfTileView::single(slots, layout, 0);
            for l in base_l..full_l {
                let what_pre = format!("pf_lbf16_swa_pre[{l}]");
                grp_dags.push(session.prepare_tiled_windows_reusing(&pf_reuse, |b| {
                    let (mut nodes, mut est) = (Vec::with_capacity(96), Vec::with_capacity(96));
                    append_pf_pre_nodes_lbf16(
                        &mut nodes, b, bound, slots, texts, layout, l,
                        l > base_l && ends_with_next_norm(steer, l - 1),
                        ctx, banks, *tile_outs,
                    )?;
                    append_pf_swa_nodes_tv(&mut nodes, &mut est, b, bound, rk, slots, texts, layout, &tv, l)?;
                    Ok(direct_trace::thin(direct_trace::edges(b, nodes, &pf_reuse, &[], &what_pre)?, skip))
                }).map_err(|e| preparation_context(e, |e| format!("{what_pre} prep: {e}")))?);
                let what_post = format!("pf_lbf16_swa_post[{l}]");
                grp_dags.push(session.prepare_tiled_windows_reusing(&pf_reuse, |b| {
                    let mut nodes = Vec::with_capacity(112);
                    append_pf_post_nodes_lbf16(
                        &mut nodes, b, bound, slots, texts, layout, steer, l, tv.ao_in(), &[], Some(l + 1), ctx, banks, *tile_outs,
                    )?;
                    Ok(direct_trace::thin(direct_trace::edges(b, nodes, &pf_reuse, &[], &what_post)?, skip))
                }).map_err(|e| preparation_context(e, |e| format!("{what_post} prep: {e}")))?);
            }
            let what_fp = format!("pf_lbf16_full_pre[{full_l}]");
            grp_dags.push(session.prepare_tiled_windows_reusing(&pf_reuse, |b| {
                let mut nodes = Vec::with_capacity(32);
                append_pf_pre_nodes_lbf16(
                    &mut nodes, b, bound, slots, texts, layout, full_l,
                    ends_with_next_norm(steer, full_l - 1),
                    ctx, banks, *tile_outs,
                )?;
                Ok(direct_trace::thin(direct_trace::edges(b, nodes, &pf_reuse, &[], &what_fp)?, skip))
            }).map_err(|e| preparation_context(e, |e| format!("{what_fp} prep: {e}")))?);
            pf_group_pre.push(grp_dags);

            let what_post = format!("pf_lbf16_post[{g}]");
            pf_post.push(session.prepare_tiled_windows_reusing(&pf_reuse, |b| {
                let (mut nodes, mut est) = (Vec::with_capacity(120), Vec::with_capacity(16));
                append_pf_attn_out_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, &tv, full_l)?;
                let ao_id = nodes.len() - 1;
                append_pf_post_nodes_lbf16(
                    &mut nodes, b, bound, slots, texts, layout, steer, full_l, tv.ao_in(), &[ao_id], None, ctx, banks, *tile_outs,
                )?;
                Ok(direct_trace::thin(direct_trace::edges(b, nodes, &pf_reuse, &[], &what_post)?, skip))
            }).map_err(|e| preparation_context(e, |e| format!("{what_post} prep: {e}")))?);
        } else {
            let dag = session.prepare_tiled_windows_reusing(&pf_reuse, |b| {
                let (mut nodes, mut est) = (Vec::with_capacity(256), Vec::with_capacity(256));
                let mut marks = Vec::new();
                let mut copied: Option<usize> = None;
                for l in base_l..=full_l {
                    let start = nodes.len();
                    let tv = PfTileView::single(slots, layout, if l < full_l { l - base_l } else { 0 });
                    marks.push((start, format!("layer {l} projections")));
                    append_pf_pre_gemms_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, &tv, l, l > base_l && ends_with_next_norm(steer, l - 1))?;
                    // the layers above write the buffer the drafter's copy reads again
                    nodes[start].after.extend(copied.take());
                    append_pf_attn_prep_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, &tv, l)?;
                    if l == full_l {
                        break;
                    }
                    marks.push((nodes.len(), format!("layer {l} window attention")));
                    append_pf_swa_nodes_tv(&mut nodes, &mut est, b, bound, rk, slots, texts, layout, &tv, l)?;
                    marks.push((nodes.len(), format!("layer {l} output and MLP")));
                    copied = append_pf_post_nodes_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, steer, &tv, l, Some(l + 1))?;
                }
                Ok(direct_trace::thin(direct_trace::edges(b, nodes, &pf_reuse, &marks, &format!("pf_group_pre[{g}]"))?, skip))
            }).map_err(|e| preparation_context(e, |e| format!("pf_group_pre[{g}] prep: {e}")))?;
            pf_group_pre.push(vec![dag]);

            pf_post.push(session.prepare_tiled_windows_reusing(&pf_reuse, |b| {
                let (mut nodes, mut est) = (Vec::with_capacity(32), Vec::with_capacity(32));
                let tv = PfTileView::single(slots, layout, 0);
                append_pf_attn_out_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, &tv, full_l)?;
                append_pf_post_nodes_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, steer, &tv, full_l, None)?;
                let marks = vec![(0, "the end of the attention".to_string()), (1, "the output and MLP".to_string())];
                Ok(direct_trace::thin(direct_trace::edges(b, nodes, &pf_reuse, &marks, &format!("pf_post[{g}]"))?, skip))
            }).map_err(|e| preparation_context(e, |e| format!("pf_post[{g}] prep: {e}")))?);
        }

        let mut c0_vec = Vec::with_capacity(PF_PAGES);
        for pages in 1..=PF_PAGES {
            c0_vec.push(prepare_pf_pages_dag(session, rk, layout, Some((full_l, 0)), pages, true)?);
        }
        pf_chunk0.push(c0_vec.try_into().map_err(|_| "pf_chunk0 count mismatch")?);

        let mut full_vec = Vec::with_capacity(inplace.saturating_sub(1));
        for c in 1..inplace {
            full_vec.push(prepare_pf_pages_dag(session, rk, layout, Some((full_l, c)), PF_PAGES, false)?);
        }
        pf_full_chunk.push(full_vec);
    }

    let pf_edma_stage = prepare_pf_edma_stage_dags(session, layout)?;
    let mut staged_vec = Vec::with_capacity(PF_PAGES);
    for pages in 1..=PF_PAGES {
        staged_vec.push(prepare_pf_pages_dag(session, rk, layout, None, pages, false)?);
    }
    let pf_pages_staged = staged_vec.try_into().map_err(|_| "pf_pages_staged count mismatch")?;

    Ok(PrefillDags {
        embed_dag,
        pf_group_pre,
        pf_chunk0,
        pf_full_chunk,
        pf_edma_stage,
        pf_pages_staged,
        pf_post,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_pf_pre_only_stream(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    tv: &PfTileView,
    layer: usize,
) -> Result<(Vec<Node>, Vec<u32>)> {
    let mut nodes = Vec::with_capacity(16);
    let mut est = Vec::with_capacity(16);
    append_pf_pre_gemms_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, tv, layer, false)?;
    let reuse = tv.dense_reuse();
    let nodes = b
        .with_tiled_reuse(nodes, &reuse)
        .map_err(|e| format!("pf_pair_pre_only[{layer}] edges: {e}"))?;
    Ok((nodes, est))
}

#[allow(clippy::too_many_arguments)]
fn build_pf_swa_attn_stream(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    tv: &PfTileView,
    layer: usize,
) -> Result<(Vec<Node>, Vec<u32>)> {
    let mut nodes = Vec::with_capacity(64);
    let mut est = Vec::with_capacity(64);
    append_pf_attn_prep_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, tv, layer)?;
    append_pf_swa_nodes_tv(&mut nodes, &mut est, b, bound, rk, slots, texts, layout, tv, layer)?;
    let reuse = tv.swa_reuse();
    let nodes = b
        .with_tiled_reuse(nodes, &reuse)
        .map_err(|e| format!("pf_pair_swa_attn[{layer}] edges: {e}"))?;
    Ok((nodes, est))
}

/// The end of layer `post_l` (of a full layer from the sums of its pages on) and, with `next`, the projections into that layer's
/// attention, for a full layer also its queries, keys and values and its page cursors.
#[allow(clippy::too_many_arguments)]
fn build_pf_post_next_pre_stream(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    tv: &PfTileView,
    post_l: usize,
    next: Option<usize>,
) -> Result<(Vec<Node>, Vec<u32>)> {
    let mut nodes = Vec::with_capacity(48);
    let mut est = Vec::with_capacity(48);
    if is_full_layer(post_l) {
        append_pf_attn_out_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, tv, post_l)?;
    }
    // (no buffer is written twice in this program, so the drafter's copy needs no edge)
    append_pf_post_nodes_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, steer, tv, post_l, next)?;
    if let Some(l) = next {
        append_pf_pre_gemms_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, tv, l, ends_with_next_norm(steer, post_l))?;
    }
    if let Some(l) = next.filter(|&l| is_full_layer(l)) {
        append_pf_attn_prep_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, tv, l)?;
        let cur_lines = layout.pages.group_cursors_view(layout.kv_chunks)?;
        push_est(
            &mut nodes,
            &mut est,
            row_pipe::cursors(b, rk, tv.pf.cursors[0], cur_lines, layout.kv_chunks, KV_CHUNK)?,
            20,
        );
    }
    let reuse = tv.dense_reuse();
    let nodes = b
        .with_tiled_reuse(nodes, &reuse)
        .map_err(|e| format!("pf_pair_dense[{post_l}] edges: {e}"))?;
    Ok((nodes, est))
}

fn pf_pair_score(op: &Operation, t: u32) -> u32 {
    let pct = match op {
        Operation::Gemm(_) | Operation::DenseF32(_) | Operation::Fp32(_) => 130,
        Operation::Tpc(_) => 112,
        _ => 100,
    };
    (u64::from(t) * pct / 100).max(1) as u32
}

/// Prepare half-layer staggered two-tile paired 512-row prefill DAGs (Tile A at `base`,
/// Tile B at `base + 512`), keeping both dense A-operands (`nrm_a`, `nrm_b`, FP8 `act`)
/// AND SWA ping-pong scores/probs 100% resident in the 44.5 MiB SRAM pool while overlapping
/// one tile's MME-heavy dense post+pre against the other tile's TPC-heavy SWA attention.
#[allow(clippy::too_many_arguments)]
fn prepare_prefill_pair_dags(
    session: &mut DagSession,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    sram_span: Span,
    pf_a_hbm: PrefillScratch,
    fp8_a_hbm: Option<Fp8Acts>,
) -> Result<PrefillPairDags> {
    let pg = &layout.pages;
    let skip = direct_trace::skip()?;
    // The pool: one tile's inputs of the dense products, behind them the other tile's (`s6`) or the window slots, and at the end
    // both tiles' gated attention outputs, which one program leaves for the next, behind the slots of the page programs between.
    // TODO(rusty-bends-overhaul): no two of these overlap that are live at once.
    let tiles = [
        (pf_a_hbm, fp8_a_hbm, pg.pf_swa_part[0], pg.pf_swa_stats[0]),
        (layout.prefill_b, layout.fp8.map(|f| f.prefill_b), pg.pf_swa_part_b, pg.pf_swa_stats_b),
    ];
    // (BF16 activations of the MLP stay in HBM)
    let (nrm, act, ao) = match fp8_a_hbm {
        Some(f) => (f.nrm_a.bytes(), f.act.bytes(), f.ao.bytes()),
        None => (pf_a_hbm.nrm_a.bytes(), 0, pf_a_hbm.ao_flat.bytes()),
    };
    let dense = 2 * nrm + act;
    let outputs = sram_span.bytes().checked_sub(2 * ao).ok_or("SRAM pool below a pair's outputs")?;
    let mut used = dense;
    let window = PfSlots::new(SWA_RING, layout.cache.values8(), |bytes| {
        used += bytes;
        Ok(sram_span.subspan(used - bytes, bytes)?)
    })?;
    let kept = sram_span.subspan(outputs, 2 * ao)?;
    if used.max(2 * dense) > outputs || pg.pf_slots.all().any(|s| s.overlaps(kept)) {
        return Err("the prompt pair's SRAM places overlap".into());
    }
    let view = |tile: usize, place: u64| -> Result<PfTileView> {
        let (mut pf, mut f8, swa_part, swa_stats) = tiles[tile];
        let at = |off: u64, len: u64| sram_span.subspan(place * dense + off, len);
        let (nrm_a, nrm_b, ao) = (at(0, nrm)?, at(nrm, nrm)?, kept.subspan(tile as u64 * ao, ao)?);
        match &mut f8 {
            Some(f) => *f = Fp8Acts { nrm_a, nrm_b, ao, act: at(2 * nrm, act)? },
            None => (pf.nrm_a, pf.nrm_b, pf.ao_flat) = (nrm_a, nrm_b, ao),
        }
        let full_q_grouped = layout.prefill.q_grouped;
        Ok(PfTileView { pf, f8: slots.fp8.zip(f8), swa_slots: window, swa_part, swa_stats, full_q_grouped })
    };
    // (a window stream touches none of the dense inputs)
    let [tv_a_d0, tv_b_d0, tv_b_d1] = [view(0, 0)?, view(1, 0)?, view(1, 1)?];

    let r_a_d0 = tv_a_d0.dense_reuse();
    let r_b_d0 = tv_b_d0.dense_reuse();
    // (the streams of one tile's window layer and of the other's MLP and projections, for the timing run)
    let streams = [("pages", 3), ("window", 0), ("post and pre", 0), ("page finish", 3)];
    let slab = g2cf_exec::arena::Arena::hbm(layout.base, layout.total_bytes)?.backing();
    for (what, layer) in streams.into_iter().filter(|_| direct_trace::op_prof()) {
        let mut seen = (Vec::new(), Vec::new());
        let dag = session.prepare_tiled_windows_reusing(&[slab, sram_span], |b| {
            seen = match (what, layer) {
                // (its first units, and the merge at its end)
                ("pages", l) => {
                    let mut nodes = pf_page_nodes(b, rk, layout, Some((l, 0)), PF_PAGES, false)?;
                    nodes.drain(27..nodes.len() - 1);
                    (nodes, vec![])
                }
                ("window", l) => build_pf_swa_attn_stream(b, bound, rk, slots, texts, layout, &tv_a_d0, l)?,
                (_, l) => build_pf_post_next_pre_stream(b, bound, rk, slots, texts, layout, steer, &tv_b_d0, l, Some(l + 1))?,
            };
            Ok(seen.0[..1].to_vec())
        })?;
        session.release(dag)?;
        direct_trace::solo(session, what, &seen.0, &seen.1, &[slab, sram_span])?;
    }

    let embed_pair = session.prepare(|b| {
        let a_args = texts.programs[slots.pf_embed]
            .args(&[layout.embed_tokens, pf_a_hbm.tok_ids, pf_a_hbm.res_a])?;
        let b_args = texts.programs[slots.pf_embed]
            .args(&[layout.embed_tokens, layout.prefill_b.tok_ids, layout.prefill_b.res_a])?;
        Ok(vec![
            Node { op: Operation::Tpc(bound.launch(b, slots.pf_embed, &a_args)?), after: vec![] },
            Node { op: Operation::Tpc(bound.launch(b, slots.pf_embed, &b_args)?), after: vec![] },
        ])
    })?;

    let lead_a = session.prepare_tiled_windows_reusing(&r_a_d0, |b| {
        let (nodes, _) = build_pf_pre_only_stream(b, bound, slots, texts, layout, &tv_a_d0, 0)?;
        Ok(direct_trace::thin(nodes, skip))
    })?;

    let mut groups = Vec::with_capacity(N_LAYERS / 4);
    let score_fn: Option<&dyn Fn(&Operation, u32) -> u32> = Some(&pf_pair_score);
    for g in 0..N_LAYERS / 4 {
        check_stop()?;
        let mut programs = Vec::with_capacity(7);
        for (i, streams) in pair_group(g).into_iter().enumerate() {
            // (behind the other tile's dense inputs in the pool, where it has any)
            let both = streams.iter().all(|s| matches!(s, Stream::Between(..)));
            let views = [&tv_a_d0, if both { &tv_b_d1 } else { &tv_b_d0 }];
            let reuse: Vec<Span> = views.iter().zip(&streams).flat_map(|(tv, s)| if let Stream::Window(_) = s { tv.swa_reuse() } else { tv.dense_reuse() }).collect();
            let dag = session.prepare_tiled_windows_reusing(&reuse, |b| {
                let build = |tile: usize| match streams[tile] {
                    Stream::Window(l) => build_pf_swa_attn_stream(b, bound, rk, slots, texts, layout, views[tile], l),
                    Stream::Between(Some(l), next) => build_pf_post_next_pre_stream(b, bound, rk, slots, texts, layout, steer, views[tile], l, next),
                    Stream::Between(None, next) => build_pf_pre_only_stream(b, bound, slots, texts, layout, views[tile], next.ok_or("no layer")?),
                };
                let merged = mg_merge_pair(b, [build(0)?, build(1)?], &reuse, score_fn)?;
                Ok(direct_trace::thin(merged, skip))
            });
            programs.push(dag.map_err(|e| preparation_context(e, |e| format!("pf_pair s{i}[{g}] prep: {e}")))?);
        }
        groups.push(programs.try_into().map_err(|_| "a group of a prompt pair has seven programs")?);
    }

    let tail_b = session.prepare_tiled_windows_reusing(&r_b_d0, |b| {
        let (nodes, _) = build_pf_post_next_pre_stream(b, bound, rk, slots, texts, layout, steer, &tv_b_d0, N_LAYERS - 1, None)?;
        Ok(direct_trace::thin(nodes, skip))
    })?;

    Ok(PrefillPairDags {
        embed_pair,
        lead_a,
        groups,
        tail_b,
    })
}

/// One SRAM pool of 44.5 MiB or a little more, aliased across disjoint program classes, and `layout`'s prefill dense
/// A-operands and attention slots repointed into it:
/// - single-tile prefill dense A-operands (pf_group_pre / pf_post): BF16 44.5 MiB, FP8 22.25 MiB and behind
///   them the window slots (22.5 MiB with FP8 values, else 20);
/// - paired prefill (`prepare_prefill_pair_dags` lays it out): its last 4 MiB (BF16: 8) live across the page
///   programs between the pairs;
/// - prefill full attention (disjoint pf_pages DAGs): scores/weights, two slots of BF16 values in 32 MiB
///   [0..32M), three of FP8 values in 36 MiB [0..36M);
/// - decode attention (all decode DAGs, disjoint from prefill): 22.25 MiB [0..22.25M) scores/probs/partials/stats.
/// Every class runs alone, so a batched layout's decode slots may alias the pool's start as well.
pub(super) fn place_sram(session: &mut DagSession, layout: &mut ModelLayout) -> Result<ResidentBuffer> {
    let bytes = sram_bytes(layout);
    let sram = session.alloc_sram_aligned(bytes, 128)?;
    bind_sram(layout, sram.span())?;
    Ok(sram)
}

fn prefill_sizes(layout: &ModelLayout) -> (u64, u64, u64) {
    match &layout.fp8 {
        Some(f) => (f.prefill.nrm_a.bytes(), f.prefill.act.bytes(), f.prefill.ao.bytes()),
        None => (layout.prefill.nrm_a.bytes(), layout.prefill.mlp_act.bytes(), layout.prefill.ao_flat.bytes()),
    }
}

pub(super) fn sram_bytes(layout: &ModelLayout) -> u64 {
    let (sz_nrm, sz_act, sz_ao) = prefill_sizes(layout);
    let window = if layout.fp8.is_some() { PfSlots::total(SWA_RING, layout.cache.values8()) } else { 0 };
    let dense_sram = sz_nrm * 2 + sz_act + sz_ao * 3 + window;
    let ds = PagesScratch::DECODE_SLOT_BYTES;
    let swp = layout.pages.decode_swa_part[0].bytes();
    let sws = layout.pages.decode_swa_stats[0].bytes();
    // LBF16 decode needs 2 x 19.5 MiB ping-pong banks [0..39M) disjoint from decode SWA
    // scores/probs/part[0]/stats[0] [39..47.75M) = 50,069,504 B <= 50,329,600 B stock SRAM.
    let lbf16_sram = if layout.lbf16.is_some() {
        2 * LBF16_BANK_BYTES + 4 * ds + swp + sws
    } else {
        0
    };
    (44 * (1u64 << 20) + 512 * (1u64 << 10)).max(dense_sram).max(lbf16_sram)
}

// TODO(rusty-bends-overhaul): the exact same placement is checked on host and bound on card.
pub(super) fn bind_sram(layout: &mut ModelLayout, sram: Span) -> Result<()> {
    let (sz_nrm, sz_act, sz_ao) = prefill_sizes(layout);
    let ds = PagesScratch::DECODE_SLOT_BYTES;
    let dp = layout.pages.decode_ao_part[0].bytes();
    let dst = layout.pages.decode_stats[0].bytes();
    let swp = layout.pages.decode_swa_part[0].bytes();
    let sws = layout.pages.decode_swa_stats[0].bytes();
    let mut off = 0u64;
    let mut take = |len: u64| -> Result<Span> {
        let sp = sram.subspan(off, len)?;
        off += len;
        Ok(sp)
    };
    if let Some(f) = layout.fp8.as_mut() {
        f.prefill.nrm_a = take(sz_nrm)?;
        f.prefill.nrm_b = take(sz_nrm)?;
        f.prefill.act = take(sz_act)?;
        f.pf_ao_swa = [take(sz_ao)?, take(sz_ao)?, take(sz_ao)?];
        f.prefill.ao = f.pf_ao_swa[0];
        layout.pages.pf_swa_slots = PfSlots::new(SWA_RING, layout.cache.values8(), &mut take)?;
    } else {
        layout.prefill.nrm_a = take(sz_nrm)?;
        layout.prefill.nrm_b = take(sz_nrm)?;
        layout.prefill.mlp_act = take(sz_act)?;
        layout.prefill.ao_flat_swa[0] = take(sz_ao)?;
        layout.prefill.ao_flat_swa[1] = take(sz_ao)?;
        layout.prefill.ao_flat_swa[2] = take(sz_ao)?;
        layout.prefill.ao_flat = layout.prefill.ao_flat_swa[0];
    }
    // Alias [0..32 MiB) for disjoint prefill full-attention page DAGs (BF16, FP8 & LBF16).
    let mut pf_off = 0u64;
    layout.pages.pf_slots = PfSlots::new(PF_PAGE, layout.cache.values8(), |len| {
        pf_off += len;
        Ok(sram.subspan(pf_off - len, len)?)
    })?;

    if let Some(lb) = layout.lbf16.as_mut() {
        // LBF16 decode SRAM map (47.75 MiB):
        // - [0..39.0 MiB): 2 x 19.5 MiB LBF16 ping-pong banks (decode pre+swa & post DAGs)
        // - [39.0..47.75 MiB): decode_scores/probs + decode_swa_part[0]/stats[0] (100% disjoint)
        // - [0..12.0 MiB) aliased by full-attention chunk/quad DAGs (which never touch LBF16 banks)
        // TODO(rusty-bends-overhaul): LBF16 decode banks [0..39 MiB) are strictly disjoint from
        // decode_scores/probs/swa_part[0]/swa_stats[0] [39..47.75 MiB), and full-attention
        // decode_ao_part/stats [0..12 MiB) are disjoint from decode_scores/probs [39..47 MiB).
        let mut lb_off = 0u64;
        let mut take_lb = |len: u64| -> Result<Span> {
            let sp = sram.subspan(lb_off, len)?;
            lb_off += len;
            Ok(sp)
        };
        lb.sram_banks = [take_lb(LBF16_BANK_BYTES)?, take_lb(LBF16_BANK_BYTES)?];
        layout.pages.decode_scores = [take_lb(ds)?, take_lb(ds)?];
        layout.pages.decode_probs = [take_lb(ds)?, take_lb(ds)?];
        layout.pages.decode_swa_part[0] = take_lb(swp)?;
        layout.pages.decode_swa_stats[0] = take_lb(sws)?;
        let mut full_off = 0u64;
        let mut take_full = |len: u64| -> Result<Span> {
            let sp = sram.subspan(full_off, len)?;
            full_off += len;
            Ok(sp)
        };
        layout.pages.decode_ao_part = [take_full(dp)?, take_full(dp)?, take_full(dp)?, take_full(dp)?];
        layout.pages.decode_stats = [take_full(dst)?, take_full(dst)?, take_full(dst)?, take_full(dst)?];
    } else {
        // Alias [0..22.25 MiB) for decode attention (scores, probs, 4-chunk partials/stats, 3-layer SWA partials/stats).
        let mut dec_off = 0u64;
        let mut take_dec = |len: u64| -> Result<Span> {
            let sp = sram.subspan(dec_off, len)?;
            dec_off += len;
            Ok(sp)
        };
        layout.pages.decode_scores = [take_dec(ds)?, take_dec(ds)?];
        layout.pages.decode_probs = [take_dec(ds)?, take_dec(ds)?];
        layout.pages.decode_ao_part = [take_dec(dp)?, take_dec(dp)?, take_dec(dp)?, take_dec(dp)?];
        layout.pages.decode_stats = [take_dec(dst)?, take_dec(dst)?, take_dec(dst)?, take_dec(dst)?];
        layout.pages.decode_swa_part = [take_dec(swp)?, take_dec(swp)?, take_dec(swp)?];
        layout.pages.decode_swa_stats = [take_dec(sws)?, take_dec(sws)?, take_dec(sws)?];
    }
    Ok(())
}

/// Zero all K/V cache spans once at startup using an 8 MiB zero tile in SRAM via stock eDMA
/// so masked future positions in any page never hold stale NaN/Inf patterns (`0.0 * NaN`).
pub(super) fn zero_kv_cache(session: &mut DagSession, sram: ResidentBuffer, layout: &ModelLayout) -> Result<()> {
    zero_spans(session, sram, layout.layers.iter().flat_map(|ls| [ls.k_cache, ls.v_cache]))
}

fn append_pf_page_programs<'a>(
    pfd: &'a PrefillDags,
    g: usize,
    end: u32,
    v: &mut Vec<(&'static str, &'a PreparedDag)>,
) {
    let p0 = MG_GRID.group_pages(end, 0);
    v.push(("pages", &pfd.pf_chunk0[g][p0 - 1]));
    let inplace = 1 + pfd.pf_full_chunk[g].len();
    let total_chunks = 1 + pfd.pf_edma_stage[g].len();
    for c in 1..total_chunks {
        let pages = MG_GRID.group_pages(end, c);
        if pages == 0 {
            break;
        }
        if c < inplace && pages == PF_PAGES {
            v.push(("pages", &pfd.pf_full_chunk[g][c - 1]));
        } else {
            v.push(("stage", &pfd.pf_edma_stage[g][c - 1]));
            v.push(("pages", &pfd.pf_pages_staged[pages - 1]));
        }
    }
}

/// The programs of one 512-row prefill tile at `base`, in order, with a short kind name.
fn pf_programs<'a>(pfd: &'a PrefillDags, base: u32) -> Vec<(&'static str, &'a PreparedDag)> {
    let mut v = vec![("embed", &pfd.embed_dag)];
    let end = base + PREFILL_ROWS;
    for g in 0..pfd.pf_group_pre.len() {
        for d in &pfd.pf_group_pre[g] {
            v.push(("pre", d));
        }
        append_pf_page_programs(pfd, g, end, &mut v);
        v.push(("post", &pfd.pf_post[g]));
    }
    v
}

/// The stages of a prompt pair, whose number, unlike that of its programs, does not depend on the position:
/// the embedding, tile A up to its first attention, of each group six programs, the pages of tile A, the
/// last program and the pages of tile B, and the end of tile B.
pub(super) const PAIR_STAGES: usize = 3 + 9 * (N_LAYERS / 4);

/// The programs of two consecutive 512-row prefill tiles (`base` and `base + 512`), and how many there are
/// up to the end of each stage ([`PAIR_STAGES`]).
fn pf_pair_programs<'a>(
    pfd: &'a PrefillDags,
    pair: &'a PrefillPairDags,
    base: u32,
) -> (Vec<(&'static str, &'a PreparedDag)>, [usize; PAIR_STAGES]) {
    let end_a = base + PREFILL_ROWS;
    let end_b = base + 2 * PREFILL_ROWS;
    let mut v = Vec::with_capacity(140);
    let (mut ends, mut stage) = ([0; PAIR_STAGES], 0);
    let mut end = |v: &Vec<_>| {
        ends[stage] = v.len();
        stage += 1;
    };
    v.push(("embed", &pair.embed_pair));
    end(&v);
    v.push(("lead", &pair.lead_a));
    end(&v);
    for (g, grp) in pair.groups.iter().enumerate() {
        for dag in &grp[..6] {
            v.push(("swa_dense", dag));
            end(&v);
        }
        append_pf_page_programs(pfd, g, end_a, &mut v);
        end(&v);
        v.push(("dense_dense", &grp[6]));
        end(&v);
        append_pf_page_programs(pfd, g, end_b, &mut v);
        end(&v);
    }
    v.push(("tail", &pair.tail_b));
    end(&v);
    (v, ends)
}

/// Puts `embeds` in the place of rows of the tile at `at`, which has `most`: `(row, values)`, in order.
/// Rows that follow each other go up in one piece.
// TODO(rusty-bends-overhaul): every row lands at its own place in the tile, and none outside it.
fn upload_rows(session: &mut DagSession, hbm: ResidentBuffer, at: u64, most: u32, embeds: &[(u32, &[u16])]) -> Result<()> {
    for (first, bytes) in row_pieces(most, embeds)? {
        session.upload_range(hbm, at + u64::from(first) * u64::from(HIDDEN) * 2, &bytes)?;
    }
    Ok(())
}

/// The pieces of [`upload_rows`]: the first row of each and its bytes.
fn row_pieces(most: u32, embeds: &[(u32, &[u16])]) -> Result<Vec<(u32, Vec<u8>)>> {
    if embeds.iter().any(|&(row, values)| row >= most || values.len() != HIDDEN as usize) {
        return Err("vision embedding rows do not match the tile".into());
    }
    let piece = |run: &[(u32, &[u16])]| {
        let mut bytes = Vec::with_capacity(run.len() * HIDDEN as usize * 2);
        run.iter().for_each(|(_, values)| bytes.extend_from_slice(crate::logit_row::as_bytes(values)));
        (run[0].0, bytes)
    };
    Ok(embeds.chunk_by(|a, b| a.0 + 1 == b.0).map(piece).collect())
}

/// One 512-row prompt tile at `base` on `layout`'s caches: the single-lane prefill programs,
/// which a batched layout also runs for its lanes (one lane's caches at a time).
pub(super) fn run_prefill_tile(
    session: &mut DagSession,
    hbm: ResidentBuffer,
    layout: &ModelLayout,
    dags: &PrefillDags,
    tokens: &[u32; PREFILL_ROWS as usize],
    base: u32,
    embeds: &[(u32, &[u16])],
) -> Result<()> {
    let pf = &layout.prefill;
    let mut ids = [0u8; PREFILL_ROWS as usize * 4];
    for (i, &t) in tokens.iter().enumerate() {
        ids[i * 4..(i + 1) * 4].copy_from_slice(&(t as i32).to_le_bytes());
    }
    session.upload_range(hbm, layout.offset(pf.tok_ids), &ids)?;
    // Every prompt kernel takes the tile's first position and its own offset in the tile.
    session.upload_range(hbm, layout.offset(pf.cursors[0]), &(base as i32).to_le_bytes())?;
    if !embeds.is_empty() {
        direct_trace::run_drained(session, &[&dags.embed_dag])?;
        upload_rows(session, hbm, layout.offset(pf.res_a), PREFILL_ROWS, embeds)?;
    }
    let skip = usize::from(!embeds.is_empty());
    let programs: Vec<&PreparedDag> = pf_programs(dags, base)
        .into_iter()
        .skip(skip)
        .map(|(_, dag)| dag)
        .collect();
    if !programs.is_empty() {
        direct_trace::run_tile(session, &programs)?;
    }
    Ok(())
}

pub(super) struct DraftDags {
    pub(super) ctx_whole: PreparedDag,
    pub(super) pf_ctx_whole: PreparedDag,
    pub(super) pf_ctx_whole_b: PreparedDag,
    pub(super) draft_whole: PreparedDag,
}

pub(super) struct ResidentModel {
    pub(super) session: DagSession,
    pub(super) hbm: ResidentBuffer,
    pub(super) layout: ModelLayout,
    pub(super) t1_plan: DecodePlan,
    pub(super) readout_dag: PreparedDag,
    pub(super) block_plan: Option<DecodePlan>,
    pub(super) calib_dags: Option<CalibDags>,
    pub(super) prompt_plan: PromptPlan,
    pub(super) prefill_dags: PrefillDags,
    pub(super) prefill_pair_dags: Option<PrefillPairDags>,
    pub(super) draft_dags: Option<DraftDags>,
    /// The shared readers of this owner's steps, when the load asked for any.
    taps: Option<Taps>,
    /// Deferred tap binding executed after vision tower, drafter and prefix programs so optional
    /// observatory gather DAGs never take command pages away from required load stages.
    pending_taps: Option<(DirectPlan, VerifiedArcs, bool)>,
    /// The kernels of the programs in place that [`Self::fill_in_place`] prepares, until it has.
    later: Option<(Arc<RowPageTexts>, Vec<StagedKernel>, Slots)>,
    /// Optional activation steering runtime (`--steer`).
    steer: Option<SteerRuntime>,
    /// The other cards that read this load's prompts with it.
    pub(super) relay: Option<Relay>,
    /// Tokens of this request taken from the list of their row's best scores, and from the whole row.
    pub(super) picked: [u64; 2],
}

/// How a load opens its session for the shared taps.
pub(super) struct Tapping<'a> {
    /// What the readers take. Needs `profile`.
    pub(super) plan: Option<DirectPlan>,
    pub(super) capture: Option<&'a crate::engine::insight::direct::decode_capture::Plan>,
    /// A staged NIC profile on the stock compute firmware.
    pub(super) profile: Option<&'a Path>,
    pub(super) lease: Option<&'a Lease>,
}

impl Tapping<'_> {
    pub(super) fn none() -> Self {
        Tapping {
            plan: None,
            capture: None,
            profile: None,
            lease: None,
        }
    }
}

pub(super) struct EmbedRows {
    pub(super) positions: Vec<u32>,
    pub(super) rows: Vec<u16>,
    /// Which image each run of rows shows.
    pub(super) images: Vec<crate::engine::shared::prefix_cache::ImageId>,
}

impl EmbedRows {
    pub(super) fn at(&self, pos: u32) -> Option<&[u16]> {
        let i = self.positions.binary_search(&pos).ok()?;
        let h = HIDDEN as usize;
        Some(&self.rows[i * h..(i + 1) * h])
    }

    pub(super) fn has_any_in(&self, start: u32, end: u32) -> bool {
        let idx = self.positions.partition_point(|&p| p < start);
        self.positions.get(idx).is_some_and(|&p| p < end)
    }
}

impl ResidentModel {
    pub(super) fn open_and_load(
        model_dir: &Path,
        files: &WeightFiles,
        kernels_dir: &Path,
        h6_path: &Path,
        spec: &ModelSpec,
        live: &crate::live_report::LiveReporter,
    ) -> Result<Self> {
        let ended = Ended::default();
        Self::open_and_load_inner(
            model_dir,
            files,
            kernels_dir,
            h6_path,
            spec,
            MAX_CTX,
            false,
            Drafter::Absent,
            false,
            true,
            super::spec::DraftLogitScale::default(),
            None,
            None,
            None,
            false,
            false,
            Tapping::none(),
            0,
            live,
            &ended,
            #[cfg(feature = "rapid-family")]
            None,
        )
        .map_err(|e| ended.told(e.to_string()).into())
    }

    /// `with_block`: prepare the 16-row block verifier (its scratch is part of
    /// every layout). `drafter`: the DFlash2 drafter to lay out and prepare, if any.
    /// `for_calibrate`: also prepare per-layer block DAGs for FP8 calibration.
    /// `beside`: HBM bytes the caller allocates from the session after the load.
    // TODO(rusty-bends-overhaul): prove a drafter is never prepared without the block
    // verifier, and that the block programs touch no drafter span.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn open_and_load_mode(
        model_dir: &Path,
        files: &WeightFiles,
        kernels_dir: &Path,
        h6_path: &Path,
        spec: &ModelSpec,
        max_ctx: u32,
        with_block: bool,
        drafter: Drafter,
        for_calibrate: bool,
        draft_scale: super::spec::DraftLogitScale,
        fp8_files: Option<&Fp8Files>,
        readout: Option<Readout>,
        steer: Option<&SteerPlan>,
        lbf16: bool,
        no_cache: bool,
        tapping: Tapping<'_>,
        beside: u64,
        live: &crate::live_report::LiveReporter,
    ) -> Result<Self> {
        let ended = Ended::default();
        Self::open_and_load_inner(
            model_dir,
            files,
            kernels_dir,
            h6_path,
            spec,
            max_ctx,
            with_block,
            drafter,
            for_calibrate,
            false,
            draft_scale,
            fp8_files,
            readout,
            steer,
            lbf16,
            no_cache,
            tapping,
            beside,
            live,
            &ended,
            #[cfg(feature = "rapid-family")]
            None,
        )
        .map_err(|e| ended.told(e.to_string()).into())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn open_and_load_inner(
        model_dir: &Path,
        files: &WeightFiles,
        kernels_dir: &Path,
        h6_path: &Path,
        spec: &ModelSpec,
        max_ctx: u32,
        with_block: bool,
        drafter: Drafter,
        for_calibrate: bool,
        retain_for_verify: bool,
        draft_scale: super::spec::DraftLogitScale,
        fp8_files: Option<&Fp8Files>,
        readout: Option<Readout>,
        steer: Option<&SteerPlan>,
        lbf16: bool,
        no_cache: bool,
        tapping: Tapping<'_>,
        beside: u64,
        live: &crate::live_report::LiveReporter,
        ended: &Ended,
        #[cfg(feature = "rapid-family")] rapid: Option<&crate::engine::rapid_family::Config>,
    ) -> Result<Self> {
        let with_draft = drafter.present();
        if with_draft && !with_block {
            return Err("the DFlash2 drafter needs the block verifier".into());
        }
        if tapping.plan.is_some() && tapping.profile.is_none() {
            return Err("Direct taps need a staged NIC profile".into());
        }
        let formats = Formats::of(spec);
        let fp8 = formats.fp8();
        if (fp8, formats.weights.is_lbf16()) != (fp8_files.is_some(), lbf16) {
            return Err("the load was planned for another weight format".into());
        }
        if lbf16 && for_calibrate {
            return Err("FP8 calibration requires BF16 dense weights, not LBF16".into());
        }
        let h6_bytes = load_h6(h6_path)?;
        let coeffs = Coefficients::verify(H6_VERSION, &h6_bytes)?;

        let mut texts = Texts::new();
        let mut slots = Slots::load_all(&mut texts, kernels_dir, formats)?;
        slots.head_scale = readout.as_ref().and_then(|r| r.scale);
        if slots.head_scale.is_some() != formats.head_fp8 {
            return Err("missing or unexpected FP8 target head".into());
        }
        let row_texts = Arc::new(RowPageTexts::load(kernels_dir)?);
        let select_texts = if with_draft {
            Some(SelectTexts::load(kernels_dir)?)
        } else {
            None
        };
        if fp8 || drafter.fp8() {
            slots.fp8 = Some(super::catalog::Fp8Slots::load_all(&mut texts, kernels_dir)?);
        }
        let steer_text = match steer {
            Some(_) => Some(SteerText::load(kernels_dir)?),
            None => None,
        };
        // Authenticate LBF16 kernel ELFs and verify every tile fits within its HBM slab escape
        // reserve BEFORE opening the card so missing kernels or over-budget checkpoints fail
        // closed without acquiring the device or writing stale cache files.
        let timing_only = direct_trace::skip()?.is_some();
        let packed = if lbf16 {
            live.set_phase("loading", "checking Muse Glimmer LBF16 weights");
            Some(Lbf16Source::open(kernels_dir, &files.model, model_dir, spec, no_cache)?)
        } else {
            None
        };

        // TODO(rusty-bends-overhaul): the arena is the tapped layout plus the
        // readers' workspace, and the layout is allocated first, in one piece.
        let retain = super::taps::retain_for(tapping.plan.as_ref(), tapping.capture)
            .or_else(|| retain_for_verify.then_some(super::layout::Retain::all(None)));
        let steer_layer = steer.map(|s| s.layer);
        let req_hbm = ModelLayout::required_hbm_bytes_for_ctx_steer(drafter, formats, retain, max_ctx, steer_layer);
        let tap_bytes = super::taps::workspace_bytes(tapping.plan.as_ref())?;
        let config = crate::engine::direct_owner::stock_config(req_hbm + tap_bytes + beside)?;
        let arcs = VerifiedArcs::default();
        let session = match (tapping.profile, tapping.lease) {
            (Some(root), Some(lease)) => {
                stock::open(root, config.hbm_bytes, &[stock::whole_arena(false)?], lease, &arcs)?
            }
            (Some(_), None) => return Err("a Direct NIC profile needs the owner's lease".into()),
            (None, _) => crate::engine::direct_hbm::on_its_card(DagSession::open_stock_sram(config)?)?,
        };
        let mut session = Held::new(session, ended);
        files.unchanged()?;
        if std::thread::available_parallelism().map_or(false, |n| n.get() >= 3) {
            let _ = session.set_completion_spin_limit(std::time::Duration::from_millis(10));
        }
        crate::engine::direct_trace::configure_sob_audit(&mut session)?;
        session.install_h6(&coeffs)?;
        if std::env::var_os("GAUDIUM_PAGES_BENCH").is_some() {
            // Scratch-only timing of attention building blocks: no weights are loaded.
            let run = crate::engine::direct_pages::bench::run(&mut session, kernels_dir);
            session.hand_over().close()?;
            run?;
            return Err("GAUDIUM_PAGES_BENCH finished: no model was loaded".into());
        }

        let hbm = session.alloc_hbm_aligned(req_hbm, 4096)?;
        let mut layout =
            ModelLayout::build_for_ctx_steer(hbm.address(), hbm.bytes(), drafter, formats, retain, max_ctx, steer_layer)?;
        // Save Tile A's HBM dense A-operands before repointing single-tile prefill into SRAM, so
        // two-tile paired prefill can give both tiles 20 MiB + 20 MiB = 40 MiB of SWA SRAM.
        let pf_a_hbm = layout.prefill;
        let fp8_a_hbm = layout.fp8.map(|f| f.prefill);
        // The shared SRAM pool (see `place_sram`).
        let sram = place_sram(&mut session, &mut layout)?;

        check_stop()?;
        // Zero K/V caches once via SRAM eDMA so unwritten trailing slots never hold NaN/Inf.
        zero_kv_cache(&mut session, sram, &layout)?;

        let windows = texts.windows()?;
        let mut stager = Stager::new(&windows);
        let bound = texts.stage(|text, k| stager.stage(&mut session, text, k))?;
        let row_kernels = row_texts.stage(&mut session)?.with_cache(layout.cache);
        let select_kernels = match select_texts.as_ref() {
            Some(st) => Some(st.stage(&mut session)?),
            None => None,
        };
        let steer_kernel = match steer_text.as_ref() {
            Some(st) => Some(st.stage(&mut session)?),
            None => None,
        };
        let steer_rt = match (steer, layout.steer) {
            (Some(plan), Some(st)) => Some(SteerRuntime::new(&mut session, hbm, plan.clone(), st.spans)?),
            _ => None,
        };
        let steer_bind = steer_kernel
            .as_ref()
            .zip(layout.steer.as_ref())
            .map(|(k, st)| (k, st.layer, &st.spans));

        // Defer tap binding until after drafter, vision tower and prefix programs are prepared so
        // optional observatory gather DAGs never take command pages from required load stages.
        // NIC core authentication already completed above during `stock::open`.
        let pending_taps = tapping.plan.map(|plan| (plan, arcs, with_block));

        let (t1_plan, readout_dag, block_plan, calib_dags, prefill_dags, prefill_pair_dags, draft_lm_kb) =
            if let Some(source) = packed.as_ref() {
                let (lbf16_ctx, draft_lm_kb) = source.upload(
                    Card { session: &mut session, buffers: &[hbm], lease: tapping.lease, live },
                    &layout, model_dir, spec, readout,
                )?;
                let logits = [layout.scratch.logits_out];
                let readout_dag = session.prepare_tiled_windows_reusing(&logits, |b| {
                    Ok(direct_trace::edges(b, build_readout_nodes(b, &bound, slots, &texts, &layout)?, &logits, &[], "readout")?)
                })?;
                let t1_plan = prepare_decode_plan_with(
                    &mut session, &bound, &row_kernels, slots, &texts, &layout, steer_bind, false, Some(&lbf16_ctx),
                )?;
                let fp_t1 = session.command_footprint();
                eprintln!(
                    "[mg-direct] T=1 LBF16 DAGs ready (kv_chunks={}, cmd_pages={}, free_pages={}, kernels={})",
                    layout.kv_chunks,
                    fp_t1.command_pages,
                    session.free_command_pages(),
                    fp_t1.kernel_windows,
                );
                let block_plan = if with_block {
                    Some(prepare_decode_plan_with(
                        &mut session, &bound, &row_kernels, slots, &texts, &layout, steer_bind, true, Some(&lbf16_ctx),
                    )?)
                } else {
                    None
                };
                let fp_blk = session.command_footprint();
                eprintln!(
                    "[mg-direct] block LBF16 DAGs ready (present={}, cmd_pages={}, free_pages={})",
                    block_plan.is_some(),
                    fp_blk.command_pages,
                    session.free_command_pages()
                );
                let prefill_dags = prepare_prefill_dags_with(
                    &mut session, &bound, &row_kernels, slots, &texts, &layout, steer_bind, Some(&lbf16_ctx),
                )?;
                let fp_pf = session.command_footprint();
                eprintln!(
                    "[mg-direct] prefill-512 LBF16 DAGs ready (cmd_pages={}, free_pages={})",
                    fp_pf.command_pages,
                    session.free_command_pages()
                );
                (t1_plan, readout_dag, block_plan, None, prefill_dags, None, draft_lm_kb)
            } else {
                live.set_phase("loading", "preparing Direct-SCAL programs");
                let logits = [layout.scratch.logits_out];
                let readout_dag = session.prepare_tiled_windows_reusing(&logits, |b| {
                    Ok(direct_trace::edges(b, build_readout_nodes(b, &bound, slots, &texts, &layout)?, &logits, &[], "readout")?)
                })?;
                for block in [false, true].into_iter().filter(|_| direct_trace::op_prof()) {
                    time_decode_ops(&mut session, &bound, &row_kernels, slots, &texts, &layout, block, sram.span())?;
                }
                let t1_plan = prepare_decode_plan(
                    &mut session, &bound, &row_kernels, slots, &texts, &layout, steer_bind, false,
                )?;
                let fp_t1 = session.command_footprint();
                eprintln!(
                    "[mg-direct] T=1 fused DAGs ready (kv_chunks={}, cmd_pages={}, free_pages={}, kernels={}, packed_windows={})",
                    layout.kv_chunks,
                    fp_t1.command_pages,
                    session.free_command_pages(),
                    fp_t1.kernel_windows,
                    windows.len()
                );
                let block_plan = if with_block {
                    Some(prepare_decode_plan(
                        &mut session, &bound, &row_kernels, slots, &texts, &layout, steer_bind, true,
                    )?)
                } else {
                    None
                };
                let calib_dags = if for_calibrate {
                    Some(prepare_calib_dags(&mut session, &bound, &row_kernels, slots, &texts, &layout)?)
                } else {
                    None
                };
                let fp_blk = session.command_footprint();
                eprintln!(
                    "[mg-direct] block fused DAGs ready (present={}, cmd_pages={}, free_pages={})",
                    block_plan.is_some(),
                    fp_blk.command_pages,
                    session.free_command_pages()
                );
                let prefill_dags = prepare_prefill_dags_with(
                    &mut session, &bound, &row_kernels, slots, &texts, &layout, steer_bind, None,
                )?;
                let fp_pf = session.command_footprint();
                eprintln!(
                    "[mg-direct] prefill-512 DAGs ready (cmd_pages={}, free_pages={})",
                    fp_pf.command_pages,
                    session.free_command_pages()
                );
                let prefill_pair_dags = if pf_pair_enabled() {
                    let pp = prepare_prefill_pair_dags(
                        &mut session,
                        &bound,
                        &row_kernels,
                        slots,
                        &texts,
                        &layout,
                        steer_bind,
                        sram.span(),
                        pf_a_hbm,
                        fp8_a_hbm,
                    )?;
                    let fp_pp = session.command_footprint();
                    eprintln!(
                        "[mg-direct] prefill-512 paired DAGs ready (cmd_pages={}, free_pages={})",
                        fp_pp.command_pages,
                        session.free_command_pages()
                    );
                    Some(pp)
                } else {
                    None
                };
                eprintln!("[mg-direct] uploading weights...");
                live.set_phase("loading", "uploading Muse Glimmer weights");

                let t_up = std::time::Instant::now();
                let draft_lm_kb = if !timing_only {
                    upload_all_weights(Card { session: &mut session, buffers: &[hbm], lease: tapping.lease, live }, &layout, &files.model, spec, fp8_files, readout)?
                } else if drafter.fp8() {
                    Some(6)
                } else {
                    None
                };
                if fp8 {
                    eprintln!(
                        "[mg-direct] FP8 dense weights quantised and uploaded in {:.1} s",
                        t_up.elapsed().as_secs_f64()
                    );
                }
                eprintln!("[mg-direct] weights uploaded");
                (t1_plan, readout_dag, block_plan, calib_dags, prefill_dags, prefill_pair_dags, draft_lm_kb)
            };

        let draft_dags = if with_draft {
            let sk = select_kernels.as_ref().ok_or("missing on-card selector kernels")?;
            let head = super::spec::DraftHead { scale: draft_scale, lm_kb: draft_lm_kb };
            if direct_trace::op_prof() {
                super::spec::time_draft_ops(&mut session, &bound, sk, slots, &texts, &layout, head, sram.span())?;
            }
            Some(super::spec::prepare_draft_dags(
                &mut session,
                &bound,
                sk,
                slots,
                &texts,
                &layout,
                head,
            )?)
        } else {
            None
        };
        let fp_all = session.command_footprint();
        eprintln!(
            "[mg-direct] all DAGs ready (cmd_pages={}, kernels={}, free_pages={})",
            fp_all.command_pages,
            fp_all.kernel_windows,
            session.free_command_pages()
        );

        let handles = row_kernels.handles();
        let prompt_plan = PromptPlan::new(PREFILL_ROWS as usize, layout.max_kv_tokens() as usize, prefill_pair_dags.is_some(), Tail::Smaller);
        let mut model = Self {
            prompt_plan,
            session: session.hand_over(),
            hbm,
            layout,
            t1_plan,
            readout_dag,
            block_plan,
            calib_dags,
            prefill_dags,
            prefill_pair_dags,
            draft_dags,
            taps: None,
            pending_taps,
            later: Some((row_texts.clone(), handles, slots)),
            steer: steer_rt,
            relay: None,
            picked: [0; 2],
        };
        if let Some(v) = std::env::var_os("GAUDIUM_MG_PF_PROF") {
            let bases = crate::engine::direct_trace::bases(&v.to_string_lossy());
            model.profile_prefill(&bases)?;
        }
        if timing_only {
            model.close()?;
            return Err("GAUDIUM_DIRECT_SKIP timing run finished: no weights were loaded".into());
        }
        #[cfg(feature = "rapid-family")]
        if let Some(c) = rapid {
            // The binder borrows its authenticated texts. Keep them in this load frame while Rapid runs.
            let lease = tapping.lease.expect("Rapid supplied the active owner lease");
            use crate::engine::rapid_family;
            let pairs = model.prefill_pair_dags.is_some();
            // TODO(rusty-bends-overhaul): a generation reset invalidates every program, so replace all handles before replay.
            if model.block_plan.is_some() || model.calib_dags.is_some() || model.draft_dags.is_some()
                || model.steer.is_some() || model.taps.is_some() || model.pending_taps.is_some() {
                c.closing("error");
                let close = model.close().map_err(|e| e.to_string());
                return Err(rapid_family::finish(Err("Rapid requires an isolated Muse text load".into()), close).unwrap_err().into());
            }
            model = super::rapid::screen(c, model, lease, sram, |m, decode| {
                // Rebuild from the same authenticated kernels and tensor addresses. A partial
                // attempt is reclaimed by the next generation reset before the closing control.
                let logits = [m.layout.scratch.logits_out];
                m.readout_dag = m.session.prepare_tiled_windows_reusing(&logits, |b| {
                    Ok(direct_trace::edges(b, build_readout_nodes(b, &bound, slots, &texts, &m.layout)?, &logits, &[], "readout")?)
                })?;
                let mut step = || prepare_decode_plan(
                    &mut m.session, &bound, &row_kernels, slots, &texts, &m.layout, None, false,
                );
                m.t1_plan = if decode { step()? } else { rapid_family::native(step)? };
                let mut prompt = || prepare_prefill_dags_with(
                    &mut m.session, &bound, &row_kernels, slots, &texts, &m.layout, None, None,
                );
                m.prefill_dags = if decode { rapid_family::native(prompt)? } else { prompt()? };
                if pairs {
                    let mut pair = || prepare_prefill_pair_dags(
                        &mut m.session, &bound, &row_kernels, slots, &texts, &m.layout,
                        None, sram.span(), pf_a_hbm, fp8_a_hbm,
                    );
                    m.prefill_pair_dags = Some(if !decode && rapid_family::rows() > PREFILL_ROWS as usize {
                        pair()?
                    } else { rapid_family::native(pair)? });
                }
                Ok(())
            })?;
        }
        Ok(model)
    }

    /// Binds deferred Direct taps after vision tower, drafter and prefix programs are ready.
    pub(super) fn bind_taps(&mut self, model_dir: &Path, lease: Option<&Lease>) -> Result<()> {
        if let Some((plan, arcs, with_block)) = self.pending_taps.take() {
            if let Some(lease) = lease {
                lease.before_program()?;
            }
            self.taps = Some(super::taps::bind(
                plan,
                &self.layout,
                self.hbm,
                &mut self.session,
                &arcs,
                with_block,
                model_dir,
            )?);
        }
        Ok(())
    }

    /// Prepares programs that read the chunks past [`INPLACE_CHUNKS`] in place for the decode steps, as many as the
    /// command pages everything else of the load has left hold: first the quads, from the shortest context up, since
    /// one saves every longer step its four copies; then the chunks that a step reads behind its last quad.
    // TODO(rusty-bends-overhaul): called behind everything else a load prepares, so it takes no page anything needs,
    // and a want of pages never fails a load.
    pub(super) fn fill_in_place(&mut self, before: impl Fn() -> std::result::Result<(), String>) -> Result<()> {
        let Some((texts, handles, slots)) = self.later.take() else { return Ok(()) };
        let chunks = self.layout.kv_chunks as usize;
        if chunks <= INPLACE_CHUNKS {
            return Ok(());
        }
        let rk = texts.staged(handles)?.with_cache(self.layout.cache);
        let (session, layout) = (&mut self.session, &self.layout);
        let mut plans: Vec<_> = self.block_plan.iter_mut().map(|p| (true, p)).chain([(false, &mut self.t1_plan)]).collect();
        let (from, spare) = (session.free_command_pages(), direct_trace::mark_pages());
        let first = INPLACE_CHUNKS / DECODE_QUAD_CHUNKS;
        let quads = (first..chunks / DECODE_QUAD_CHUNKS).map(ChunkRun::Quad);
        let mut had = [0; 2];
        for (kind, runs) in [quads.collect::<Vec<_>>(), (INPLACE_CHUNKS..chunks).map(ChunkRun::Single).collect()].into_iter().enumerate() {
            // (what the last ones of the kind took, which spares a try that cannot end well)
            let mut took = 0;
            'kind: for run in runs {
                for (block, plan) in &mut plans {
                    if matches!(run, ChunkRun::Single(c) if !alone(c, plan.quad_chunks.first().map_or(0, Vec::len))) {
                        continue;
                    }
                    check_stop()?;
                    before()?;
                    let free = session.free_command_pages();
                    if free < took + spare {
                        break 'kind;
                    }
                    match plan.add_in_place(session, &rk, &StepViews::one(*block, slots, layout), run) {
                        Ok(()) => took = free - session.free_command_pages(),
                        Err(e) if short_of_pages(&format!("({free} pages available): {e}")) => break 'kind,
                        Err(e) => return Err(e),
                    }
                }
                had[kind] += 1;
            }
        }
        let free = session.free_command_pages();
        eprintln!(
            "[mg-direct] decode reads {} of {chunks} chunks in place by fours and {} more by themselves ({} command pages, {free} free)",
            DECODE_QUAD_CHUNKS * (first + had[0]), had[1], from.saturating_sub(free)
        );
        Ok(())
    }

    /// A request starts: `tap` receives its readouts, if it asked for any.
    pub(super) fn tap_begin(&mut self, tap: Option<InsightTap>, prompt: usize) -> Result<()> {
        if let Some(taps) = &mut self.taps {
            taps.begin(0, tap, Default::default())?;
            taps.run(prompt);
        }
        Ok(())
    }

    /// The prompt is in the cache and its first reply token is chosen.
    pub(super) fn tap_prefilled(&mut self, prompt: usize) {
        if let Some(taps) = &mut self.taps {
            taps.prefilled(prompt, 0);
        }
    }

    /// The step hook: the `width`-row program at `pos` has drained and its
    /// first `rows` rows are final. Call before the next program. The rows
    /// are copied to the readers here; their readouts are published while
    /// the next decode program runs ([`Self::run_beside`]) or when the
    /// request ends.
    pub(super) fn tap_step(&mut self, pos: u32, width: u32, rows: usize) -> Result<()> {
        if let Some(taps) = &mut self.taps {
            let step = Step {
                lane: 0,
                pos: pos as usize,
                width,
                committed: rows,
                odd: false,
            };
            taps.step(&mut self.session, step)?;
        }
        Ok(())
    }

    /// The request ended, however it ended.
    pub(super) fn tap_end(&mut self) -> Result<()> {
        match &mut self.taps {
            Some(taps) => Ok(taps.end()?),
            None => Ok(()),
        }
    }

    pub(super) fn steer_begin(&mut self, dose: f32, has_media: bool) -> Result<()> {
        if let Some(st) = &mut self.steer {
            st.begin_request(&mut self.session, 0, dose, has_media)?;
        }
        Ok(())
    }

    /// Update the live manual dose before the next drained launch. Returns `true` if the dose
    /// changed mid-reply (so prefix-cache state written during this request must not be reused).
    pub(super) fn steer_update(&mut self, dose: f32) -> Result<bool> {
        match &mut self.steer {
            Some(st) => Ok(st.update_dose(&mut self.session, 0, dose)?),
            None => Ok(false),
        }
    }

    pub(super) fn steer_is_dirty(&self) -> bool {
        self.steer.as_ref().is_some_and(|s| s.is_dirty(0))
    }

    pub(super) fn steer_current_dose(&self) -> f32 {
        self.steer.as_ref().map_or(0.0, |s| s.current_dose(0))
    }

    /// Evaluates the `Mode::Auto` prompt-boundary verdict on one unsteered BF16 residual row
    /// (`src`: 0 = prefill A `pf_out`, 1 = prefill B `pf_b_out`, 2 = block `block_raw`, 3 = `t1_raw`).
    /// If armed with a non-zero dose, writes `verdict.dose` into lane 0's dose cell and returns
    /// `(verdict, fixed_dose_mark)`.
    pub(super) fn steer_eval_auto(
        &mut self,
        reading: Option<usize>,
        src: u8,
        row_in_src: usize,
    ) -> Result<(direct_steer::AutoVerdict, Option<crate::engine::shared::prefix_cache::ImageId>)> {
        let st = self.layout.steer.ok_or("Muse Glimmer steering layout missing")?;
        let row_bytes = u64::from(HIDDEN) * 2;
        let base_span = match src {
            0 => self.layout.prefill.steer.ok_or("Muse Glimmer prefill A steer buffer missing")?.1,
            1 => self.layout.prefill_b.steer.ok_or("Muse Glimmer prefill B steer buffer missing")?.1,
            2 => st.block_raw,
            3 => st.t1_raw,
            _ => return Err("invalid Muse Glimmer auto steer source".into()),
        };
        let off = self.layout.offset(base_span) + (row_in_src as u64) * row_bytes;
        let raw = self.session.download_range(self.hbm, off, row_bytes)?;
        let rt = self.steer.as_mut().ok_or("Muse Glimmer steering runtime missing")?;
        Ok(rt.eval_auto_verdict(&mut self.session, 0, reading, &raw)?)
    }

    /// When `GAUDIUM_STEER_VERIFY=1`, read back the unsteered input and steered output at the
    /// steering layer after a drained step and check every BF16 element against host arithmetic.
    pub(super) fn verify_steer_step(&mut self, rows: usize, block: bool) -> Result<()> {
        let (Some(rt), Some(st)) = (&self.steer, self.layout.steer) else {
            return Ok(());
        };
        if !rt.verify_enabled() {
            return Ok(());
        }
        let (raw_span, out_span) = if block { (st.block_raw, st.block_out) } else { (st.t1_raw, st.t1_out) };
        let dose = rt.current_dose(0);
        let dir = &rt.plan.steering.patch.layers[rt.plan.steering.patch.trigger].dir.direction;
        let bytes = rows as u64 * u64::from(HIDDEN) * 2;
        let raw = self.session.download_range(self.hbm, self.layout.offset(raw_span), bytes)?;
        let out = self.session.download_range(self.hbm, self.layout.offset(out_span), bytes)?;
        let doses = vec![dose; rows];
        direct_steer::verify_rows_exact("mg-direct", &raw, &out, HIDDEN as usize, dir, &doses)?;
        crate::log_behind!("[mg-direct] STEER VERIFY OK layer={} rows={rows} dose={dose:.4} (0 mismatches)", st.layer);
        Ok(())
    }

    /// Run a decode program. The previous step's readouts are published
    /// meanwhile: their readers work on copies, so the program may write the
    /// tapped planes. `what` names the submission in a marked step profile.
    fn run_beside(
        taps: Option<&mut Taps>,
        session: &mut DagSession,
        seq: &[&PreparedDag],
        what: &str,
    ) -> Result<()> {
        match taps {
            Some(taps) => taps.beside(|| direct_trace::run_marked(session, seq, true, what))??,
            None => direct_trace::run_marked(session, seq, true, what)?,
        }
        Ok(())
    }

    fn tap_rewrite(&self) {
        if let Some(taps) = &self.taps {
            taps.rewrite();
        }
    }

    /// Upload what the programs of a block read from the host: its tokens, the position of its first row, and where its rows stand
    /// and what they see.
    // TODO(rusty-bends-overhaul): the three spans lie one behind the other with nothing between them but the padding of their lines.
    fn put_block(&mut self, block: &BlockRows, base: u32) -> Result<()> {
        let sc = &self.layout.block;
        let (tokens, table) = (block.tokens.map(|t| (t as i32).to_le_bytes()), block.table());
        let mut raw = Vec::with_capacity(3 * CACHE_LINE as usize);
        for (span, bytes) in [(sc.tok_ids, tokens.as_flattened()), (sc.cursor, &(base as i32).to_le_bytes()), (sc.rows, &table)] {
            let at = span.address().checked_sub(sc.tok_ids.address()).filter(|&at| at >= raw.len() as u64 && at < raw.len() as u64 + CACHE_LINE);
            raw.resize(at.ok_or("a block's inputs lie apart")? as usize, 0);
            raw.extend_from_slice(bytes);
        }
        Ok(self.session.upload_range(self.hbm, self.layout.offset(sc.tok_ids), &raw)?)
    }

    pub(super) fn block_pass(&mut self, block: &BlockRows, base: u32, readout: bool) -> Result<()> {
        self.block_pass_embed(block, base, readout, &[])
    }

    pub(super) fn block_pass_embed(
        &mut self,
        block: &BlockRows,
        base: u32,
        readout: bool,
        embeds: &[(u32, &[u16])],
    ) -> Result<()> {
        let end = verifier_end(base, self.layout.max_kv_tokens())?;
        self.tap_rewrite();
        self.put_block(block, base)?;
        let sc = &self.layout.block;
        let plan = self
            .block_plan
            .as_ref()
            .ok_or("block DAGs not prepared (spec mode off)")?;
        if !embeds.is_empty() {
            direct_trace::run_drained(&mut self.session, &[&plan.embed])?;
            upload_rows(&mut self.session, self.hbm, self.layout.offset(sc.res_a), ROWS, embeds)?;
        }
        let mut seq = Vec::with_capacity(160);
        plan.append(end, embeds.is_empty(), readout, &self.prefill_dags.pf_edma_stage, &mut seq);
        Self::run_beside(self.taps.as_mut(), &mut self.session, &seq, "block pass")
    }

    /// FP8 calibration pass (BF16 weights): one 16-row block forward over `tokens` at `base`,
    /// layer by layer, folding the first `valid` rows of every layer's four MME A operands
    /// (attention input, gated attention output, MLP input, SwiGLU output) into `cal`.
    pub(super) fn block_pass_calibrate(
        &mut self,
        tokens: &[u32; ROWS as usize],
        base: u32,
        valid: usize,
        embeds: &[(u32, &[u16])],
        spec: &ModelSpec,
        cal: &Calibration,
    ) -> Result<()> {
        if self.layout.fp8.is_some() {
            return Err("FP8 calibration measures the BF16 weights".into());
        }
        let end = verifier_end(base, self.layout.max_kv_tokens())?;
        self.put_block(&BlockRows::chain(*tokens), base)?;
        let sc = self.layout.block.clone();
        let plan = self.block_plan.as_ref().ok_or("block DAGs not prepared")?;
        self.session.run_sequence(&[&plan.embed])?;
        upload_rows(&mut self.session, self.hbm, self.layout.offset(sc.res_a), ROWS, embeds)?;
        let calib = self.calib_dags.as_ref().ok_or("calibration DAGs not prepared")?;
        let valid = valid.min(ROWS as usize);
        // The layer's GEMM inputs, in `LAYER_SITES` order.
        let sites = [sc.nrm_a, sc.ao_flat, sc.nrm_b, sc.mlp_act];
        for (l, layer) in calib.layers.iter().enumerate() {
            let mut seq = Vec::with_capacity(16);
            match layer {
                CalibLayer::Swa(dag) => seq.push(dag),
                CalibLayer::Full { group, pre, post } => {
                    seq.push(pre);
                    plan.append_full_layer(*group, end, &self.prefill_dags.pf_edma_stage, &mut seq);
                    seq.push(post);
                }
            }
            self.session.run_sequence(&seq)?;
            self.session.audit_sobs()?;
            let sites = site_widths(spec, l).into_iter().zip(sites).map(|((site, width), span)| {
                if span.bytes() != width * u64::from(ROWS) * 2 {
                    return Err(format!("calibration site {site} is not {width} features wide"));
                }
                Ok(Site { name: format!("L{l}_{site}"), width, span })
            });
            cal.fold(&mut self.session, self.hbm, &sites.collect::<std::result::Result<Vec<_>, _>>()?, valid)?;
        }
        Ok(())
    }

    pub(super) fn has_prefill_pair(&self) -> bool {
        self.prefill_pair_dags.is_some()
    }

    /// Two consecutive 512-row prompt tiles (`base` and `base + 512`), overlapped on MME/TPC.
    pub(super) fn prefill_pair_512(
        &mut self,
        tokens_a: &[u32; PREFILL_ROWS as usize],
        tokens_b: &[u32; PREFILL_ROWS as usize],
        base: u32,
    ) -> Result<()> {
        let mut taps = self.taps.take();
        let ran = self.prefill_pair_beside(taps.as_mut(), tokens_a, tokens_b, base);
        self.taps = taps;
        ran
    }

    fn prefill_pair_beside(
        &mut self,
        taps: Option<&mut Taps>,
        tokens_a: &[u32; PREFILL_ROWS as usize],
        tokens_b: &[u32; PREFILL_ROWS as usize],
        base: u32,
    ) -> Result<()> {
        let reader = match taps {
            Some(t) => t.previous(&mut self.session, 0, u64::from(base))?,
            None => None,
        };
        let Some(read) = reader else {
            return self.prefill_pair_tiles(tokens_a, tokens_b, base, None);
        };
        crate::threads::scope_result(|scope| {
            let read = scope.spawn(read);
            let ran = self.prefill_pair_tiles(tokens_a, tokens_b, base, None);
            let read = crate::threads::wait(read)
                .unwrap_or_else(|_| Err("the tap key reader panicked".into()));
            ran.and_then(|()| Ok(read?))
        })
    }

    /// `turn`: around its stages, for a pair that several cards read in turn.
    pub(super) fn prefill_pair_tiles(
        &mut self,
        tokens_a: &[u32; PREFILL_ROWS as usize],
        tokens_b: &[u32; PREFILL_ROWS as usize],
        base: u32,
        turn: Option<&mut Turn<'_>>,
    ) -> Result<()> {
        let pair = self
            .prefill_pair_dags
            .as_ref()
            .ok_or("paired prefill DAGs not prepared")?;
        let pf_a = &self.layout.prefill;
        let pf_b = &self.layout.prefill_b;
        let mut ids_a = [0u8; PREFILL_ROWS as usize * 4];
        let mut ids_b = [0u8; PREFILL_ROWS as usize * 4];
        for (i, (&ta, &tb)) in tokens_a.iter().zip(tokens_b).enumerate() {
            ids_a[i * 4..(i + 1) * 4].copy_from_slice(&(ta as i32).to_le_bytes());
            ids_b[i * 4..(i + 1) * 4].copy_from_slice(&(tb as i32).to_le_bytes());
        }
        self.session
            .upload_range(self.hbm, self.layout.offset(pf_a.tok_ids), &ids_a)?;
        self.session
            .upload_range(self.hbm, self.layout.offset(pf_b.tok_ids), &ids_b)?;
        self.session.upload_range(
            self.hbm,
            self.layout.offset(pf_a.cursors[0]),
            &(base as i32).to_le_bytes(),
        )?;
        self.session.upload_range(
            self.hbm,
            self.layout.offset(pf_b.cursors[0]),
            &((base + PREFILL_ROWS) as i32).to_le_bytes(),
        )?;
        let (programs, ends) = pf_pair_programs(&self.prefill_dags, pair, base);
        let dags: Vec<&PreparedDag> = programs.into_iter().map(|(_, dag)| dag).collect();
        let Some(turn) = turn else {
            return direct_trace::run_tile(&mut self.session, &dags);
        };
        let areas = [self.hbm];
        for stages in turn.runs() {
            turn.before_run(&mut Hands { session: &mut self.session, areas: &areas }, &stages)?;
            let from = stages.start.checked_sub(1).map_or(0, |last| ends[last]);
            direct_trace::run_tile(&mut self.session, &dags[from..ends[stages.end - 1]])?;
            turn.behind_run(&mut Hands { session: &mut self.session, areas: &areas }, &stages)?;
        }
        Ok(())
    }

    /// One prompt tile at `base`. The rows below `base` are final, so the
    /// taps' reader summarises their completed key chunks while this tile
    /// writes the disjoint suffix.
    pub(super) fn prefill_chunk_256(
        &mut self,
        tokens: &[u32; PREFILL_ROWS as usize],
        base: u32,
        embeds: &[(u32, &[u16])],
    ) -> Result<()> {
        let mut taps = self.taps.take();
        let ran = self.prefill_beside(taps.as_mut(), tokens, base, embeds);
        self.taps = taps;
        ran
    }

    fn prefill_beside(
        &mut self,
        taps: Option<&mut Taps>,
        tokens: &[u32; PREFILL_ROWS as usize],
        base: u32,
        embeds: &[(u32, &[u16])],
    ) -> Result<()> {
        let reader = match taps {
            Some(t) => t.previous(&mut self.session, 0, u64::from(base))?,
            None => None,
        };
        let Some(read) = reader else {
            return self.prefill_tile(tokens, base, embeds);
        };
        crate::threads::scope_result(|scope| {
            let read = scope.spawn(read);
            let ran = self.prefill_tile(tokens, base, embeds);
            let read = crate::threads::wait(read)
                .unwrap_or_else(|_| Err("the tap key reader panicked".into()));
            ran.and_then(|()| Ok(read?))
        })
    }

    fn prefill_tile(
        &mut self,
        tokens: &[u32; PREFILL_ROWS as usize],
        base: u32,
        embeds: &[(u32, &[u16])],
    ) -> Result<()> {
        run_prefill_tile(&mut self.session, self.hbm, &self.layout, &self.prefill_dags, tokens, base, embeds)
    }

    /// Time breakdown of single prefill tiles at the given bases (`GAUDIUM_MG_PF_PROF`).
    /// Runs before any request: every tile executes on whatever the caches hold, which does
    /// not change the timing, and a prompt overwrites the rows it leaves behind.
    pub(super) fn profile_prefill(&mut self, bases: &[u32]) -> Result<()> {
        let tokens = [1u32; PREFILL_ROWS as usize];
        let max_kv = self.layout.max_kv_tokens();
        for &base in bases {
            if !base.is_multiple_of(PREFILL_ROWS) || base > max_kv - PREFILL_ROWS {
                return Err(format!("prefill profile base {base} is not a tile start").into());
            }
            let mut wall = Vec::new();
            for _ in 0..5 {
                let t = std::time::Instant::now();
                self.prefill_chunk_256(&tokens, base, &[])?;
                wall.push(t.elapsed().as_secs_f64() * 1e3);
            }
            wall.sort_by(f64::total_cmp);
            let programs = pf_programs(&self.prefill_dags, base);
            eprintln!(
                "[mg-pf-prof] base={base} programs={} tile_ms median={:.2} min={:.2}",
                programs.len(),
                wall[wall.len() / 2],
                wall[0]
            );
            profile_programs(&mut self.session, &format!("base={base}"), &programs);
            if self.prefill_pair_dags.is_some() && base + 2 * PREFILL_ROWS <= max_kv {
                let mut pair_wall = Vec::new();
                for _ in 0..5 {
                    let t = std::time::Instant::now();
                    self.prefill_pair_512(&tokens, &tokens, base)?;
                    pair_wall.push(t.elapsed().as_secs_f64() * 1e3);
                }
                pair_wall.sort_by(f64::total_cmp);
                let pair = self.prefill_pair_dags.as_ref().unwrap();
                let (programs, _) = pf_pair_programs(&self.prefill_dags, pair, base);
                eprintln!(
                    "[mg-pf-prof] pair base={base} programs={} pair_ms median={:.2} (per_tile={:.2}, min_per_tile={:.2})",
                    programs.len(),
                    pair_wall[pair_wall.len() / 2],
                    pair_wall[pair_wall.len() / 2] * 0.5,
                    pair_wall[0] * 0.5,
                );
                profile_programs(&mut self.session, &format!("pair base={base}"), &programs);
            }
            self.profile_decode(base)?;
        }
        Ok(())
    }

    /// The same for the steps at position `base`: one row, and the block of a drafted step.
    fn profile_decode(&mut self, base: u32) -> Result<()> {
        for block in [false, true] {
            if block && self.block_plan.is_none() {
                continue;
            }
            let (rows, what) = if block { (ROWS, "block") } else { (1, "row") };
            let mut wall = Vec::new();
            for _ in 0..9 {
                let t = std::time::Instant::now();
                if block { self.block_pass(&BlockRows::chain([1; ROWS as usize]), base, true)? } else { self.step_token(1, base, true)? }
                wall.push(t.elapsed().as_secs_f64() * 1e3);
            }
            wall.sort_by(f64::total_cmp);
            let plan = if block { self.block_plan.as_ref().ok_or("block DAGs not prepared")? } else { &self.t1_plan };
            let mut seq = Vec::with_capacity(64);
            plan.append(base + rows, true, true, &self.prefill_dags.pf_edma_stage, &mut seq);
            let kind = |dag: &PreparedDag| match () {
                () if std::ptr::eq(dag, &plan.embed) => "embed",
                () if std::ptr::eq(dag, &plan.tail_readout) => "tail",
                () if plan.groups[0].iter().any(|d| std::ptr::eq(dag, d)) => "first layers",
                () if plan.groups.iter().flat_map(|g| g.iter()).any(|d| std::ptr::eq(dag, d)) => "layers",
                () => "pages",
            };
            let programs: Vec<(&str, &PreparedDag)> = seq.into_iter().map(|dag| (kind(dag), dag)).collect();
            eprintln!(
                "[mg-pf-prof] {what} base={base} programs={} step_ms median={:.2} min={:.2}",
                programs.len(),
                wall[wall.len() / 2],
                wall[0]
            );
            profile_programs(&mut self.session, &format!("{what} base={base}"), &programs);
        }
        if self.draft_dags.is_some() {
            super::spec::draft_block(self, &super::spec::DraftHost, (1, base), &[], true, None)?;
        }
        if let Some(d) = &self.draft_dags {
            profile_programs(&mut self.session, &format!("drafter base={base}"), &[("context", &d.ctx_whole), ("block", &d.draft_whole)]);
        }
        Ok(())
    }

    pub(super) fn prefill_readout_row(&mut self, row: usize, pick: &super::sample::Choice, pos: u32) -> Result<u32> {
        self.prefill_readout_row_from(self.layout.prefill.final_residual(), row, pick, pos)
    }

    pub(super) fn prefill_readout_row_b(&mut self, row: usize, pick: &super::sample::Choice, pos: u32) -> Result<u32> {
        self.prefill_readout_row_from(self.layout.prefill_b.final_residual(), row, pick, pos)
    }

    fn prefill_readout_row_from(
        &mut self,
        final_res: Span,
        row: usize,
        pick: &super::sample::Choice,
        pos: u32,
    ) -> Result<u32> {
        self.session.audit_sobs()?;
        let row_bytes = (HIDDEN as usize * 2) as u64;
        let src_off = self.layout.offset(final_res) + row as u64 * row_bytes;
        let hidden = self.session.download_range(self.hbm, src_off, row_bytes)?;
        let dst_off = self.layout.offset(self.layout.scratch.final_residual());
        self.tap_rewrite();
        self.session.upload_range(self.hbm, dst_off, &hidden)?;
        direct_trace::run_drained(&mut self.session, &[&self.readout_dag])?;
        self.pick_logits(pick, pos)
    }

    /// The token after the row of the last one-row step or prompt readout, whose input stands at `pos`.
    pub(super) fn pick_logits(&mut self, pick: &super::sample::Choice, pos: u32) -> Result<u32> {
        let sc = &self.layout.scratch;
        let (rows, list) = (sc.logits_out, sc.list);
        let list = self.read_lists(list, pick)?;
        self.pick_row(rows, 0, list.as_deref(), pick, pos)
    }

    /// The lists of the last block's rows, for a request that picks from them: [`Self::block_token`] takes them.
    pub(super) fn block_lists(&mut self, pick: &super::sample::Choice) -> Result<Option<Vec<u8>>> {
        self.read_lists(self.layout.block.lists, pick)
    }

    /// The token after row `row` of the last block, whose input stands at `pos`.
    pub(super) fn block_token(&mut self, pick: &super::sample::Choice, lists: Option<&[u8]>, row: usize, pos: u32) -> Result<u32> {
        let list = lists.map(|l| direct_row_list::of_row(l, row)).transpose()?;
        self.pick_row(self.layout.block.logits_out, row, list, pick, pos)
    }

    /// The lists of the best scores of a pass's rows, for a request that picks from them.
    fn read_lists(&mut self, lists: Span, pick: &super::sample::Choice) -> Result<Option<Vec<u8>>> {
        self.session.audit_sobs()?;
        if !pick.lists() {
            return Ok(None);
        }
        Ok(Some(self.session.download_range(self.hbm, self.layout.offset(lists), lists.bytes())?))
    }

    /// The token after row `row` of `rows`, whose input stands at `pos`: from the row's list, or from the row itself where
    /// the list does not decide it.
    // TODO(rusty-bends-overhaul): stride over whole padded rows, but only expose the vocabulary to the target sampler. A
    // list and the row read in its place are the same row of the same pass.
    fn pick_row(&mut self, rows: Span, row: usize, list: Option<&[u8]>, pick: &super::sample::Choice, pos: u32) -> Result<u32> {
        if let Some(id) = list.map(|l| pick.listed(l, pos)).transpose()?.flatten() {
            self.picked[0] += 1;
            return Ok(id);
        }
        let whole = u64::from(VOCAB_PAD) * 2;
        let at = rows.subspan(row as u64 * whole, VOCAB as u64 * 2)?;
        let raw = self.session.download_range(self.hbm, self.layout.offset(at), at.bytes())?;
        self.picked[1] += 1;
        pick.draw(&raw, pos)
    }

    pub(super) fn step_token(&mut self, token_id: u32, pos: u32, need_logits: bool) -> Result<()> {
        self.step_token_embed(token_id, pos, need_logits, None)
    }

    pub(super) fn step_token_embed(
        &mut self,
        token_id: u32,
        pos: u32,
        need_logits: bool,
        embed: Option<&[u16]>,
    ) -> Result<()> {
        let end = pos.checked_add(1).filter(|&e| e <= self.layout.max_kv_tokens())
            .ok_or("one-row step exceeds target context")?;
        self.tap_rewrite();
        let sc = &self.layout.scratch;
        self.session.upload_range(
            self.hbm,
            self.layout.offset(sc.tok_id),
            &(token_id as i32).to_le_bytes(),
        )?;
        self.session.upload_range(
            self.hbm,
            self.layout.offset(sc.cursor),
            &(pos as i32).to_le_bytes(),
        )?;
        if let Some(row) = embed {
            if row.len() != HIDDEN as usize {
                return Err("vision embedding row does not match the hidden size".into());
            }
            direct_trace::run_drained(&mut self.session, &[&self.t1_plan.embed])?;
            let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.session
                .upload_range(self.hbm, self.layout.offset(sc.res_a), &bytes)?;
        }
        let mut seq: Vec<&PreparedDag> = Vec::with_capacity(160);
        self.t1_plan.append(end, embed.is_none(), need_logits, &self.prefill_dags.pf_edma_stage, &mut seq);
        Self::run_beside(self.taps.as_mut(), &mut self.session, &seq, "one-row step")
    }

    pub(super) fn read_layer_output_bf16(&mut self, layer: usize) -> Result<Vec<u8>> {
        self.session.audit_sobs()?;
        let span = self
            .layout
            .scratch
            .kept
            .and_then(|k| k.output(layer))
            .ok_or_else(|| format!("layer {layer} output was not retained"))?;
        Ok(self
            .session
            .download_range(self.hbm, self.layout.offset(span), span.bytes())?)
    }

    pub(super) fn read_logits_f32(&mut self) -> Result<Vec<f32>> {
        self.session.audit_sobs()?;
        let sc = &self.layout.scratch;
        let bytes = self.session.download_range(
            self.hbm,
            self.layout.offset(sc.logits_out),
            (VOCAB * 2) as u64,
        )?;
        let mut out = Vec::with_capacity(VOCAB);
        for pair in bytes.chunks_exact(2) {
            out.push(bf16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]])));
        }
        Ok(out)
    }

    /// The T=1 readout row as BF16 words.
    pub(super) fn read_logits_u16(&mut self) -> Result<Vec<u16>> {
        self.session.audit_sobs()?;
        let bytes = self.session.download_range(
            self.hbm,
            self.layout.offset(self.layout.scratch.logits_out),
            (VOCAB * 2) as u64,
        )?;
        Ok(bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect())
    }

    /// Releases every program and drains and closes the session, also behind a step that failed.
    pub(super) fn close(self) -> Result<()> {
        self.close_with([])
    }

    /// [`Self::close`], which also releases the programs `beside` those of this model.
    pub(super) fn close_with(self, beside: impl IntoIterator<Item = PreparedDag>) -> Result<()> {
        // Every reader settles before a program or the session is released.
        let taps = self.taps.map_or(Ok(()), |t| t.close(None));
        let drafts = self.draft_dags.into_iter().flat_map(|d| [d.ctx_whole, d.pf_ctx_whole, d.pf_ctx_whole_b, d.draft_whole]);
        let programs = self
            .t1_plan
            .all()
            .chain([self.readout_dag])
            .chain(self.block_plan.into_iter().flat_map(DecodePlan::all))
            .chain(self.calib_dags.into_iter().flat_map(CalibDags::all))
            .chain(self.prefill_dags.all())
            .chain(self.prefill_pair_dags.into_iter().flat_map(PrefillPairDags::all))
            .chain(drafts)
            .chain(beside);
        release_and_close([taps], self.session, programs, DagSession::release, DagSession::close)
    }
}

#[cfg(test)]
mod exact_tests {
    use super::*;
    use super::super::MAX_CHUNKS;

    #[cfg(feature = "rapid-family")]
    #[test]
    fn rapid_control_binds_serving_prompt_and_decode_pages() -> Result<()> {
        use crate::engine::rapid_family;
        use super::super::layout::WeightMode;
        let mut texts = Texts::new();
        texts.unread = true;
        let slots = Slots::load_all(&mut texts, Path::new(""), false)?;
        let l = ModelLayout::build_for_ctx(0x1001_6000_8000_0000, 96 << 30, Drafter::Absent, WeightMode::Bf16, None, 8192)?;
        for (rows, prefix) in [(512, 0), (1, 4096)] {
            let pages = MG_GRID.group_pages((rows + prefix) as u32, 0);
            let (t, input, out, name, reuse) = if rows > 1 {
                let v = PfTileView::single(slots, &l, 0);
                (PREFILL_ROWS, v.pf.nrm_a, v.pf.q_buf, "pf_group_pre[0]", pf_scratch_reuse(&l))
            } else {
                let step = StepViews::one(false, slots, &l);
                let v = &step.all.0;
                assert_eq!(v.s_rmsnorm, slots.rmsnorm_layer);
                (v.t, v.nrm_a, v.q_buf, "decode_group(t=1,g=0)", step.reuse())
            };
            assert!(!reuse.is_empty());
            let native = Dense::proj(false, t, HIDDEN, Q_DIM).products([input, l.layers[0].q_proj, out])?;
            let nodes: Vec<_> = native.into_iter().map(|op| Node { op, after: vec![] }).collect();
            assert!(!nodes.is_empty());
            let ptr = nodes.as_ptr();
            rapid_family::control(rows, prefix, || -> Result<()> {
                let visible = super::super::rapid::visible;
                let nodes = rapid_family::issue_if(nodes, |r, p| visible(name, r, p))?;
                assert_eq!(rapid_family::checkpoint(), 1);
                assert_eq!(ptr, nodes.as_ptr());
                assert!(if rows > 1 {
                    visible(&format!("pf_pages(l=3,c=0,p={pages},first=true)"), rows, prefix)
                } else {
                    visible(&format!("decode_chunk(t=1,l=3,c=0,pages={pages},first=true)"), rows, prefix)
                });
                Ok(())
            })?;
        }
        Ok(())
    }

    // Whatever a load had pages for, a step reads every page of keys it has once and in order, and no chunk it could
    // read in place is copied.
    #[test]
    fn a_step_reads_every_chunk_once_whichever_are_in_place() {
        let chunks = MAX_CHUNKS as usize;
        let keys = PF_PAGE * PF_PAGES as u32;
        for quads in [0, 1, 5, 6, 11, chunks / DECODE_QUAD_CHUNKS] {
            for singles in [0, 4 * quads, INPLACE_CHUNKS, 4 * quads + 3, chunks] {
                let have = |c: usize| c < singles && alone(c, quads);
                for end in (1..=chunks as u32 * 4).flat_map(|p| [p * PF_PAGE - PF_PAGE + 1, p * PF_PAGE]) {
                    let mut next = 0;
                    chunk_runs(end, quads, have, |run| {
                        let (c, n) = match run {
                            ChunkRun::First(pages) => {
                                assert_eq!(pages, MG_GRID.group_pages(end, 0));
                                (0, 1)
                            }
                            ChunkRun::Quad(q) => (4 * q, 4),
                            ChunkRun::Single(c) => (c, 1),
                            ChunkRun::Staged(c, pages) => {
                                assert!(!have(c) && pages == MG_GRID.group_pages(end, c));
                                (c, 1)
                            }
                        };
                        assert_eq!(c, next, "{end} keys, {quads} quads, {singles} singles");
                        next += n;
                    });
                    assert_eq!(next, end.div_ceil(keys) as usize, "{end} keys, {quads} quads, {singles} singles");
                }
            }
        }
    }

    // A context that is all in place has a single program for every chunk that a step reads by itself.
    #[test]
    fn a_context_in_place_lacks_no_program() {
        for chunks in 1..=INPLACE_CHUNKS {
            let quads = chunks / DECODE_QUAD_CHUNKS;
            for end in 1..=chunks as u32 * 4 {
                chunk_runs(end * PF_PAGE, quads, |_| true, |run| if let ChunkRun::Single(c) = run {
                    assert!((1..chunks).contains(&c) && alone(c, quads), "chunk {c} of {chunks}");
                });
            }
        }
    }

    #[test]
    fn page_programs_cover_every_key_of_a_tile_once() {
        let chunks = MAX_CHUNKS as usize;
        // tile starts on and off the 512 grid, around page and chunk edges, and at the end
        let mut bases: Vec<u32> = (0..80).map(|t| t * PREFILL_ROWS).collect();
        bases.extend([1, 100, 3583, 3585, 4095, 16383, 16385, 65535, 500_000, MAX_CTX - PREFILL_ROWS]);
        for base in bases {
            let end = base + PREFILL_ROWS;
            let pages: Vec<usize> = (0..chunks).map(|c| MG_GRID.group_pages(end, c)).collect();
            let used = pages.iter().take_while(|&&p| p > 0).count();
            // chunks in order with no gap, every used chunk but the last one whole
            assert!(pages[used..].iter().all(|&p| p == 0), "base {base}");
            assert!(pages[..used - 1].iter().all(|&p| p == PF_PAGES), "base {base}");
            // the pages reach the tile's last row and stop within a page of it
            let keys = pages.iter().sum::<usize>() as u64 * u64::from(PF_PAGE);
            assert!(keys >= u64::from(end) && keys < u64::from(end) + u64::from(PF_PAGE), "base {base}");
            // every chunk holds at most PF_PAGES pages
            assert!(pages.iter().all(|&p| p * PF_PAGE as usize <= KV_CHUNK as usize));
        }
    }

    #[test]
    fn packed_layer_programs_bind_for_paged_joint_and_prompt_rows() -> Result<()> {
        use super::super::{catalog, joint, layout::WeightMode};
        use crate::engine::{
            direct_abi::{host_kernel, Program},
            lbf16::{codec::{Lbf16Encoded, Lbf16Tile}, kernel::{LBF16_4E_SPEC, LBF16_TILE_JOIN_SPEC}},
        };
        use g2cf_exec::{arena::Arena, packets::dag::Dag, tpc::KERNEL_BYTES};
        let mut model = ModelLayout::build_for_ctx(0x1001_6000_8000_0000, 96 << 30, Drafter::Fp8,
            WeightMode::Lbf16, None, KV_CHUNK)?;
        let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?.backing().subspan(0, sram_bytes(&model))?;
        bind_sram(&mut model, sram)?;
        let mut memory = Arena::hbm(model.base, 96 << 30)?;
        memory.persistent(95 << 30, CACHE_LINE)?;
        let code = [(); 4].map(|_| memory.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap());
        let owned = [memory.backing(), sram];
        let ls = &model.layers[0];
        // Full geometry, canonical zero-escape payload, no device allocation or checkpoint.
        let matrix = |index: usize, storage: Span| -> Result<Lbf16UploadedMatrix> {
            let (_, rows, cols, tile_extent) = lbf16_mat_meta(0, LBF16_LAYER_MATS[index]);
            let tiles = (0..rows).step_by(tile_extent as usize).map(|tile_offset| {
                let tile_rows = tile_extent.min(rows - tile_offset);
                let count = (tile_rows * cols) as usize;
                let encoded = Lbf16Encoded {
                    rows: (count / 512) as u32, e4: vec![0; count / 2], low: vec![0; count],
                    lut: [0; 256], esc_meta: [0; 25], esc_data: vec![0, 0], n_esc: 0, n_esc_raw: 0,
                };
                Lbf16Tile { tile_offset, tile_rows, tile_cols: cols, encoded }
            }).collect();
            let tiled = Lbf16Tiled { rows, cols, tile_extent, layout: TileLayout::Nk, tiles };
            let (spans, _) = Lbf16MatrixSpans::subspan_from(storage, 0, &tiled)?;
            Ok(spans.validate_for_offline_test(&tiled)?)
        };
        let weights = Lbf16LayerWeights {
            mlp_gate: matrix(0, ls.mlp_gate)?, mlp_up: matrix(1, ls.mlp_up)?, mlp_down: matrix(2, ls.mlp_down)?,
            q_proj: matrix(3, ls.q_proj)?, gate_proj: matrix(4, ls.gate_proj)?, o_proj: matrix(5, ls.o_proj)?,
            kv_proj: matrix(6, ls.kv_proj)?,
        };
        let dir = std::env::var_os("GAUDIUM_KERNELS").map(std::path::PathBuf::from);
        let dec = dir.as_deref().map(load_lbf16_4e_elf).transpose()?;
        let join = dir.as_deref().map(load_lbf16_tile_join_elf).transpose()?;
        let dec = host_kernel(LBF16_4E_SPEC, None, dec.as_deref().map(authenticate_lbf16_4e).transpose()?)?;
        let join = host_kernel(LBF16_TILE_JOIN_SPEC, None, join.as_deref().map(authenticate_lbf16_tile_join).transpose()?)?;
        let lb = model.lbf16.unwrap();
        let paged = (1..=16).chain([32, 64]).map(|n| (n, false));
        let joint = (1..=16).map(|n| (n * ROWS, true));
        for (m, verify) in paged.chain(joint).chain([(PREFILL_ROWS, false)]) {
            let banks = Lbf16SramPlan::from_banks(if m == PREFILL_ROWS { lb.pf_hbm_banks } else { lb.sram_banks })?;
            let layer = PackedLayer {
                weights: &weights, banks: &banks, outs: lb.pf_tile_out,
                dec: Lbf16Binder::offline(&owned, code[0], &dec),
                join: |args: &[Tensor], width, space| Ok(Operation::Tpc(join.launch(
                    &owned, code[1], args, &[width], space, Cache::Prefetch)?)),
            };
            let ([a, q, kv, g], post) = if m == PREFILL_ROWS {
                let p = &model.prefill;
                ([p.nrm_a, p.q_buf, p.kv_buf, p.gate_buf],
                 [p.ao_flat, p.o_buf, p.nrm_b, p.mlp_gate, p.mlp_up, p.mlp_act, p.mlp_down])
            } else {
                super::super::batch::BatchLayout::packed_rows(model.base, if verify { m / ROWS } else { m }, verify)?
            };
            // Encode at the stock depth. Counts apply to these addresses and projection nodes only.
            let pages = |nodes| -> Result<usize> {
                let reuse = banks.reuse_spans();
                let nodes = Dag::with_tiled_reuse(nodes, &owned, &reuse)?;
                Ok(Dag::tiled_window_pages(&nodes, &reuse, 128)?)
            };
            let mut nodes = vec![];
            layer.pre(&mut nodes, m, a, [q, kv, g], &[])?;
            let pre_pages = pages(nodes)?;
            let op = |i: usize, prog: Program, args: &[Span]| -> Result<Operation> {
                let k = host_kernel(prog.spec, None, None)?;
                Ok(Operation::Tpc(k.launch(&owned, code[i], &prog.args(args)?, prog.sig.scalars, prog.sig.space, Cache::Prefetch)?))
            };
            let [_, o, norm, gate, up, act, _] = post;
            let norm_op = op(2, joint::over(catalog::rmsnorm_rows(), m), &[o, ls.pre_ff_norm, norm])?;
            let swi = op(3, joint::over(catalog::swiglu_rows(), m), &[gate, up, act])?;
            let mut nodes = vec![];
            layer.post(&mut nodes, m, post, &[], [norm_op], swi)?;
            let post_pages = pages(nodes)?;
            assert!(pre_pages > 0 && post_pages > 0);
            eprintln!("LBF16 projection pages rows={m} joint={verify} pre={pre_pages} post={post_pages}");
        }
        let actual = (0..N_LAYERS / 4).flat_map(|g| decode_parts(g, true))
            .chain([DecodePart::Post(N_LAYERS - 1)]).collect::<Vec<_>>();
        let want = (0..N_LAYERS).flat_map(|l| [DecodePart::Pre(l), DecodePart::Post(l)]).collect::<Vec<_>>();
        assert_eq!(actual, want);
        Ok(())
    }

    #[test]
    fn the_prompt_and_drafted_block_bind_their_own_cache_widths() {
        use super::super::{catalog, layout::{WeightMode, Numbers}};
        for cache in [Numbers::Bf16, Numbers::Values8, Numbers::Fp8] {
            let formats = Formats { weights: WeightMode::Lbf16, cache, head_fp8: false };
            let m = ModelLayout::build_for_ctx(0x1001_6000_8000_0000, 96 << 30, Drafter::Fp8, formats, None, KV_CHUNK + 1).unwrap();
            let (p, b) = (&m.prefill, &m.block);
            let (ring, full) = (&m.layers[0], &m.layers[3]);
            let prompt = [HEAD_DIM, PF_M_ATTN, N_KV_HEADS, PF_SUBS as u32];
            let block = [HEAD_DIM, BLOCK_Q_ROWS, N_KV_HEADS];
            for (rope, nope, t, dims, q, kv, cursor, table, queries) in [
                (catalog::pf_attn_prep_vp_rope(cache), catalog::pf_attn_prep_vp_nope(cache),
                 PREFILL_ROWS, &prompt[..], p.q_buf, p.kv_buf, p.cursors[0], None, p.q_grouped),
                (catalog::attn_prep_vp_rope_rows(cache), catalog::attn_prep_vp_nope_rows(cache),
                 ROWS, &block[..], b.q_buf, b.kv_buf, b.cursor, Some(b.rows), b.q_grouped),
            ] {
                let inputs = [q, kv, cursor, m.rope_cos, m.rope_sin];
                let outputs = [queries, ring.k_cache, ring.v_cache];
                rope.args(&attn_prep_vp_rope_views(cache.values8(), inputs, ring.scale, table, outputs)).unwrap();
                attn_prep_vp_nope_args(nope, t, dims, &m, q, kv, cursor, full.scale, queries, full.k_cache, full.v_cache).unwrap();
            }
        }
    }

    #[test]
    fn bf16_value_scales_bound_every_channel_and_cancel_at_the_gate() {
        use fp8_onescale::sidx;
        let norm = vec![0; 2 * HIDDEN as usize];
        let mut weights = vec![0; 2 * (KV_DIM * HIDDEN) as usize];
        let last = weights.len() - 2;
        weights[last..].copy_from_slice(&f32_to_bf16_bits(4.0).to_le_bytes());
        let table = value_table(0, &norm, &weights).unwrap();
        let scale = |slot: u32| f32::from_le_bytes(table.as_chunks::<4>().0[slot as usize]);
        assert_eq!(scale(sidx::ATTN_GATE), 1.0);
        assert_eq!(scale(sidx::V_STORE), 0.5);
        assert_eq!(scale(sidx::AO) * scale(sidx::V_STORE) * 2.0, 1.0);
        assert!(value_table(0, &norm, &weights[2..]).is_err());
        weights[..2].copy_from_slice(&f32_to_bf16_bits(f32::NAN).to_le_bytes());
        assert!(value_table(0, &norm, &weights).is_err());
    }

    #[test]
    fn v_proj_lanes_split_even_and_odd_per_kv_head() {
        for g in 0..N_KV_HEADS as usize {
            for i in 0..64 {
                assert_eq!(v_lane_row(g * 128 + i), g * 128 + 2 * i);
                assert_eq!(v_lane_row(g * 128 + 64 + i), g * 128 + 2 * i + 1);
            }
        }
    }

    /// The rows of images in a tile go up in one piece for each run of them.
    #[test]
    fn rows_that_follow_each_other_are_one_piece() {
        let values: Vec<Vec<u16>> = (0..6).map(|i| vec![i as u16 + 1; HIDDEN as usize]).collect();
        let at = |rows: &[u32]| rows.iter().zip(&values).map(|(&row, v)| (row, &v[..])).collect::<Vec<_>>();
        let bytes = |n: std::ops::Range<usize>| values[n].iter().flatten().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let got = row_pieces(512, &at(&[3, 4, 5, 9, 510, 511])).unwrap();
        assert_eq!(got, [(3, bytes(0..3)), (9, bytes(3..4)), (510, bytes(4..6))]);
        assert!(row_pieces(512, &[]).unwrap().is_empty());
        assert!(row_pieces(16, &at(&[15])).is_ok() && row_pieces(16, &at(&[15, 16])).is_err());
        assert!(row_pieces(512, &[(0, &values[0][1..])]).is_err(), "a row of another width");
    }

    #[test]
    fn page_scratch_matches_the_units_it_serves() {
        let l = ModelLayout::build_mode(0x1001_6000_8000_0000, 256 << 30, false, false).unwrap();
        let pg = &l.pages;
        let units = u64::from(PF_UNITS);
        assert_eq!(PF_UNITS, 16);
        assert_eq!(pg.pf_ao_acc.bytes(), units * u64::from(PF_M_ATTN) * u64::from(HEAD_DIM) * 4);
        assert_eq!(pg.stage_k.bytes(), l.layers[3].k_chunk(0).unwrap().bytes());
        assert_eq!(pg.stage_v.bytes(), l.layers[3].v_chunk(0).unwrap().bytes());
        let last = pg.pf_part_unit(PF_PAGES - 1, PF_UNITS - 1).unwrap();
        assert_eq!(last.address() + last.bytes(), pg.pf_ao_part.address() + pg.pf_ao_part.bytes());
        // each page and unit has its own place, and the merge of a chunk reads exactly those of its pages
        for pages in 1..=PF_PAGES {
            let [part, stats, acc, stats_acc] = pg.pf_merge(pages).unwrap();
            for (n, (page, unit)) in (0..pages).flat_map(|p| (0..PF_UNITS).map(move |u| (p, u))).enumerate() {
                let (p, s) = (pg.pf_part_unit(page, unit).unwrap(), pg.pf_stats_unit(page, unit).unwrap());
                assert_eq!(p, part.subspan(n as u64 * p.bytes(), p.bytes()).unwrap());
                assert_eq!(s, stats.subspan(n as u64 * s.bytes(), s.bytes()).unwrap());
            }
            let rows = units * pages as u64 * u64::from(PF_M_ATTN);
            assert_eq!((part.bytes(), stats.bytes()), (rows * 1024, rows * 512));
            assert_eq!((acc, stats_acc), (pg.pf_ao_acc, pg.pf_stats_acc));
        }
        // three slots with FP8 values, two with BF16 ones
        let eight = ModelLayout::build_mode(0x1001_6000_8000_0000, 256 << 30, false, true).unwrap();
        for (pg, n, weights) in [(pg, PF_SLOTS, 2), (&eight.pages, PF_SLOTS8, 1)] {
            for (slots, keys) in [(pg.pf_slots, PF_PAGE), (pg.pf_swa_slots, SWA_RING)] {
                let all: Vec<Span> = slots.all().collect();
                let row = u64::from(PF_M_ATTN) * u64::from(keys);
                assert_eq!(all.iter().map(|s| s.bytes()).collect::<Vec<_>>(), [vec![row * 2; n], vec![row * weights; n]].concat());
                assert_eq!(all.iter().map(|s| s.bytes()).sum::<u64>(), PfSlots::total(keys, n == PF_SLOTS8));
                assert!(all.iter().enumerate().all(|(i, s)| all[..i].iter().all(|o| !o.overlaps(*s))));
            }
        }
    }

    /// The caps of a readout write the same rows one after the other: the SDK takes the program of one row and that of a block, and
    /// refuses it without the order of the caps or without the leave to write the rows again.
    #[test]
    fn output_cast_cancels_both_scales_before_the_soft_cap() {
        for kb in [-8, 0, 6, 10] {
            let gain = vec![4.0; HIDDEN as usize];
            let s = HeadScale::new(&gain, kb).unwrap();
            assert_eq!(s.cast, 0.5);
            assert_eq!(s.mult * s.cast * 2f32.powi(kb), OUT_MULT);
        }
        assert!(HeadScale::new(&[f32::NAN], 0).is_err());
        assert!(HeadScale::new(&[0.], 0).is_err());
    }

    #[test]
    fn the_caps_of_a_readout_write_its_rows_in_turn() {
        for fp8 in [false, true] {
            check_readout(fp8);
        }
    }

    fn check_readout(fp8: bool) {
        use super::super::catalog::{head_caps, row_lists};
        use g2cf_exec::{arena::Arena, kernel::Kernel, packets::dag::Dag, tpc::{Cache, KernelSpec, KERNEL_BYTES}};
        let text = [0u8; 32];
        for ((rows, caps), list) in [1, ROWS].into_iter().zip(head_caps()).zip(row_lists()) {
            let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 4 << 30).unwrap();
            let mut plane = |columns: u32, rows: u32| hbm.persistent(u64::from(columns) * u64::from(rows) * 2, 4096).unwrap();
            let width = if fp8 { HIDDEN / 2 } else { HIDDEN };
            let spans = [plane(width, rows), plane(width, VOCAB_PAD), plane(VOCAB_PAD, rows), plane(VOCAB_PAD, rows)];
            let lists = plane((direct_row_list::LIST_BYTES / 2) as u32, rows);
            let code = hbm.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
            let mut owned = [&spans[..], &[lists, code]].concat();
            let residual = hbm.persistent(u64::from(rows * HIDDEN * 2), 4096).unwrap();
            let norm = hbm.persistent(u64::from(HIDDEN * 2), 4096).unwrap();
            owned.extend([residual, norm]);
            let hidden = if fp8 {
                let dst = hbm.persistent(residual.bytes(), 4096).unwrap();
                owned.push(dst);
                dst
            } else {
                spans[0]
            };
            // no kernel's text matters for what its launch reads and writes
            let bind = |p: super::super::abi::Program, views: &[Span], scalars: &[u32]| -> Result<Operation> {
                let kernel = KernelSpec { text_sha384: g2cf_proto::crypto::sha384(&text), ..p.spec }.authenticate(Kernel::binary(&text)?)?;
                let args = p.args_with_scalars(views, scalars)?;
                Ok(Operation::Tpc(kernel.launch(&owned, code, &args, scalars, p.sig.space, Cache::Prefetch)?))
            };
            let slots = std::array::from_fn(|j| j);
            use super::super::{catalog, joint};
            let program = match (fp8, rows) {
                (true, ROWS) => catalog::dg_rmsnorm_both_rows(),
                (true, _) => joint::over(catalog::dg_rmsnorm_both_rows(), rows),
                (false, ROWS) => catalog::rmsnorm_plain_rows(),
                (false, _) => catalog::rmsnorm_final_t1(),
            };
            let scale = fp8.then(|| HeadScale::new(&vec![4.0; HIDDEN as usize], 6).unwrap());
            let (first, input, mult) = head_norm(|_, v, s| bind(program, v, s), 0, [residual, norm, hidden], fp8.then_some(spans[0]), scale).unwrap();
            assert_eq!((input, mult), (spans[0], if fp8 { OUT_MULT / 32.0 } else { OUT_MULT }));
            let mut nodes = vec![first];
            let dense = |n| Dense::proj(fp8, rows, HIDDEN, n);
            append_head_nodes(&mut nodes, |slot, views, scalars| bind(caps[slot], views, scalars), &slots, dense, spans, [mult, SOFTCAP]).unwrap();
            nodes.push(Node { op: bind(list, &[spans[3], lists], list.sig.scalars).unwrap(), after: vec![] });
            let is_cap = |n: &Node| matches!(&n.op, Operation::Tpc(_));
            let caps: Vec<usize> = (1..nodes.len()).filter(|&i| is_cap(&nodes[i])).take(HEAD_BLOCKS).collect();
            assert_eq!(caps.len(), HEAD_BLOCKS);
            let bare = nodes.iter().map(|n| Node { op: n.op.clone(), after: vec![] }).collect();
            assert!(Dag::with_tiled_reuse(bare, &owned, &spans[3..]).is_err(), "caps in no order");
            assert!(Dag::with_tiled_reuse(nodes.clone(), &owned, &[]).is_err(), "rows that may not be written again");
            let nodes = Dag::with_tiled_reuse(nodes, &owned, &spans[3..]).unwrap();
            for (j, &i) in caps.iter().enumerate() {
                let products = nodes[i].after.iter().filter(|&&a| !is_cap(&nodes[a])).count();
                assert!(products > 0 && (j == 0 || nodes[i].after.contains(&caps[j - 1])), "block {j} of {rows} rows");
            }
            assert_eq!(nodes[nodes.len() - 1].after, caps[HEAD_BLOCKS - 1..]);
        }
    }

    #[test]
    fn a_part_keeps_its_own_edges_behind_other_operations() {
        let op = |at: u64| Operation::Gemm(crate::engine::direct_dense::bf16_nk(1, HIDDEN, 512, {
            let hbm = g2cf_exec::arena::Arena::hbm(0x1001_6000_8000_0000 + (at << 30), 1 << 30).unwrap().backing();
            [hbm.subspan(0, 13_312).unwrap(), hbm.subspan(1 << 20, 13_312 * 512).unwrap(), hbm.subspan(1 << 16, 1024).unwrap()]
        }).unwrap());
        let node = |at, after: &[usize]| Node { op: op(at), after: after.to_vec() };
        let mut nodes = vec![node(0, &[]), node(1, &[0])];
        append_part(&mut nodes, vec![node(2, &[]), node(3, &[0]), node(4, &[0, 1])]);
        assert_eq!(nodes.iter().map(|n| n.after.clone()).collect::<Vec<_>>(), [vec![], vec![0], vec![], vec![2], vec![2, 3]]);
    }

    #[test]
    fn verifier_never_skips_a_visible_page_or_reads_beyond_the_target() {
        for end in (PF_PAGE..=MAX_CTX).step_by(PF_PAGE as usize) {
            let chunk = ((end - 1) / KV_CHUNK) as usize;
            let pages = MG_GRID.group_pages(verifier_end(end - ROWS, MAX_CTX).unwrap(), chunk);
            assert_eq!(pages, (((end - 1) % KV_CHUNK) / PF_PAGE) as usize + 1);
            if end < MAX_CTX {
                let next_end = verifier_end(end - ROWS + 1, MAX_CTX).unwrap();
                let next_chunk = ((next_end - 1) / KV_CHUNK) as usize;
                assert!(MG_GRID.group_pages(next_end, next_chunk) >= 1);
            }
        }
        assert!(verifier_end(MAX_CTX - ROWS + 1, MAX_CTX).is_err());
        assert!(verifier_end(u32::MAX, MAX_CTX).is_err());
    }

    #[test]
    fn embed_rows_has_any_in_matches_range_bounds() {
        let e = EmbedRows {
            positions: vec![10, 512, 1023],
            rows: vec![],
            images: vec![],
        };
        assert!(!e.has_any_in(0, 10));
        assert!(e.has_any_in(0, 11));
        assert!(e.has_any_in(10, 11));
        assert!(!e.has_any_in(11, 512));
        assert!(e.has_any_in(512, 1024));
        assert!(e.has_any_in(1000, 1024));
        assert!(!e.has_any_in(1024, 2048));
    }

    /// What a load converts and rearranges in host memory is asked for before the card is opened: all of it
    /// without a cache, the drafter's `fc.weight` alone with a warm one.
    #[test]
    fn a_host_without_room_for_the_conversions_is_refused_before_the_card() {
        use crate::engine::direct_load::packing::sending;
        use crate::hostmem::{peak, HostMemory};
        const MIB: u64 = 1 << 20;
        let dir = std::env::temp_dir().join(format!("gaudium-mg-host-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let files = |cache| Fp8Files { act: Default::default(), cache, about: String::new() };
        let threads = 32;
        // (every load has the buffers it sends the target's weights through, also one that converts nothing)
        let send = sending(threads);
        let of = |fp8: Option<&Fp8Files>, drafter| peak(&host_steps(fp8, false, drafter, Formats::from(fp8.is_some()), threads)).0;
        let (head, fc) = (VOCAB as u64 * u64::from(HIDDEN), u64::from(HIDDEN) * u64::from(HIDDEN) * 10);
        for draft in [Drafter::Absent, Drafter::Bf16, Drafter::Fp8] {
            assert_eq!(peak(&host_steps(None, false, draft, Formats { head_fp8: true, ..Formats::BF16 }, threads)).0, head + send);
        }
        assert_eq!((head * 2 / MIB, fc * 2 / MIB), (2565, 845)); // 1,282.5 and 422.5 MiB
        // BF16 weights go to the card from the mapped checkpoint
        assert_eq!([of(None, Drafter::Absent), of(None, Drafter::Bf16), of(None, Drafter::Fp8)], [send, send, head + send]);
        // the drafter's own step comes behind them, and is the larger one with few threads
        assert!(fc < send && fc > sending(1));
        assert_eq!([Drafter::Absent, Drafter::Bf16].map(|d| peak(&host_steps(None, false, d, Formats::BF16, 1)).0), [sending(1), fc]);
        let cold = files(Some(dir.clone()));
        // (two matrices at a time beside the pieces under way: there is one readout)
        let under_way = (threads as u64 + 4) * crate::engine::direct_load::UPLOAD_CHUNK as u64;
        let dense = DENSE.iter().map(|&(_, n, k)| u64::from(n) * u64::from(k)).max().unwrap();
        assert_eq!([of(Some(&cold), Drafter::Fp8), of(Some(&cold), Drafter::Absent)], [head + dense + under_way + send, 2 * dense + under_way + send]);
        assert_eq!(of(Some(&cold), Drafter::Fp8), of(Some(&files(None)), Drafter::Fp8));
        // an FP8 checkpoint: each matrix is BF16 for a while, and stays that in a BF16 load
        let coded = |fp8: Option<&Fp8Files>| peak(&host_steps(fp8, true, Drafter::Absent, Formats::from(fp8.is_some()), threads)).0;
        assert_eq!([coded(Some(&cold)), coded(None)], [4 * dense + under_way + send, 4 * dense + under_way + send]);
        // the matrices are those the layout has room for
        let l = ModelLayout::build_mode(0x1001_6000_8000_0000, 256 << 30, true, true).unwrap();
        let ls = &l.layers[0];
        let layer: u64 = [ls.q_proj, ls.kv_proj, ls.gate_proj, ls.o_proj, ls.mlp_gate, ls.mlp_up, ls.mlp_down].iter().map(|s| s.bytes()).sum();
        assert_eq!(layer, DENSE.iter().map(|&(_, n, k)| u64::from(n) * u64::from(k)).sum());
        // a warm cache: sparse files of the right length
        let entry = |name: &str, n: u64, bytes: u64| {
            std::fs::File::create(dir.join(format!("{name}_onescale.w8"))).unwrap().set_len(bytes).unwrap();
            std::fs::write(dir.join(format!("{name}_onescale.scale")), 1f32.to_le_bytes().repeat(n as usize)).unwrap();
        };
        entry(FP8_HEAD, VOCAB as u64, head);
        let head_only = Formats { head_fp8: true, ..Formats::BF16 };
        assert_eq!(peak(&host_steps(Some(&cold), false, Drafter::Absent, head_only, threads)).0, send);
        for (l, (name, n, k)) in (0..N_LAYERS).flat_map(|l| DENSE.map(|d| (l, d))) {
            entry(&format!("L{l}_{name}"), n.into(), u64::from(n) * u64::from(k));
        }
        assert_eq!([of(Some(&cold), Drafter::Fp8), of(Some(&cold), Drafter::Absent)], [send, send]);
        assert_eq!(peak(&host_steps(Some(&cold), false, Drafter::Fp8, Formats::from(true), 1)).0, fc);
        // codes of another length, or without their scales, are converted again
        entry(FP8_HEAD, VOCAB as u64, head - 1);
        assert_eq!(of(Some(&cold), Drafter::Fp8), head + send);
        entry(FP8_HEAD, VOCAB as u64, head);
        std::fs::remove_file(dir.join(format!("{FP8_HEAD}_onescale.scale"))).unwrap();
        let steps = host_steps(Some(&cold), false, Drafter::Fp8, Formats::from(true), threads);
        let need = head + send;
        assert_eq!(peak(&steps).0, need);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(HostMemory::of_host(need).admit_load(&steps), Ok(()));
        let e = HostMemory::of_host(need - 1).admit_load(&steps).unwrap_err();
        assert!(e.contains("converting and sending weights"), "{e}");
    }

    #[test]
    fn paired_prefill_tile_b_scratch_is_disjoint_from_tile_a() {
        let l = ModelLayout::build_mode(0x1001_6000_8000_0000, 256 << 30, true, true).unwrap();
        let a = &l.prefill;
        let b = &l.prefill_b;
        let pg = &l.pages;
        let a_spans = [
            a.tok_ids, a.cursors[0], a.res_a, a.res_b, a.res_c, a.nrm_a, a.nrm_b,
            a.q_buf, a.kv_buf, a.gate_buf, a.q_grouped, a.ao_flat, a.o_buf,
            a.mlp_gate, a.mlp_up, a.mlp_act, a.mlp_down, a.taps_cat,
            pg.pf_swa_part[0], pg.pf_swa_stats[0],
        ];
        let b_spans = [
            b.tok_ids, b.cursors[0], b.res_a, b.res_b, b.res_c, b.nrm_a, b.nrm_b,
            b.q_buf, b.kv_buf, b.gate_buf, b.q_grouped, b.ao_flat, b.o_buf,
            b.mlp_gate, b.mlp_up, b.mlp_act, b.mlp_down, b.taps_cat,
            pg.pf_swa_part_b, pg.pf_swa_stats_b,
        ];
        for sa in a_spans {
            for sb in b_spans {
                assert!(!sa.overlaps(sb), "paired prefill A/B scratch overlap");
            }
        }
        let f = l.fp8.unwrap();
        for sa in [f.prefill.nrm_a, f.prefill.nrm_b, f.prefill.ao, f.prefill.act] {
            for sb in [f.prefill_b.nrm_a, f.prefill_b.nrm_b, f.prefill_b.ao, f.prefill_b.act] {
                assert!(!sa.overlaps(sb), "paired prefill FP8 A/B scratch overlap");
            }
        }
    }
}
