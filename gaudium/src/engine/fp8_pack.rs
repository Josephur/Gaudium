//! Weight packer extension for block-FP8 checkpoints, FP8 device weights and MoE wide MLPs.
//!
//! [`ExtPacker`] sits in front of the BF16 [`WeightPacker`](crate::engine::packer::WeightPacker)
//! and produces the device tensors it does not know:
//!
//! | device tensor | content |
//! |---|---|
//! | `L<l>_<W>` of an FP8 graph | `fp8_143` codes `{K, N}`, one power-of-two scale per output channel |
//! | `L<l>_<W>_scale` | those scales, f32 `{N}` |
//! | `L<l>_<W>` of a BF16 graph, block-FP8 checkpoint | the checkpoint dequantised: `bf16(code * block scale)` |
//! | `L<l>_<site>_cs` / `_sa` | the site's static activation cast scale `2^k` / `2^-k`, f32 `{1}` |
//! | `W_lm8`, `W_lm8_scale`, `lm_head_cs` / `_sa` | the opt-in FP8 readout matrix (`engine/lm_head.rs`): codes `{H, V}`, one scale per vocabulary row, the cast scale of the final-norm rows |
//! | `L<l>_W_router`, `L<l>_W_sgate` | MoE router `[NE, H]` and shared-expert gate `[1, H]`, BF16 |
//! | MoE `L<l>_W_gate` / `W_up` / `W_down` | the wide MLP assembled from the per-expert tensors |
//!
//! A MoE checkpoint stores its routed experts either per expert
//! (`mlp.experts.<e>.{gate,up,down}_proj.weight`, `[EF, H]` / `[H, EF]`) or as two fused 3-D
//! tensors per layer: `mlp.experts.gate_up_proj` `[NE, 2 EF, H]` (expert `e`'s rows `0..EF` are
//! its gate projection, rows `EF..2 EF` its up projection) and `mlp.experts.down_proj`
//! `[NE, H, EF]`. A fused block-FP8 tensor has a `<name>_scale_inv` of
//! `[NE, ceil(rows / 128), ceil(cols / 128)]`. Both layouts feed the same device matrices; the
//! fused rows are already in the stacked order of `EW12` `{H, 2 EF, NE}` and `EW3` `{EF, H, NE}`.
//!
//! Checkpoint format (official block-FP8): an `F8_E4M3` matrix `[rows, cols]` (OCP e4m3fn: the
//! exponent field 15 is finite, up to 448) with a BF16 `<name>_scale_inv` of
//! `[ceil(rows / 128), ceil(cols / 128)]`; `W[i, j] = f32(code[i, j]) * f32(scale[i / 128, j / 128])`,
//! exact in f32. Other publishers name the scales `<name>_scale`, and store one a block or one a row
//! (`[rows, 1]`); [`Src::of`] reads every form for every family.
//!
//! Per-output-channel requantisation (the FP8 graphs): for device row `n` (an output channel, in
//! the packer's row layout) `s_n = 2^ceil(log2(max_k |W[n, k]| / 240))` and
//! `W8[n, k] = e4m3_rne(W[n, k] / s_n)` on the Gaudi 2 grid (max finite 240). The quantisation is
//! row-wise, so it commutes with every row permutation the kernels need (`W_qg` query / gate
//! split, `W_v` lane order). A MoE `W_down` row is the concatenation over the expert blocks, so
//! its one scale covers every expert's columns.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::engine::fp8_graph::{
    site_of_cast_scale, split_layer_name, kept_in_bf16, FP8_MATRIX_SUFFIXES, MLP_SITES,
};
use crate::engine::qwen3::Qwen3Config;
use crate::fp8::{
    bf16_to_f32, cache_map_fp8, cache_store_fp8, e4m3_to_f32, f32_to_bf16_rne,
    load_act_sites, pow2_ceil, weight_scale_quotient, ActScale,
};
use crate::model_spec::ModelSpec;
use crate::safetensors::SafetensorsStore;

/// Checkpoint block-scale granularity along both axes.
const BLOCK: usize = 128;

/// What the name of an FP8 matrix's scales adds to its own. Both kinds of file mean the same by them:
/// a weight is its code times its scale.
const SCALE_SUFFIXES: [&str; 2] = ["_scale_inv", "_scale"];

/// Round-to-nearest-even `f32 -> fp8_143` code, bit-identical to [`crate::fp8::f32_to_e4m3`].
/// Without a branch: this runs once per weight, and [`encode`] does many at a time.
// TODO(rusty-bends-overhaul): equal to `f32_to_e4m3` for every f32.
#[inline(always)]
pub fn e4m3_rne(x: f32) -> u8 {
    let u = x.to_bits();
    let sign = (u >> 24) & 0x80;
    let a = u & 0x7FFF_FFFF;
    // exponent and three mantissa bits, a tie to the even code, the exponent bias from 127 to 7;
    // everything from 248 on (and infinities) saturates to 240
    let normal = ((a + 0x7_FFFF + ((a >> 20) & 1)) >> 20).wrapping_sub(120 << 3).min(0x77);
    // below 2^-6: multiples of 2^-9, which the sum with 2^23 rounds (ties to even)
    let small = (f32::from_bits(a) * 512.0 + 8_388_608.0).to_bits().wrapping_sub(0x4B00_0000);
    let code = if a < 0x3C80_0000 { small } else { normal };
    let code = if a > 0x7F80_0000 { 0x7F } else { code };
    (sign | code) as u8
}

/// The codes of `src * scale`, and the largest magnitude of a row: loops the compiler turns into
/// eight lanes on a host with AVX2.
mod lanes {
    use super::e4m3_rne;
    use crate::fp8::bf16_to_f32;
    use crate::wide::wide;

    wide! {
        /// `out[i] = e4m3_rne(src[i] * scale)`.
        encode(src: &[f32], scale: f32, out: &mut [u8]) {
            for (o, &v) in out.iter_mut().zip(src) {
                *o = e4m3_rne(v * scale);
            }
        }
    }
    wide! {
        /// [`encode`] of BF16 values.
        encode_bf16(src: &[[u8; 2]], scale: f32, out: &mut [u8]) {
            for (o, &v) in out.iter_mut().zip(src) {
                *o = e4m3_rne(bf16_to_f32(u16::from_le_bytes(v)) * scale);
            }
        }
    }
    wide! {
        /// The largest magnitude; NaN when a value is one.
        amax(src: &[f32]) -> f32 {
            f32::from_bits(src.iter().fold(0, |m, v| m.max(v.to_bits() & 0x7FFF_FFFF)))
        }
    }
    wide! {
        /// [`amax`] of BF16 values.
        amax_bf16(src: &[[u8; 2]]) -> f32 {
            bf16_to_f32(src.iter().fold(0, |m, &v| m.max(u16::from_le_bytes(v) & 0x7FFF)))
        }
    }
}
pub(crate) use lanes::{amax, amax_bf16, encode, encode_bf16};

fn decode_lut() -> [f32; 256] {
    let mut t = [0.0f32; 256];
    for (i, v) in t.iter_mut().enumerate() {
        *v = e4m3_to_f32(i as u8);
    }
    t
}

/// The scales of an FP8 matrix, BF16 or F32: one for each block of [`BLOCK`] x [`BLOCK`] weights, or
/// one for each row.
#[derive(Clone, Copy)]
struct Scales<'a> {
    data: &'a [u8],
    f32: bool,
    /// The rows and the columns that share a scale.
    of: [usize; 2],
    /// Scales in a row of `data`.
    cols: usize,
}

impl Scales<'_> {
    fn at(&self, i: usize) -> f32 {
        match self.f32 {
            true => f32::from_le_bytes(self.data.as_chunks::<4>().0[i]),
            false => bf16_to_f32(u16::from_le_bytes(self.data.as_chunks::<2>().0[i])),
        }
    }
}

/// One checkpoint matrix `[rows, cols]`: BF16 values, or FP8 codes with their scales, or a tensor
/// produced on read (a GGUF tensor: decoded row by row, in `f32`).
#[derive(Clone, Copy)]
struct Src<'a> {
    data: &'a [u8],
    scale: Option<Scales<'a>>,
    lazy: Option<&'a dyn crate::safetensors::LazyRows>,
    cols: usize,
}

/// Part `e` of `bytes`, of `per` bytes each.
// TODO(rusty-bends-overhaul): a part lies inside `bytes`, or it is refused.
fn part<'a>(bytes: &'a [u8], e: u64, per: u64, what: &str) -> Result<&'a [u8], String> {
    let range = e
        .checked_mul(per)
        .and_then(|lo| Some(usize::try_from(lo).ok()?..usize::try_from(lo.checked_add(per)?).ok()?))
        .ok_or_else(|| format!("part {e} of {what} overflows the address space"))?;
    let have = bytes.len();
    bytes.get(range.clone()).ok_or_else(|| format!("{what} holds {have} bytes, part {e} needs {range:?}"))
}

impl<'a> Src<'a> {
    /// The matrix `[rows, cols]` that `full` is, or (`expert`: `(e, NE)`) its part `e` of `NE`.
    fn of(store: &'a SafetensorsStore, full: &str, expert: Option<(u64, u64)>, rows: u64, cols: u64) -> Result<Self, String> {
        let t = store.get(full).map_err(|e| format!("missing safetensors weight '{full}': {e}"))?;
        // the shape of a tensor whose matrices are `[a, b]`
        let whole = |a: u64, b: u64| expert.map(|(_, ne)| ne).into_iter().chain([a, b]).collect::<Vec<_>>();
        if t.shape != whole(rows, cols) {
            return Err(format!("weight '{full}' has shape {:?}, expected {:?}", t.shape, whole(rows, cols)));
        }
        let e = match expert {
            Some((e, ne)) if e >= ne => return Err(format!("expert {e} of '{full}' is out of range ({ne} experts)")),
            Some((e, _)) => e,
            None => 0,
        };
        // a tensor produced on read (GGUF) is decoded row by row; a BF16 one kept in place in its
        // file is read like a mapped one
        let lazy = t.lazy.as_deref();
        let in_place = lazy.and_then(|l| l.mapped_bytes());
        if let (Some(l), None) = (lazy, in_place) {
            if expert.is_some() {
                return Err(format!("weight '{full}' is decoded on read: fused 3-D expert tensors must be stored in place"));
            }
            if !matches!(t.dtype.as_str(), "BF16" | "F32") {
                return Err(format!("weight '{full}' has dtype {}, expected BF16 or F32", t.dtype));
            }
            return Ok(Self { data: &[], scale: None, lazy: Some(l), cols: cols as usize });
        }
        let mapped = |name: &str| -> Result<&'a [u8], String> {
            let bytes = store.tensor_bytes(name).map_err(|e| format!("read '{name}': {e}"))?;
            bytes.ok_or_else(|| format!("weight '{name}' is lazy/unmapped"))
        };
        let data = in_place.map_or_else(|| mapped(full), Ok)?;
        let size = |a: u64, b: u64, element: u64| {
            a.checked_mul(b).and_then(|n| n.checked_mul(element)).ok_or_else(|| format!("weight '{full}' is too large"))
        };
        match t.dtype.as_str() {
            "BF16" => Ok(Self { data: part(data, e, size(rows, cols, 2)?, full)?, scale: None, lazy: None, cols: cols as usize }),
            "F8_E4M3" => {
                let (sname, st) = SCALE_SUFFIXES
                    .into_iter()
                    .find_map(|end| {
                        let name = format!("{full}{end}");
                        store.find(&name).map(|t| (name, t))
                    })
                    .ok_or_else(|| format!("FP8 weight '{full}' has no '{full}{}' and no '{full}{}'", SCALE_SUFFIXES[0], SCALE_SUFFIXES[1]))?;
                let of_block = BLOCK as u64;
                let blocks = [rows.div_ceil(of_block), cols.div_ceil(of_block)];
                let bad = || {
                    let forms = (whole(blocks[0], blocks[1]), whole(rows, 1));
                    format!("'{sname}' is {} {:?}, expected BF16 or F32 {:?} or {:?}", st.dtype, st.shape, forms.0, forms.1)
                };
                let f32 = match st.dtype.as_str() {
                    "BF16" => false,
                    "F32" => true,
                    _ => return Err(bad()),
                };
                let (n, of) = if st.shape == whole(blocks[0], blocks[1]) {
                    (blocks, [BLOCK, BLOCK])
                } else if st.shape == whole(rows, 1) {
                    ([rows, 1], [1, cols as usize])
                } else {
                    return Err(bad());
                };
                let per = size(n[0], n[1], if f32 { 4 } else { 2 })?;
                let scale = Scales { data: part(mapped(&sname)?, e, per, &sname)?, f32, of, cols: n[1] as usize };
                Ok(Self { data: part(data, e, size(rows, cols, 1)?, full)?, scale: Some(scale), lazy: None, cols: cols as usize })
            }
            other => Err(format!("weight '{full}' has dtype {other}, expected BF16 or F8_E4M3")),
        }
    }

    fn is_fp8(&self) -> bool {
        self.scale.is_some()
    }

    /// FP8 with a scale for each block, the one form the card expands by itself.
    fn in_blocks(&self) -> bool {
        self.scale.is_some_and(|s| s.of == [BLOCK, BLOCK])
    }

    /// Row `r` as exact f32 values. Returns `false` when the row holds a NaN code.
    #[inline]
    fn row_f32(&self, r: usize, lut: &[f32; 256], out: &mut [f32]) -> bool {
        debug_assert_eq!(out.len(), self.cols);
        if let Some(lazy) = self.lazy {
            // the decoder's values before any rounding to BF16 (one quantisation step: the
            // file's, then the FP8 one); a row the decoder refuses is reported like a NaN row
            return lazy.try_rows_f32(r as u64, r as u64 + 1, out).is_ok()
                && out.iter().all(|v| !v.is_nan());
        }
        match self.scale {
            None => {
                let row = &self.data[r * self.cols * 2..(r + 1) * self.cols * 2];
                for (o, &ch) in out.iter_mut().zip(row.as_chunks::<2>().0) {
                    *o = bf16_to_f32(u16::from_le_bytes(ch));
                }
                true
            }
            Some(sc) => {
                let q = &self.data[r * self.cols..(r + 1) * self.cols];
                let first = r / sc.of[0] * sc.cols;
                let mut nan = false;
                for (b, (qb, ob)) in q.chunks(sc.of[1]).zip(out.chunks_mut(sc.of[1])).enumerate() {
                    let s = sc.at(first + b);
                    for (o, &c) in ob.iter_mut().zip(qb) {
                        nan |= (c & 0x7F) == 0x7F;
                        *o = lut[c as usize] * s;
                    }
                }
                !nan
            }
        }
    }
}

/// How the rows of one device matrix `{K, N}` (HF `[N, K]`) come from the checkpoint.
enum Layout<'a> {
    /// device row `n` = row `map[n].1` of `srcs[map[n].0]`
    Rows {
        srcs: Vec<Src<'a>>,
        map: Vec<(u32, u32)>,
    },
    /// device row `n` = row `n` of every block, concatenated (the MoE wide `W_down`)
    Blocks { srcs: Vec<Src<'a>> },
}

/// Use the very same block boundaries and scale tensor as the matrix packer. In particular,
/// a partial final block does not shrink all preceding blocks.
// TODO(rusty-bends-overhaul): every value in a KV bound uses the scale of its checkpoint block.
pub(crate) fn fp8_value_bounds(
    store: &SafetensorsStore,
    name: &str,
    input_norm: &[f32],
    heads: u64,
    width: u64,
) -> Result<Vec<f32>, String> {
    let rows = heads.checked_mul(width).ok_or("V projection row count overflow")?;
    let src = Src::of(store, name, None, rows, input_norm.len() as u64)?;
    let scales = src.scale.ok_or_else(|| format!("expected FP8 scales for '{name}'"))?;
    let [br, bc] = scales.of;
    let count = scales.data.len() / if scales.f32 { 4 } else { 2 };
    let values: Vec<_> = (0..count).map(|i| scales.at(i)).collect();
    crate::engine::qwen3::kv8::analytical_v_bounds_block_fp8(
        input_norm, src.data, &values, heads, width, br, bc,
    )
}

struct MatPlan<'a> {
    n: usize,
    k: usize,
    layout: Layout<'a>,
}

impl MatPlan<'_> {
    fn any_fp8(&self) -> bool {
        match &self.layout {
            Layout::Rows { srcs, .. } | Layout::Blocks { srcs } => srcs.iter().any(Src::is_fp8),
        }
    }

    #[inline]
    fn row_f32(&self, n: usize, lut: &[f32; 256], out: &mut [f32]) -> bool {
        match &self.layout {
            Layout::Rows { srcs, map } => {
                let (s, r) = map[n];
                srcs[s as usize].row_f32(r as usize, lut, out)
            }
            Layout::Blocks { srcs } => {
                let mut ok = true;
                let mut off = 0usize;
                for s in srcs {
                    ok &= s.row_f32(n, lut, &mut out[off..off + s.cols]);
                    off += s.cols;
                }
                ok
            }
        }
    }
}

/// The scale of one output channel (a device row) from its largest magnitude.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowScale {
    /// The smallest power of two that puts the row on the grid: the dequantising multiply is
    /// exact.
    Pow2,
    /// The row's `amax / 240`: its largest weight sits on the grid's top code.
    Amax,
}

impl RowScale {
    fn of(self, amax: f32) -> f32 {
        // (a row of zeros, or of weights too small to count, keeps scale 1)
        match (weight_scale_quotient(amax), self) {
            (None, _) => 1.0,
            (Some(q), Self::Pow2) => pow2_ceil(q),
            (Some(q), Self::Amax) => q,
        }
    }
}

/// Counters of one load (reported by the engine after the upload).
#[derive(Debug, Clone, Copy, Default)]
pub struct PackStats {
    pub fp8_matrices: usize,
    pub fp8_from_cache: usize,
    pub fp8_codes: u64,
    pub dequantised_matrices: usize,
    pub pack_seconds: f64,
}

/// Runs `f(row, row bytes, scratch) -> per-row value` over the rows of a matrix on the
/// worker threads; `false` from any row aborts with an error naming NaN codes.
fn par_rows<F>(
    threads: usize,
    plan: &MatPlan<'_>,
    row_bytes: usize,
    dst: &mut [u8],
    per_row: &mut [f32],
    f: F,
) -> bool
where
    F: Fn(usize, &mut [u8], &mut [f32]) -> (f32, bool) + Sync,
{
    let n = plan.n;
    let threads = threads.clamp(1, n.max(1));
    let rows_per = n.div_ceil(threads);
    let mut all_ok = true;
    if crate::threads::scope(|s| {
        let mut handles = Vec::new();
        for (ti, (dchunk, pchunk)) in dst
            .chunks_mut(rows_per * row_bytes)
            .zip(per_row.chunks_mut(rows_per))
            .enumerate()
        {
            let f = &f;
            let k = plan.k;
            handles.push(s.spawn(move || {
                let mut scratch = vec![0.0f32; k];
                let mut ok = true;
                for (i, (drow, p)) in dchunk
                    .chunks_mut(row_bytes)
                    .zip(pchunk.iter_mut())
                    .enumerate()
                {
                    let (v, row_ok) = f(ti * rows_per + i, drow, &mut scratch);
                    *p = v;
                    ok &= row_ok;
                }
                ok
            }));
        }
        for h in handles {
            all_ok &= crate::threads::wait(h).unwrap_or(false);
        }
    }).is_err() {
        return false;
    }
    all_ok
}

/// A planned matrix as bf16 (an FP8 source dequantised, round to nearest even).
fn dequantise(threads: usize, lut: &[f32; 256], name: &str, plan: &MatPlan<'_>) -> Result<Vec<u8>, String> {
    let (n, k) = (plan.n, plan.k);
    let mut out = vec![0u8; n * k * 2];
    let mut unused = vec![0.0f32; n];
    let ok = par_rows(threads, plan, k * 2, &mut out, &mut unused, |row, dst, scratch| {
        let ok = plan.row_f32(row, lut, scratch);
        for (d, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(scratch.iter()) {
            *d = f32_to_bf16_rne(v).to_le_bytes();
        }
        (0.0, ok)
    });
    if !ok {
        return Err(format!("NaN FP8 codes in the checkpoint rows of {name}"));
    }
    Ok(out)
}

/// The threads that make weights from a checkpoint.
fn pack_threads() -> usize {
    thread::available_parallelism().map_or(8, |n| n.get()).clamp(1, 32)
}

/// The weights `[rows, cols]` of the checkpoint's matrix `full` in BF16, for a loader that takes whole
/// matrices: the file's own bytes, or the values of its FP8 codes, rounded to nearest even.
// TODO(rusty-bends-overhaul): borrowed bytes are a slice of the mapped file, `2 * rows * cols` of them.
pub(crate) fn matrix_bf16<'a>(store: &'a SafetensorsStore, full: &str, [rows, cols]: [u64; 2]) -> Result<Cow<'a, [u8]>, String> {
    let src = Src::of(store, full, None, rows, cols)?;
    if !src.is_fp8() && src.lazy.is_none() {
        return Ok(Cow::Borrowed(src.data));
    }
    let map = (0..rows as u32).map(|r| (0, r)).collect();
    let plan = MatPlan { n: rows as usize, k: cols as usize, layout: Layout::Rows { srcs: vec![src], map } };
    crate::safetensors::advise_sequential(src.data);
    let made = dequantise(pack_threads(), &decode_lut(), full, &plan);
    crate::safetensors::advise_dontneed(src.data);
    made.map(Cow::Owned)
}

/// Whether a checkpoint whose configuration names a quantisation is one a loader of [`matrix_bf16`]
/// reads: `matrices` (`(name, rows, columns)`) are BF16 or FP8 with usable scales. Reads no weight.
// TODO(rusty-bends-overhaul): every matrix the load asks for later is of the forms admitted here.
pub(crate) fn check_matrices(store: &SafetensorsStore, matrices: impl IntoIterator<Item = (String, [u64; 2])>) -> Result<(), String> {
    matrices.into_iter().try_for_each(|(full, [rows, cols])| Src::of(store, &full, None, rows, cols).map(drop))
}

/// Packer extension for FP8 checkpoints / FP8 device weights / MoE wide MLPs (module docs).
pub struct ExtPacker<'a> {
    store: &'a SafetensorsStore,
    spec: &'a ModelSpec,
    act: BTreeMap<String, ActScale>,
    cache_dir: Option<PathBuf>,
    threads: usize,
    lut: [f32; 256],
    /// The load's graphs read routed experts as FP8 codes with a scale a row, whatever the family
    /// (`with_fp8_experts`). They are converted at each load: a cache of them would be as large as
    /// the checkpoint.
    fp8_experts: bool,
    /// per-channel scales of the matrix quantised last, for the `<W>_scale` request that follows
    memo: RefCell<Option<(String, Vec<f32>)>>,
    stats: RefCell<PackStats>,
    /// Mapped cache files whose bytes were handed out by `pack`: append-only, unmapped on drop.
    maps: RefCell<Vec<crate::safetensors::MappedShard>>,
    /// The cache directory holds a matrix of other weights: this load adds nothing to it.
    foreign_cache: Cell<bool>,
    /// The cache files this load took a matrix from, or wrote one into: name, size and
    /// modification time of each, as they were when the load used them.
    cache_used: RefCell<std::collections::BTreeSet<String>>,
}

/// The four GEMM input sites of a decoder layer.
pub const LAYER_SITES: [&str; 4] = ["h", "core", "h2", "m"];

/// The activation cast exponents of layer `l` ([`LAYER_SITES`] order).
pub(crate) fn layer_act(act: &BTreeMap<String, ActScale>, l: usize) -> Result<[i32; 4], String> {
    let mut k = [0; 4];
    for (slot, s) in k.iter_mut().zip(LAYER_SITES) {
        let site = format!("L{l}_{s}");
        *slot = act
            .get(&site)
            .ok_or_else(|| format!("activation-scale table has no site {site}"))?
            .k;
    }
    Ok(k)
}

/// Loads a calibration table and checks that it is this model's: exactly the sites
/// `L<l>_{h, core, h2, m}` of its layers must be present.
pub fn load_act_table(path: &Path, spec: &ModelSpec) -> Result<BTreeMap<String, ActScale>, String> {
    without_kept(path, load_act_table_kept(path, spec)?)
}

fn without_kept(path: &Path, table: ActSites) -> Result<BTreeMap<String, ActScale>, String> {
    match table {
        (act, kept) if kept.is_empty() => Ok(act),
        (_, kept) => Err(format!(
            "{} keeps the matrices of {kept:?} in BF16, which this engine cannot do",
            path.display()
        )),
    }
}

/// [`load_act_table`] for an engine that can keep matrices in BF16: the table and the sites it
/// keeps, a feed-forward block by its `h2` (`ModelSpec::bf16_sites`).
pub fn load_act_table_kept(path: &Path, spec: &ModelSpec) -> Result<(BTreeMap<String, ActScale>, BTreeSet<String>), String> {
    checked_table(path, spec, load_act_sites(path))
}

type ActSites = (BTreeMap<String, ActScale>, BTreeSet<String>);
const Q3_SOURCE: &str = "# qwen3-direct-source";

/// The checkpoint and cast layout at the start of a Direct Qwen3 calibration.
#[derive(PartialEq)]
pub struct Q3Source(String);

impl Q3Source {
    /// Bump the layout version if the cast sites or their scale convention change.
    pub fn of(dir: &Path) -> std::io::Result<Self> {
        let mut h = crate::synapse::recipe_cache::Sha256::new();
        h.update_str("qwen3-direct-bf16-to-fp8-sites-v1");
        crate::checkpoint_id::hash_checkpoint(&mut h, dir)?;
        Ok(Self(h.finalize_hex()))
    }

    /// Never label measurements made before a checkpoint replacement with its new identity.
    pub fn store(
        &self, dir: &Path, path: &Path, scales: &BTreeMap<String, ActScale>, kept: &BTreeSet<String>, framing: &str,
    ) -> std::io::Result<()> {
        if *self != Self::of(dir)? {
            return Err(std::io::Error::other("checkpoint changed during FP8 calibration"));
        }
        let header = format!("{Q3_SOURCE} {}\n", self.0);
        crate::fp8::store_act_scales_with_header(path, scales, kept, framing, &header)
    }
}

/// Read the original site names for calibration comparisons. Older, untagged tables remain usable.
// TODO(rusty-bends-overhaul): tagged scales belong to the checkpoint and cast layout being loaded.
pub fn read_q3_sites(path: &Path, dir: &Path) -> std::io::Result<ActSites> {
    crate::fp8::read_act_sites(path, |text| {
        let mut tags = text.lines().filter_map(|line| line.trim().strip_prefix(Q3_SOURCE));
        if let Some(source) = tags.next() {
            if tags.next().is_some() || source.strip_prefix(' ') != Some(Q3Source::of(dir)?.0.as_str()) {
                return Err(std::io::Error::other("activation table belongs to a different checkpoint or layout, or has an invalid source header"));
            }
        }
        Ok(())
    })
}

pub(crate) fn q3_scales(path: &Path, dir: &Path, spec: &ModelSpec) -> Result<ActSites, String> {
    let (act, kept) = checked_table(path, spec, read_q3_sites(path, dir))?;
    if spec.is_moe() && !kept.is_empty() {
        return Err(format!("{} keeps feed-forward blocks in BF16, which a model with routed experts cannot do", path.display()));
    }
    if let Some(site) = kept.iter().find(|s| !s.ends_with("_h2")) {
        return Err(format!("{} keeps site {site} in BF16; this engine keeps only whole feed-forward blocks", path.display()));
    }
    Ok((act, kept))
}

/// The check that a Direct load of the checkpoint in `dir` makes of its table, for one that is to be kept.
// TODO(rusty-bends-overhaul): a table passes exactly if the loader of its family takes its sites.
pub(crate) fn check_direct_table(path: &Path, dir: &Path, spec: &ModelSpec) -> Result<(), String> {
    use crate::model_spec::ModelFamily::{Gemma4, MuseGlimmer, Qwen4Moe};
    // (the Direct engines of the Qwen families run experts routed only)
    let routed = ModelSpec { moe_routed: spec.is_moe(), ..spec.clone() };
    match spec.family {
        MuseGlimmer => load_act_table(path, spec).map(drop),
        Gemma4 => load_act_table_kept(path, spec).map(drop),
        Qwen4Moe => load_act_table_kept(path, &routed).map(drop),
        _ => q3_scales(path, dir, &routed).map(drop),
    }
}

thread_local! {
    /// The tables a plan on this thread takes as made ([`with_tables_to_come`]).
    static TO_COME: RefCell<BTreeSet<PathBuf>> = const { RefCell::new(BTreeSet::new()) };
}

/// `plan` as it is once the missing `tables` are measured, for memory plans before a first calibration.
/// Every matrix counts as FP8: a table that then keeps feed-forward blocks in BF16 needs more memory,
/// which the plan of the load itself counts.
// TODO(rusty-bends-overhaul): only a named table that does not exist is taken as made, on this thread and
// until `plan` returns or panics. A load never runs inside.
pub fn with_tables_to_come<T>(tables: impl IntoIterator<Item = PathBuf>, plan: impl FnOnce() -> T) -> T {
    struct Back(BTreeSet<PathBuf>);
    impl Drop for Back {
        fn drop(&mut self) {
            TO_COME.replace(std::mem::take(&mut self.0));
        }
    }
    let before = TO_COME.with_borrow(BTreeSet::clone);
    let all = before.iter().cloned().chain(tables).collect();
    let _back = Back(before);
    TO_COME.replace(all);
    plan()
}

/// A table with every site of `spec` and no block in BF16.
fn table_to_come(spec: &ModelSpec) -> ActSites {
    let down = if spec.is_moe() { crate::engine::moe::down_site(spec) } else { "m" };
    let sites = (0..spec.n_layers).flat_map(|l| ["h", "core", "h2", down].map(|s| (format!("L{l}_{s}"), ActScale { k: 0, amax: 1.0, rms: 1.0 })));
    (sites.collect(), BTreeSet::new())
}

fn checked_table(path: &Path, spec: &ModelSpec, table: std::io::Result<ActSites>) -> Result<ActSites, String> {
    let table = match table {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && TO_COME.with_borrow(|t| t.contains(path)) => Ok(table_to_come(spec)),
        table => table,
    };
    let (act, sites) = table.map_err(|e| {
        format!(
            "FP8 weights need this model's activation-scale table: cannot read {} ({e}). \
             Create it with `gaudium --fp8-calibrate` (a BF16-graph prefill pass over a few prompts).",
            path.display()
        )
    })?;
    let down = if spec.is_moe() {
        crate::engine::moe::down_site(spec)
    } else {
        "m"
    };
    for l in 0..spec.n_layers {
        for s in ["h", "core", "h2", down] {
            let site = format!("L{l}_{s}");
            if !act.contains_key(&site) {
                return Err(format!(
                    "{} is not this model's activation-scale table: site {site} is missing ({} sites, {} layers)",
                    path.display(),
                    act.len(),
                    spec.n_layers
                ));
            }
        }
    }
    let foreign = format!("L{}_h", spec.n_layers);
    if act.contains_key(&foreign) {
        return Err(format!(
            "{} is not this model's activation-scale table: it has sites of more than {} layers",
            path.display(),
            spec.n_layers
        ));
    }
    // TODO(rusty-bends-overhaul): every kept site names matrices of this model's layers.
    let mut kept = BTreeSet::new();
    for site in &sites {
        kept.insert(match split_layer_name(site) {
            Some((Some(l), s)) if MLP_SITES.contains(&s) => format!("L{l}_h2"),
            Some((Some(l), s @ ("h" | "core"))) => format!("L{l}_{s}"),
            Some((Some(l), "me")) if spec.family == crate::model_spec::ModelFamily::Qwen4Moe && spec.moe_routed => format!("L{l}_me"),
            _ => return Err(format!("{} keeps site {site} in BF16; only its h, core, routed expert (me) and feed-forward sites can stay in it", path.display())),
        });
    }
    Ok((act, kept))
}

/// Refuses a Qwen4 table without the sites of the routed experts (`L<l>_h2` and `L<l>_me`), for an
/// engine that gives them scales from the table. The Direct engine scales their rows as they run.
pub fn require_expert_sites(act: &BTreeMap<String, ActScale>, spec: &ModelSpec, path: &Path) -> Result<(), String> {
    let missing = (0..spec.n_layers).flat_map(|l| ["h2", "me"].map(|s| format!("L{l}_{s}"))).find(|site| !act.contains_key(site));
    missing.map_or(Ok(()), |site| {
        Err(format!(
            "{} is not a Qwen4 routed-FP8 activation-scale table: site {site} is missing ({} sites, {} layers). \
             Re-run `gaudium --fp8-calibrate` on the graph engine to record per-expert intermediate maxima.",
            path.display(),
            act.len(),
            spec.n_layers
        ))
    })
}

/// Loads a Qwen4 hybrid-MoE calibration table and verifies that no foreign layer `>= spec.n_layers`
/// appears. Accepts both full `--fp8-calibrate` tables and minimal routed-MoE tables. With the sites
/// of the experts it keeps in BF16; the dense matrices are BF16 whatever the table says of them.
pub fn load_hybrid_moe_act_table(
    path: &Path,
    spec: &ModelSpec,
) -> Result<(BTreeMap<String, ActScale>, BTreeSet<String>), String> {
    let (act, mut kept) = load_act_sites(path).map_err(|e| {
        format!(
            "Qwen4 hybrid-MoE FP8 activation-scale table: cannot read {} ({e}). \
             Create it with `gaudium --fp8-calibrate`.",
            path.display()
        )
    })?;
    for s in ["h", "h2", "me"] {
        let foreign = format!("L{}_{s}", spec.n_layers);
        if act.contains_key(&foreign) {
            return Err(format!(
                "{} is not this model's activation-scale table: it has sites of more than {} layers",
                path.display(),
                spec.n_layers
            ));
        }
    }
    kept.retain(|s| s.ends_with("_me"));
    Ok((act, kept))
}

impl<'a> ExtPacker<'a> {
    /// `act`: the calibration table (empty for BF16 graphs); `cache_dir`: optional directory of
    /// quantised matrices (`<tensor>.w8` + `<tensor>.scale`, device row layout).
    pub fn new(
        store: &'a SafetensorsStore,
        spec: &'a ModelSpec,
        act: BTreeMap<String, ActScale>,
        cache_dir: Option<PathBuf>,
    ) -> Self {
        let threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 16);
        Self {
            store,
            spec,
            act,
            cache_dir,
            threads,
            lut: decode_lut(),
            fp8_experts: false,
            memo: RefCell::new(None),
            stats: RefCell::new(PackStats::default()),
            maps: RefCell::new(Vec::new()),
            foreign_cache: Cell::new(false),
            cache_used: RefCell::new(std::collections::BTreeSet::new()),
        }
    }

    /// For a load whose graphs read the routed experts in FP8 wherever the model's precision has
    /// them so (`ModelSpec::has_fp8_moe`). The stock graphs do that for Qwen4 alone.
    // TODO(rusty-bends-overhaul): a load packs its experts in the format its graphs read.
    pub(crate) fn with_fp8_experts(mut self) -> Self {
        self.fp8_experts = self.spec.moe_routed && self.spec.has_fp8_moe();
        self
    }

    pub fn stats(&self) -> PackStats {
        *self.stats.borrow()
    }

    /// Notes the two cache files of matrix `name` as this load used them.
    fn note_cache_files(&self, dir: &Path, name: &str) {
        for ext in ["w8", "scale"] {
            let file = format!("{name}.{ext}");
            let md = std::fs::metadata(dir.join(&file)).ok();
            let mtime = md
                .as_ref()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            self.cache_used.borrow_mut().insert(format!(
                "{file}:{}:{mtime}",
                md.as_ref().map_or(0, |m| m.len())
            ));
        }
    }

    /// What this load's FP8 matrices came from, for the identity of the engine it loads: the
    /// number of cache files it used and a digest of their names, sizes and modification
    /// times (`none` for a load without a cache directory, whose matrices are quantised from
    /// the checkpoint every time). A cached matrix is uploaded as it is found, so another file
    /// under the same name is another engine.
    pub fn cache_files_id(&self) -> String {
        let used = self.cache_used.borrow();
        if used.is_empty() {
            return "none".into();
        }
        let text: Vec<&str> = used.iter().map(String::as_str).collect();
        let d = crate::cache_ram::digest128(text.join(",").as_bytes());
        format!("{}:{:016x}{:016x}", used.len(), d[0], d[1])
    }

    /// One line on what this load packed (verbose loads).
    pub fn log_summary(&self, verbose: bool) {
        let st = self.stats();
        if !verbose || (st.fp8_matrices == 0 && st.dequantised_matrices == 0) {
            return;
        }
        eprintln!(
            "[gaudium] weight packer: {} FP8 matrices ({:.2} G codes, {} from the cache{}), {} block-FP8 matrices dequantised to BF16; {:.1} s of host packing on {} threads",
            st.fp8_matrices,
            st.fp8_codes as f64 / 1e9,
            st.fp8_from_cache,
            match &self.cache_dir {
                Some(d) => format!(" {}", d.display()),
                None => String::new(),
            },
            st.dequantised_matrices,
            st.pack_seconds,
            self.threads
        );
    }

    fn src(&self, full: &str, rows: u64, cols: u64) -> Result<Src<'a>, String> {
        Src::of(self.store, full, None, rows, cols)
    }

    /// Expert `e`'s matrix `[rows, cols]` of the fused 3-D checkpoint tensor `full`
    /// `[NE, rows, cols]` (module docs), as a source of its own.
    fn src_expert(&self, full: &str, e: u64, rows: u64, cols: u64) -> Result<Src<'a>, String> {
        Src::of(self.store, full, Some((e, self.spec.n_experts)), rows, cols)
    }

    /// Whether layer prefix `lp`'s routed experts are stored as the fused 3-D tensors.
    fn fused_experts(&self, lp: &str) -> bool {
        self.store
            .get(&format!("{lp}mlp.experts.gate_up_proj"))
            .is_ok()
    }

    /// Expert `e`'s `gate_proj` or `up_proj` rows `[EF, H]` of layer prefix `lp`: a source and the
    /// source row the projection starts at (`0`, or `EF` for the up rows of a fused tensor).
    fn expert_gate_up(&self, lp: &str, e: u64, pj: &str) -> Result<(Src<'a>, u32), String> {
        let (hid, ef) = (self.spec.hidden, self.spec.moe_intermediate);
        if self.fused_experts(lp) {
            let s = self.src_expert(&format!("{lp}mlp.experts.gate_up_proj"), e, 2 * ef, hid)?;
            Ok((s, if pj == "up_proj" { ef as u32 } else { 0 }))
        } else {
            Ok((self.src(&format!("{lp}mlp.experts.{e}.{pj}.weight"), ef, hid)?, 0))
        }
    }

    /// Expert `e`'s `down_proj` `[H, EF]` of layer prefix `lp`.
    fn expert_down(&self, lp: &str, e: u64) -> Result<Src<'a>, String> {
        let (hid, ef) = (self.spec.hidden, self.spec.moe_intermediate);
        if self.fused_experts(lp) {
            self.src_expert(&format!("{lp}mlp.experts.down_proj"), e, hid, ef)
        } else {
            self.src(&format!("{lp}mlp.experts.{e}.down_proj.weight"), hid, ef)
        }
    }

    /// The checkpoint rows behind device matrix `L<l>_<what>` (the BF16 packer's row layouts).
    fn plan(&self, l: usize, what: &str, chunked_attn: bool) -> Result<MatPlan<'a>, String> {
        let m = self.spec;
        let lp = format!("{}layers.{l}.", m.text_prefix);
        let hid = m.hidden;
        let attn = m.is_full_attention_layer(l);
        let ident = |name: String, n: u64, k: u64| -> Result<MatPlan<'a>, String> {
            let s = self.src(&name, n, k)?;
            Ok(MatPlan {
                n: n as usize,
                k: k as usize,
                layout: Layout::Rows {
                    srcs: vec![s],
                    map: (0..n as u32).map(|i| (0, i)).collect(),
                },
            })
        };
        let moe = m.is_moe();
        match what {
            // routed form: the device MLP is the shared expert alone
            "W_gate" if moe && m.moe_routed => ident(
                format!("{lp}mlp.shared_expert.gate_proj.weight"),
                m.shared_expert_intermediate,
                hid,
            ),
            "W_up" if moe && m.moe_routed => ident(
                format!("{lp}mlp.shared_expert.up_proj.weight"),
                m.shared_expert_intermediate,
                hid,
            ),
            "W_down" if moe && m.moe_routed => ident(
                format!("{lp}mlp.shared_expert.down_proj.weight"),
                hid,
                m.shared_expert_intermediate,
            ),
            // routed form, stacked experts {H, 2 EF, NE}: per expert the gate rows, then the up rows
            "EW12" if moe => {
                let (ne, ef) = (m.n_experts, m.moe_intermediate);
                let mut srcs = Vec::with_capacity(2 * ne as usize);
                let mut map = Vec::with_capacity((2 * ne * ef) as usize);
                for e in 0..ne {
                    for (j, pj) in ["gate_proj", "up_proj"].iter().enumerate() {
                        let (s, r0) = self.expert_gate_up(&lp, e, pj)?;
                        srcs.push(s);
                        for i in 0..ef as u32 {
                            map.push(((2 * e) as u32 + j as u32, r0 + i));
                        }
                    }
                }
                Ok(MatPlan {
                    n: (2 * ne * ef) as usize,
                    k: hid as usize,
                    layout: Layout::Rows { srcs, map },
                })
            }
            // routed form, stacked experts {EF, H, NE}: per expert its down matrix [H][EF]
            "EW3" if moe => {
                let (ne, ef) = (m.n_experts, m.moe_intermediate);
                let mut srcs = Vec::with_capacity(ne as usize);
                let mut map = Vec::with_capacity((ne * hid) as usize);
                for e in 0..ne {
                    srcs.push(self.expert_down(&lp, e)?);
                    for r in 0..hid as u32 {
                        map.push((e as u32, r));
                    }
                }
                Ok(MatPlan {
                    n: (ne * hid) as usize,
                    k: ef as usize,
                    layout: Layout::Rows { srcs, map },
                })
            }
            "W_gate" | "W_up" if moe => {
                let pj = if what == "W_gate" {
                    "gate_proj"
                } else {
                    "up_proj"
                };
                let (ne, ef, sf) = (m.n_experts, m.moe_intermediate, m.shared_expert_intermediate);
                let n = crate::engine::moe::wide_inter(m);
                let mut srcs = Vec::with_capacity(ne as usize + 1);
                let mut map = Vec::with_capacity(n as usize);
                for e in 0..ne {
                    let (s, r0) = self.expert_gate_up(&lp, e, pj)?;
                    srcs.push(s);
                    for i in 0..ef as u32 {
                        map.push((e as u32, r0 + i));
                    }
                }
                // the shared expert's block (none when the model has no shared expert)
                if sf > 0 {
                    srcs.push(self.src(&format!("{lp}mlp.shared_expert.{pj}.weight"), sf, hid)?);
                    for i in 0..sf as u32 {
                        map.push((ne as u32, i));
                    }
                }
                Ok(MatPlan {
                    n: n as usize,
                    k: hid as usize,
                    layout: Layout::Rows { srcs, map },
                })
            }
            "W_down" if moe => {
                let (ne, sf) = (m.n_experts, m.shared_expert_intermediate);
                let mut srcs = Vec::with_capacity(ne as usize + 1);
                for e in 0..ne {
                    srcs.push(self.expert_down(&lp, e)?);
                }
                if sf > 0 {
                    srcs.push(self.src(&format!("{lp}mlp.shared_expert.down_proj.weight"), hid, sf)?);
                }
                Ok(MatPlan {
                    n: hid as usize,
                    k: crate::engine::moe::wide_inter(m) as usize,
                    layout: Layout::Blocks { srcs },
                })
            }
            "W_gate" => ident(format!("{lp}mlp.gate_proj.weight"), m.intermediate, hid),
            "W_up" => ident(format!("{lp}mlp.up_proj.weight"), m.intermediate, hid),
            "W_down" => ident(format!("{lp}mlp.down_proj.weight"), hid, m.intermediate),
            "W_qkvz" if !attn => {
                let (qkv, z) = (m.gdn_qkv_dim(), m.gdn_v_heads * m.gdn_v_dim);
                let a = self.src(&format!("{lp}linear_attn.in_proj_qkv.weight"), qkv, hid)?;
                let b = self.src(&format!("{lp}linear_attn.in_proj_z.weight"), z, hid)?;
                let mut map: Vec<(u32, u32)> = (0..qkv as u32).map(|i| (0, i)).collect();
                map.extend((0..z as u32).map(|i| (1, i)));
                Ok(MatPlan {
                    n: (qkv + z) as usize,
                    k: hid as usize,
                    layout: Layout::Rows {
                        srcs: vec![a, b],
                        map,
                    },
                })
            }
            "W_o" if !attn => ident(
                format!("{lp}linear_attn.out_proj.weight"),
                hid,
                m.gdn_v_heads * m.gdn_v_dim,
            ),
            "W_qg" if attn => {
                let (nh, dh, qg) = (m.n_heads, m.head_dim, m.qg_dim());
                let s = self.src(&format!("{lp}self_attn.q_proj.weight"), qg, hid)?;
                let mut map = vec![(0u32, 0u32); qg as usize];
                if m.attn_gate {
                    // per-head [Q_h | G_h] -> [Q_0 .. Q_{NH-1} | G_0 .. G_{NH-1}]
                    for h in 0..nh {
                        for c in 0..dh {
                            map[(dh * h + c) as usize] = (0, (2 * dh * h + c) as u32);
                            map[(nh * dh + dh * h + c) as usize] =
                                (0, (2 * dh * h + dh + c) as u32);
                        }
                    }
                } else {
                    for (i, e) in map.iter_mut().enumerate() {
                        *e = (0, i as u32);
                    }
                }
                Ok(MatPlan {
                    n: qg as usize,
                    k: hid as usize,
                    layout: Layout::Rows { srcs: vec![s], map },
                })
            }
            "W_k" if attn => ident(format!("{lp}self_attn.k_proj.weight"), m.kv_dim(), hid),
            "W_v" if attn => {
                let (nkv, dh, kvd) = (m.n_kv_heads, m.head_dim, m.kv_dim());
                let s = self.src(&format!("{lp}self_attn.v_proj.weight"), kvd, hid)?;
                let mut map = vec![(0u32, 0u32); kvd as usize];
                for g in 0..nkv {
                    for c in 0..dh {
                        // [kv8] the cache dtype's V row order (`verified/kv_cache.bend`)
                        let dc = if !chunked_attn {
                            c
                        } else {
                            crate::verified::kv_wv_row(
                                c,
                                dh,
                                crate::engine::qwen3::kv8::trunk_dtype(m),
                            )
                        };
                        map[(g * dh + dc) as usize] = (0, (g * dh + c) as u32);
                    }
                }
                Ok(MatPlan {
                    n: kvd as usize,
                    k: hid as usize,
                    layout: Layout::Rows { srcs: vec![s], map },
                })
            }
            "W_o" if attn => ident(
                format!("{lp}self_attn.o_proj.weight"),
                hid,
                m.n_heads * m.head_dim,
            ),
            _ => Err(format!(
                "no checkpoint layout for layer {l} matrix '{what}' (full attention: {attn})"
            )),
        }
    }

    /// Per-output-channel requantisation of a planned matrix: `(codes [n * k], scales [n])`.
    fn quantise(
        &self,
        name: &str,
        plan: &MatPlan<'_>,
        rule: RowScale,
    ) -> Result<(Vec<u8>, Vec<f32>), String> {
        let (n, k) = (plan.n, plan.k);
        let mut w8 = vec![0u8; n * k];
        let mut scale = vec![1.0f32; n];
        let lut = &self.lut;
        let first_bad = AtomicUsize::new(usize::MAX);
        let ok = par_rows(self.threads, plan, k, &mut w8, &mut scale, |row, dst, scratch| {
            // (the largest magnitude of a row with an infinite or NaN weight is that weight)
            let read = plan.row_f32(row, lut, scratch);
            let top = amax(scratch);
            let ok = read && top.is_finite();
            if !ok {
                first_bad.fetch_min(row, Ordering::Relaxed);
            }
            let s = rule.of(top);
            encode(scratch, 1.0 / s, dst);
            (s, ok)
        });
        if !ok {
            let row = first_bad.into_inner();
            return Err(format!("{name}: row {row} of {n} holds an infinite or NaN weight in the checkpoint"));
        }
        Ok((w8, scale))
    }

    /// Whether cached `codes` and `scale` are what this load would make of the planned matrix, by two
    /// of its rows. The files are named after the tensor alone, so a directory may hold those of
    /// another checkpoint, whose every matrix looks alike but for the numbers.
    // TODO(rusty-bends-overhaul): a matrix whose sampled rows differ is never handed out.
    fn made_here(&self, plan: &MatPlan<'_>, rule: RowScale, codes: &[u8], scale: &[f32]) -> bool {
        let (mut row, mut want) = (vec![0.0f32; plan.k], vec![0u8; plan.k]);
        // (files of an earlier version may hold a scale of 0 for a dead channel)
        scale.iter().all(|s| s.is_normal() && *s > 0.0) && [plan.n / 3, plan.n * 2 / 3].into_iter().all(|n| {
            let read = plan.row_f32(n, &self.lut, &mut row);
            let s = rule.of(amax(&row));
            encode(&row, 1.0 / s, &mut want);
            read && scale[n].to_bits() == s.to_bits() && codes[n * plan.k..][..plan.k] == want
        })
    }

    /// The experts of layer `l`'s packed stacked matrix `key` (`EW12` / `EW3`) as the checkpoint
    /// holds them, in the stacked order: one source matrix after the other, each with its codes
    /// and its scales. Refuses a source that is not block-scaled FP8 or holds a NaN code.
    fn packed_sources(&self, l: usize, key: &str) -> Result<Vec<Src<'a>>, String> {
        let m = self.spec;
        let (hid, ef) = (m.hidden, m.moe_intermediate);
        let (kinds, rows, cols): (&[&str], u64, u64) = match key {
            "EW12" => (&["gate_proj", "up_proj"], ef, hid),
            _ => (&["down_proj"], hid, ef),
        };
        let lp = format!("{}layers.{l}.", m.text_prefix);
        if self.fused_experts(&lp) {
            // one fused source per expert: its gate rows then its up rows are the codes of the
            // two per-expert matrices laid end to end, and so are its scale rows when no scale
            // block straddles the two
            let (full, rows) = match key {
                "EW12" => (format!("{lp}mlp.experts.gate_up_proj"), 2 * ef),
                _ => (format!("{lp}mlp.experts.down_proj"), hid),
            };
            if key == "EW12" && !(ef as usize).is_multiple_of(BLOCK) {
                return Err(format!(
                    "'{full}': the packed expert tier needs an expert width that is a multiple of {BLOCK} (got {ef})"
                ));
            }
            let mut v = Vec::with_capacity(m.n_experts as usize);
            for e in 0..m.n_experts {
                let s = self.src_expert(&full, e, rows, cols)?;
                if !s.in_blocks() {
                    return Err(format!(
                        "'{full}' is not block-scaled FP8: the packed expert tier keeps the checkpoint's FP8 codes (--moe-cache-tier slots serves this checkpoint)"
                    ));
                }
                v.push(s);
            }
            return Ok(v);
        }
        let mut v = Vec::new();
        for e in 0..m.n_experts {
            for pj in kinds {
                let full = format!("{lp}mlp.experts.{e}.{pj}.weight");
                let s = self.src(&full, rows, cols)?;
                if !s.in_blocks() {
                    return Err(format!(
                        "'{full}' is not block-scaled FP8: the packed expert tier keeps the checkpoint's FP8 codes (--moe-cache-tier slots serves this checkpoint)"
                    ));
                }
                v.push(s);
            }
        }
        Ok(v)
    }

    /// The codes of a packed stacked expert matrix (`L<l>_EQ12`, `L<l>_EQ3`) as parts laid end to
    /// end, straight from the mapped checkpoint; `None` for every other tensor.
    pub fn packed_parts(&self, name: &str) -> Result<Option<Vec<&'a [u8]>>, String> {
        let Some((Some(l), suffix)) = split_layer_name(name) else {
            return Ok(None);
        };
        let Some((key, ..)) = crate::engine::moe_pack::PACKED_KEYS.into_iter().find(|k| k.1 == suffix) else {
            return Ok(None);
        };
        let parts: Vec<&'a [u8]> = self.packed_sources(l, key)?.iter().map(|s| s.data).collect();
        // the load-time expansion refuses a NaN code (exponent and mantissa all ones); so does this
        let nan = parts.iter().any(|p| p.chunks(4096).any(|c| c.iter().fold(false, |a, &b| a | (b & 0x7f == 0x7f))));
        if nan {
            return Err(format!("NaN FP8 codes in the checkpoint rows of {name}"));
        }
        Ok(Some(parts))
    }

    /// The FP8 codes and scales of `name`, from the cache directory when it holds them.
    ///
    /// A cached matrix is mapped, not read: its codes stay in the page cache until the upload
    /// copies them into staging memory.
    fn fp8_matrix(
        &'a self,
        name: &str,
        plan: &MatPlan<'_>,
    ) -> Result<(Cow<'a, [u8]>, Vec<f32>), String> {
        self.fp8_matrix_as(name, plan, RowScale::Pow2)
    }

    /// [`Self::fp8_matrix`] with the rows' scale rule given (`name` is then also the cache entry
    /// of that rule's codes).
    fn fp8_matrix_as(
        &'a self,
        name: &str,
        plan: &MatPlan<'_>,
        rule: RowScale,
    ) -> Result<(Cow<'a, [u8]>, Vec<f32>), String> {
        // cache entry name: the routed form's shared-only MLP matrices have their own entries
        let shared_only = self.spec.moe_routed
            && ["_W_gate", "_W_up", "_W_down"]
                .iter()
                .any(|s| name.ends_with(s));
        // [kv8] and so do the V projections of FP8 K/V loads (their rows in the FP8 V order)
        let kv8_rows = crate::verified::kv_is_fp8(crate::engine::qwen3::kv8::trunk_dtype(
            self.spec,
        )) && name.ends_with("_W_v");
        // TODO(rusty-bends-overhaul): such a load neither writes nor reads a cache of its experts.
        let cache_dir = self.cache_dir.as_ref().filter(|_| !(self.fp8_experts && ["_EW12", "_EW3"].iter().any(|s| name.ends_with(s))));
        let entry = if shared_only {
            format!("{name}_shared")
        } else if kv8_rows {
            format!("{name}_kv8")
        } else {
            name.to_owned()
        };
        let name = entry.as_str();
        if let Some(dir) = cache_dir {
            match cache_map_fp8(dir, name, plan.n, plan.k) {
                Ok(Some((map, scale))) if !self.made_here(plan, rule, map.as_bytes(), &scale) => {
                    if !self.foreign_cache.replace(true) {
                        eprintln!(
                            "[gaudium] {} holds the FP8 weights of another checkpoint ({name} differs): this load converts its own and leaves those files as they are. Give each checkpoint its own --fp8-cache directory",
                            dir.display()
                        );
                    }
                }
                Ok(Some((map, scale))) => {
                    let mut st = self.stats.borrow_mut();
                    st.fp8_matrices += 1;
                    st.fp8_from_cache += 1;
                    st.fp8_codes += (plan.n * plan.k) as u64;
                    let (ptr, len) = (map.as_bytes().as_ptr(), map.as_bytes().len());
                    self.maps.borrow_mut().push(map);
                    self.note_cache_files(dir, name);
                    // SAFETY: the mapping's address does not move with the `Vec`, `maps` is
                    // append-only, and it is unmapped only when `self` is dropped, which the
                    // `&'a self` borrow puts after every use of the returned slice.
                    let codes: &'a [u8] = unsafe { std::slice::from_raw_parts(ptr, len) };
                    return Ok((Cow::Borrowed(codes), scale));
                }
                Ok(None) => {}
                Err(e) => return Err(format!("read FP8 cache entry {name}: {e}")),
            }
        }
        let (w8, scale) = self.quantise(name, plan, rule)?;
        if let Some(dir) = cache_dir.filter(|_| !self.foreign_cache.get()) {
            cache_store_fp8(dir, name, &w8, &scale)
                .map_err(|e| format!("write FP8 cache entry {name} in {}: {e}", dir.display()))?;
            // the files a later load will find: this load and that one are the same engine
            self.note_cache_files(dir, name);
        }
        let mut st = self.stats.borrow_mut();
        st.fp8_matrices += 1;
        st.fp8_codes += (plan.n * plan.k) as u64;
        Ok((Cow::Owned(w8), scale))
    }

    /// The checkpoint's `lm_head` `[V, H]` as one planned matrix: device row `v` is the weights of
    /// vocabulary row `v`.
    fn lm_head_plan(&self) -> Result<MatPlan<'a>, String> {
        let (v, h) = (self.spec.vocab, self.spec.hidden);
        let s = self.src("lm_head.weight", v, h)?;
        Ok(MatPlan {
            n: v as usize,
            k: h as usize,
            layout: Layout::Rows {
                srcs: vec![s],
                map: (0..v as u32).map(|i| (0, i)).collect(),
            },
        })
    }

    /// The readout's activation cast scale, from the checkpoint's final norm weight
    /// (`engine/lm_head.rs`: the norm bounds its own output, so no table entry is read).
    fn lm_head_cast(&self) -> Result<ActScale, String> {
        let (full, want_len, hidden, norm_plus1) =
            if self.spec.family == crate::model_spec::ModelFamily::Qwen4Moe {
                let q4 = self
                    .spec
                    .qwen4
                    .as_ref()
                    .ok_or_else(|| "FP8 readout: Qwen4Moe spec missing qwen4 metadata".to_owned())?;
                let rw = crate::verified::q4_hc_stream_dim(q4.hc_count, self.spec.hidden)
                    .ok_or_else(|| {
                        format!(
                            "FP8 readout: hyper-connection width overflow: {} * {}",
                            q4.hc_count, self.spec.hidden
                        )
                    })?;
                // Qwen4's final hyper-connection mixer normalises each H-wide stream independently
                // with zero-centred RMSNorm (1 + w), gates each element by sigmoid in (0, 1), and
                // averages across S streams (`qwen4/ref_twin.rs`), so |h_final[c]| <= sqrt(H) * max_i |1 + w_i|.
                (
                    format!("{}hyper_connection_mixer.hc_norm.weight", self.spec.text_prefix),
                    rw,
                    self.spec.hidden as usize,
                    true,
                )
            } else {
                (
                    format!("{}norm.weight", self.spec.text_prefix),
                    self.spec.hidden,
                    self.spec.hidden as usize,
                    self.spec.norm_plus1,
                )
            };
        let t = self
            .store
            .get(&full)
            .map_err(|e| format!("missing safetensors weight '{full}': {e}"))?;
        if t.shape != [want_len] {
            return Err(format!(
                "weight '{full}' has shape {:?}, expected [{want_len}]",
                t.shape
            ));
        }
        let bytes = self
            .store
            .tensor_data(&full)
            .map_err(|e| format!("read '{full}': {e}"))?;
        let w: Vec<f32> = match t.dtype.as_str() {
            "BF16" => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                .collect(),
            "F32" => bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
            other => {
                return Err(format!("weight '{full}' has dtype {other}, expected BF16 or F32"));
            }
        };
        crate::engine::lm_head::cast_scale_for_hidden(&w, hidden, norm_plus1)
    }

    /// The FP8 readout's device tensors (`engine/lm_head.rs`): the codes of the `lm_head`, their
    /// row scales, and the cast scale pair of the final-norm rows.
    fn pack_lm_head(&'a self, name: &str) -> Result<Cow<'a, [u8]>, String> {
        use crate::engine::lm_head::{LmHeadPrecision, CAST_CS, CAST_SA, FP8_NAME, FP8_SCALE};
        // the row-scale rule of the load, and the cache entry of its codes
        let (rule, entry) = match self.spec.lm_head {
            LmHeadPrecision::Fp8 => (RowScale::Pow2, FP8_NAME.to_owned()),
            LmHeadPrecision::Fp8Amax => (RowScale::Amax, format!("{FP8_NAME}_amax")),
            LmHeadPrecision::Bf16 => {
                return Err(format!("'{name}': this load keeps the BF16 readout matrix"));
            }
        };
        let to_bytes = |s: &[f32]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
        match name {
            FP8_NAME => {
                let plan = self.lm_head_plan()?;
                let (w8, sc) = self.fp8_matrix_as(&entry, &plan, rule)?;
                *self.memo.borrow_mut() = Some((FP8_NAME.to_owned(), sc));
                Ok(w8)
            }
            FP8_SCALE => {
                // memoised by the codes' request, which the upload makes just before this one
                if let Some((mname, sc)) = self.memo.borrow().as_ref() {
                    if mname == FP8_NAME {
                        return Ok(Cow::Owned(to_bytes(sc)));
                    }
                }
                let plan = self.lm_head_plan()?;
                let (_, sc) = self.fp8_matrix_as(&entry, &plan, rule)?;
                Ok(Cow::Owned(to_bytes(&sc)))
            }
            CAST_CS => Ok(Cow::Owned(self.lm_head_cast()?.cs().to_le_bytes().to_vec())),
            CAST_SA => Ok(Cow::Owned(self.lm_head_cast()?.sa().to_le_bytes().to_vec())),
            other => Err(format!("'{other}' is not a tensor of the FP8 readout")),
        }
    }

    /// Packs device tensor `name` when it is one of this extension's (module docs); `None` hands
    /// the name to the BF16 packer. `chunked_attn`: the BF16 packer's `W_v` lane-order switch.
    pub fn pack(&'a self, name: &str, chunked_attn: bool) -> Option<Result<Cow<'a, [u8]>, String>> {
        if crate::engine::lm_head::is_fp8_tensor(name) {
            let t0 = std::time::Instant::now();
            let res = self.pack_lm_head(name);
            self.stats.borrow_mut().pack_seconds += t0.elapsed().as_secs_f64();
            return Some(res);
        }
        let (layer, suffix) = match split_layer_name(name) {
            Some((Some(l), s)) => (l, s),
            _ => return None,
        };
        let m = self.spec;
        let t0 = std::time::Instant::now();

        // MoE router and shared-expert gate: never quantised
        if m.is_moe() && matches!(suffix, "W_router" | "W_sgate") {
            let lp = format!("{}layers.{layer}.", m.text_prefix);
            let (full, rows) = if suffix == "W_router" {
                (format!("{lp}mlp.gate.weight"), m.n_experts)
            } else {
                (format!("{lp}mlp.shared_expert_gate.weight"), 1)
            };
            return Some(self.src(&full, rows, m.hidden).and_then(|s| {
                if s.is_fp8() {
                    Err(format!("'{full}' is quantised: expected a BF16 tensor"))
                } else if s.lazy.is_some() {
                    // produced on read (a GGUF tensor): its BF16 bytes
                    let t = self.store.get(&full).map_err(|e| e.to_string())?;
                    if t.dtype != "BF16" {
                        return Err(format!("'{full}' has dtype {}, expected BF16", t.dtype));
                    }
                    self.store
                        .tensor_data(&full)
                        .map_err(|e| format!("read '{full}': {e}"))
                } else {
                    Ok(Cow::Borrowed(s.data))
                }
            }));
        }

        // static activation cast scales of the FP8 graphs
        // TODO(rusty-bends-overhaul): separate dense vs routed-expert FP8 in q4_routed_moe_mode
        let is_q4_fp8_routed = self.fp8_experts || crate::verified::q4_moe_is_hf8(crate::verified::q4_routed_moe_mode(
            m.moe_routed,
            m.has_fp8_moe(),
            false,
            m.family == crate::model_spec::ModelFamily::Qwen4Moe,
        ));
        // Qwen4 routed FP8 experts: per-expert intermediate dequantization scales `L<l>_EW_int_sa`
        // (`Float32 {1, NE}`), read from per-expert `L<l>_me<e>` with layer-wide `L<l>_me` fallback.
        if is_q4_fp8_routed && suffix == "EW_int_sa" {
            let fallback = match self.act.get(&format!("L{layer}_me")) {
                Some(a) => *a,
                None => {
                    return Some(Err(format!(
                        "no routed-expert intermediate activation scale L{layer}_me"
                    )));
                }
            };
            let mut out = Vec::with_capacity(m.n_experts as usize * 4);
            for e in 0..m.n_experts {
                let entry = self.act.get(&format!("L{layer}_me{e}")).copied();
                let expert_pos = entry.is_some_and(|a| a.amax.is_finite() && a.amax > 0.0);
                let src = crate::verified::q4_expert_scale_source(entry.is_some(), expert_pos);
                let sc = if crate::verified::q4_uses_expert_scale(src) {
                    entry.expect("q4_expert_scale_missing_falls_back guarantees entry is Some")
                } else {
                    fallback
                };
                out.extend_from_slice(&sc.sa().to_le_bytes());
            }
            return Some(Ok(Cow::Owned(out)));
        }
        if m.fp8_weights || is_q4_fp8_routed {
            if let Some((site, is_cs)) = site_of_cast_scale(name) {
                return Some(match self.act.get(site) {
                    Some(a) => {
                        let v = if is_cs { a.cs() } else { a.sa() };
                        Ok(Cow::Owned(v.to_le_bytes().to_vec()))
                    }
                    None => Err(format!("no activation scale for site {site}")),
                });
            }
        }

        // pre-folded power-of-two effective scales `sa * sb[n]` in 128-lane `lane256` order
        // (computed in RAM from the unchanged FP8 cache + activation scale table).
        if let Some(base) = suffix.strip_suffix("_eff") {
            let Some(site_sfx) = crate::engine::fp8_graph::fp8_eff_site(base) else {
                return None;
            };
            if !m.fp8_weights {
                return None;
            }
            let site = format!("L{layer}_{site_sfx}");
            let sa = match self.act.get(&site) {
                Some(a) => a.sa(),
                None => return Some(Err(format!("no activation scale for site {site}"))),
            };
            let wname = &name[..name.len() - "_eff".len()];
            let to_bytes = |s: &[f32]| -> Result<Cow<'static, [u8]>, String> {
                let eff = crate::engine::fp8_graph::pre_fold_eff_lane256(sa, s)?;
                Ok(Cow::Owned(
                    eff.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ))
            };
            if let Some((mname, sc)) = self.memo.borrow().as_ref() {
                if mname == wname {
                    return Some(to_bytes(sc));
                }
            }
            let res = self
                .plan(layer, base, chunked_attn)
                .and_then(|plan| self.fp8_matrix(wname, &plan))
                .and_then(|(_, sc)| to_bytes(&sc));
            self.stats.borrow_mut().pack_seconds += t0.elapsed().as_secs_f64();
            return Some(res);
        }

        // per-output-channel scales: memoised by the matrix request that precedes them
        if let Some(base) = suffix.strip_suffix("_scale") {
            let ok = (m.fp8_weights && FP8_MATRIX_SUFFIXES.contains(&base))
                || (is_q4_fp8_routed && matches!(base, "EW12" | "EW3"));
            if !ok {
                return None;
            }
            let wname = &name[..name.len() - "_scale".len()];
            let to_bytes =
                |s: &[f32]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
            if let Some((mname, sc)) = self.memo.borrow().as_ref() {
                if mname == wname {
                    return Some(Ok(Cow::Owned(to_bytes(sc))));
                }
            }
            let res = self
                .plan(layer, base, chunked_attn)
                .and_then(|plan| self.fp8_matrix(wname, &plan))
                .map(|(_, sc)| Cow::Owned(to_bytes(&sc)));
            self.stats.borrow_mut().pack_seconds += t0.elapsed().as_secs_f64();
            return Some(res);
        }

        // mixed-precision AutoRound sub-4-bit routed expert tensors (`AQ12`/`AS12`/`AZ12`, `AQ3`/`AS3`/`AZ3`)
        if m.is_moe() && m.autoround_plan.is_some() {
            if let Some((is_ew12, part)) = crate::engine::moe_autoround::classify_ar_suffix(suffix) {
                let res = crate::engine::moe_autoround::pack_ar_layer_tensor(
                    self.store, m, layer, is_ew12, part,
                )
                .map(Cow::Owned);
                self.stats.borrow_mut().pack_seconds += t0.elapsed().as_secs_f64();
                return Some(res);
            }
        }

        // packed expert tier: the block scales of a stacked expert matrix, in the codes' order
        // (moe_pack expects BF16 block scales, so F32 checkpoint scales are rounded to BF16 here).
        if m.is_moe() {
            if let Some((key, ..)) = crate::engine::moe_pack::PACKED_KEYS.into_iter().find(|k| k.2 == suffix) {
                return Some(self.packed_sources(layer, key).and_then(|v| {
                    let mut out = Vec::new();
                    for s in &v {
                        let Some(Scales { data: sc, f32, .. }) = s.scale else {
                            return Err(format!("{name}: a source without scales"));
                        };
                        if f32 {
                            let (chunks, rem) = sc.as_chunks::<4>();
                            if !rem.is_empty() {
                                return Err(format!(
                                    "{name}: F32 block scale slice holds {} bytes (not a multiple of 4)",
                                    sc.len()
                                ));
                            }
                            out.reserve(chunks.len() * 2);
                            for &ch in chunks {
                                let bf = f32_to_bf16_rne(f32::from_le_bytes(ch));
                                out.extend_from_slice(&bf.to_le_bytes());
                            }
                        } else {
                            out.extend_from_slice(sc);
                        }
                    }
                    Ok(Cow::Owned(out))
                }));
            }
        }

        // routed MoE form: stacked experts are FP8 on Qwen4 FP8 loads, BF16 elsewhere and in the
        // layers whose table keeps them so
        if m.is_moe() && matches!(suffix, "EW12" | "EW3") {
            let res = if is_q4_fp8_routed && !m.bf16_sites.contains(&format!("L{layer}_me")) {
                self.plan(layer, suffix, chunked_attn)
                    .and_then(|plan| self.fp8_matrix(name, &plan))
                    .map(|(w8, sc)| {
                        *self.memo.borrow_mut() = Some((name.to_owned(), sc));
                        w8
                    })
            } else {
                let r = self
                    .plan(layer, suffix, chunked_attn)
                    .and_then(|plan| dequantise(self.threads, &self.lut, name, &plan))
                    .map(Cow::Owned);
                self.stats.borrow_mut().dequantised_matrices += 1;
                r
            };
            self.stats.borrow_mut().pack_seconds += t0.elapsed().as_secs_f64();
            return Some(res);
        }

        if !FP8_MATRIX_SUFFIXES.contains(&suffix) {
            return None;
        }
        let plan = match self.plan(layer, suffix, chunked_attn) {
            Ok(p) => p,
            Err(e) => return Some(Err(e)),
        };
        let wide_mlp = m.is_moe() && matches!(suffix, "W_gate" | "W_up" | "W_down");
        let kept = kept_in_bf16(&m.bf16_sites, name);
        let res = if m.fp8_weights && !kept {
            self.fp8_matrix(name, &plan).map(|(w8, sc)| {
                *self.memo.borrow_mut() = Some((name.to_owned(), sc));
                w8
            })
        } else if plan.any_fp8() || wide_mlp {
            let r = dequantise(self.threads, &self.lut, name, &plan).map(Cow::Owned);
            self.stats.borrow_mut().dequantised_matrices += 1;
            r
        } else {
            return None; // a BF16 matrix of a BF16 graph: the BF16 packer's own path
        };
        self.stats.borrow_mut().pack_seconds += t0.elapsed().as_secs_f64();
        Some(res)
    }
}

fn env_path(var: &str) -> Option<PathBuf> {
    std::env::var_os(var)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// The activation-scale table a load reads: the configured file, `GAUDIUM_FP8_ACT`, or
/// `<model_dir>-gaudium-pc/act_scales_lc.txt`.
pub fn act_path_of(cfg: &Qwen3Config) -> PathBuf {
    act_path_with(cfg, &env_path)
}

/// [`act_path_of`] with the environment given (`env(name)`: the path a variable holds).
pub fn act_path_with(cfg: &Qwen3Config, env: &dyn Fn(&str) -> Option<PathBuf>) -> PathBuf {
    configured_act_with(cfg, env).unwrap_or_else(|| default_fp8_dir(&cfg.model_dir).join(ACT_TABLE_FILE))
}

/// The activation-scale table named by the setting or the environment, if one was.
pub fn configured_act(cfg: &Qwen3Config) -> Option<PathBuf> {
    configured_act_with(cfg, &env_path)
}

fn configured_act_with(cfg: &Qwen3Config, env: &dyn Fn(&str) -> Option<PathBuf>) -> Option<PathBuf> {
    cfg.fp8_act.clone().or_else(|| env("GAUDIUM_FP8_ACT"))
}

/// The optional directory of cached quantised matrices: the configured one or `GAUDIUM_FP8_CACHE`.
/// A load of edited weights keeps none.
pub fn cache_dir_of(cfg: &Qwen3Config) -> Option<PathBuf> {
    if crate::weight_patch::view::is_edited(&cfg.model_dir) {
        return None;
    }
    cfg.fp8_cache
        .clone()
        .or_else(|| env_path("GAUDIUM_FP8_CACHE"))
}

/// The activation-scale table a load parsed, for the identity of the engine it loads: the
/// number of sites and a digest of every site's entry (`none` for the empty table of a BF16
/// load). It is taken from the table in memory, the one the graphs are built with, so it is
/// the same wherever the file was found (the setting, `GAUDIUM_FP8_ACT`, the default place),
/// and another one as soon as a scale differs.
pub fn act_table_id(act: &BTreeMap<String, ActScale>) -> String {
    if act.is_empty() {
        return "none".into();
    }
    let mut text = String::new();
    for (site, a) in act {
        text.push_str(&format!(
            "{site} {} {:08x} {:08x}\n",
            a.k,
            a.amax.to_bits(),
            a.rms.to_bits()
        ));
    }
    let d = crate::cache_ram::digest128(text.as_bytes());
    format!("{}:{:016x}{:016x}", act.len(), d[0], d[1])
}

/// Resolves the run precision of a load into `spec.fp8_weights` and returns the calibration
/// table of an FP8 load (empty for BF16 graphs). Runs before the device is opened, so a missing
/// or foreign table costs no card time.
pub(crate) fn resolve_precision(
    cfg: &Qwen3Config,
    spec: &mut ModelSpec,
) -> Result<BTreeMap<String, ActScale>, String> {
    // TODO(rusty-bends-overhaul): lift hybrid-moe-fp8 family admission into a verified precision policy
    let fp8 = cfg
        .precision
        .dense_fp8(spec.fp8_quantized && !cfg.fp8_calibrate)
        .ok_or_else(|| match cfg.precision {
            crate::engine::fp8_graph::WeightPrecision::Lbf16 => format!(
                "--precision lbf16 is currently only wired for Direct Muse Glimmer (not {:?}); use auto, bf16, or fp8",
                spec.family
            ),
            _ => format!(
                "--precision hybrid-moe-fp8 is currently only wired for Qwen4-MoE (not {:?}); use auto, bf16, or fp8",
                spec.family
            ),
        })?;
    if fp8 && cfg.fp8_calibrate {
        return Err(
            "an FP8 calibration pass measures the BF16 graphs: run it with precision bf16 or auto"
                .into(),
        );
    }
    spec.fp8_weights = fp8;
    // the readout matrix's precision follows from the trunk's (a refusal costs no card time)
    crate::engine::lm_head::resolve(cfg.lm_head, spec, cfg.verbose)?;
    if cfg.moe_routed && !spec.is_moe() {
        return Err("the routed MoE form needs a mixture-of-experts model".into());
    }
    // a calibration pass always measures the dense-masked graphs: its table serves both forms;
    // mixed-precision AutoRound MoE checkpoints always run routed so experts stay sub-4-bit in HBM
    spec.moe_routed =
        (cfg.moe_routed || (spec.is_moe() && spec.autoround.is_some())) && !cfg.fp8_calibrate;
    if cfg.verbose && spec.is_moe() {
        eprintln!(
            "[gaudium] MoE form: {}",
            if spec.autoround.is_some() && spec.moe_routed {
                "routed (mixed-precision AutoRound sub-4-bit experts expanded on-card; shared expert dense)"
            } else if spec.moe_routed {
                "routed (stacked BF16 experts through the vendor expert-select node; shared expert dense)"
            } else {
                "dense-masked (one wide MLP per layer: every expert block computed, router mask applied)"
            }
        );
    }
    if !fp8 {
        if cfg.verbose {
            eprintln!(
                "[gaudium] precision: BF16 weights{}{}",
                if spec.fp8_quantized {
                    " (block-FP8 checkpoint dequantised at load)"
                } else {
                    ""
                },
                if cfg.fp8_calibrate {
                    ", FP8 CALIBRATION pass"
                } else {
                    ""
                }
            );
        }
        return Ok(BTreeMap::new());
    }
    let path = act_path_of(cfg);
    let act = without_kept(&path, q3_scales(&path, &cfg.model_dir, spec)?)?;
    if cfg.verbose {
        eprintln!(
            "[gaudium] precision: FP8 weights per output channel{}, {} activation sites from {}",
            if spec.fp8_quantized {
                " (block-FP8 checkpoint requantised)"
            } else {
                " (BF16 checkpoint quantised)"
            },
            act.len(),
            path.display()
        );
    }
    Ok(act)
}

/// Default directory of a model's FP8 load files: `<model_dir>-gaudium-pc` next to the model.
pub fn default_fp8_dir(model_dir: &Path) -> PathBuf {
    let mut s = model_dir
        .as_os_str()
        .to_string_lossy()
        .trim_end_matches('/')
        .to_owned();
    s.push_str("-gaudium-pc");
    PathBuf::from(s)
}

/// File name of the activation-scale table inside an FP8 directory.
pub const ACT_TABLE_FILE: &str = "act_scales_lc.txt";

/// Host-only FP8 pre-pack of a Qwen4-MoE checkpoint's trunk matrices and routed experts into
/// `cache_dir` (`<tensor>.w8` + `<tensor>.scale`), without touching the Gaudi 2 card.
pub fn prepack_qwen4_fp8_cache(
    model_dir: &Path,
    cache_dir: &Path,
) -> Result<crate::engine::gemma4_fp8::G4Fp8Stats, String> {
    let t0 = std::time::Instant::now();
    let cfg_path = model_dir.join("config.json");
    let text = std::fs::read_to_string(&cfg_path)
        .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
    let mut spec = ModelSpec::from_config_json(&text)
        .map_err(|e| format!("parse {}: {e}", cfg_path.display()))?;
    if spec.family != crate::model_spec::ModelFamily::Qwen4Moe {
        return Err(format!(
            "prepack_qwen4_fp8_cache: expected Qwen4Moe, got {:?}",
            spec.family
        ));
    }
    spec.validate()
        .map_err(|e| format!("verified ModelSpec validation failed: {e}"))?;
    spec.moe_routed = true;
    spec.fp8_weights = true;
    std::fs::create_dir_all(cache_dir)
        .map_err(|e| format!("create FP8 cache {}: {e}", cache_dir.display()))?;
    let store = SafetensorsStore::open(model_dir)
        .map_err(|e| format!("open safetensors in {}: {e}", model_dir.display()))?;
    let ext = ExtPacker::new(&store, &spec, BTreeMap::new(), Some(cache_dir.to_path_buf()));
    for l in 0..spec.n_layers as usize {
        let suffixes: &[&str] = if spec.is_full_attention_layer(l) {
            &["W_qg", "W_k", "W_v", "W_o", "W_gate", "W_up", "W_down", "EW12", "EW3"]
        } else {
            &["W_qkvz", "W_o", "W_gate", "W_up", "W_down", "EW12", "EW3"]
        };
        for &sfx in suffixes {
            let name = format!("L{l}_{sfx}");
            let _ = ext
                .pack(&name, true)
                .ok_or_else(|| format!("ExtPacker declined Qwen4 FP8 matrix '{name}'"))??;
        }
    }
    let st = ext.stats();
    Ok(crate::engine::gemma4_fp8::G4Fp8Stats {
        matrices: st.fp8_matrices,
        from_cache: st.fp8_from_cache,
        codes: st.fp8_codes,
        seconds: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::test_dir::TestDir;
    use crate::fp8::{f32_to_e4m3, FP8_MAX};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn fast_encoder_matches_the_reference_encoder() {
        // every fp8 grid value, its neighbours, midpoints, and a pseudo-random sweep
        let mut vals: Vec<f32> = vec![
            0.0,
            -0.0,
            240.0,
            244.0,
            247.99,
            248.0,
            1e9,
            -1e9,
            1.0 / 512.0,
            1.0 / 1024.0,
            3.0 / 1024.0,
            15.0 / 1024.0,
            1.0 / 64.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1e-30,
        ];
        for c in 0u16..256 {
            let v = e4m3_to_f32(c as u8);
            if v.is_nan() {
                continue;
            }
            let n = e4m3_to_f32((c as u8).wrapping_add(1));
            vals.push(v);
            vals.push(f32::from_bits(v.to_bits().wrapping_add(1)));
            vals.push(f32::from_bits(v.to_bits().wrapping_sub(1)));
            if !n.is_nan() {
                vals.push((v + n) * 0.5);
                vals.push(f32::from_bits(((v + n) * 0.5).to_bits().wrapping_add(1)));
                vals.push(f32::from_bits(((v + n) * 0.5).to_bits().wrapping_sub(1)));
            }
        }
        let mut x = 0x1234_5678_9abc_def0u64;
        for _ in 0..2_000_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // magnitudes from 2^-14 to 2^9, both signs
            let e = (x % 24) as i32 - 14;
            let frac = ((x >> 8) & 0x7F_FFFF) as u32;
            let sign = ((x >> 40) & 1) as u32;
            vals.push(f32::from_bits(
                (sign << 31) | (((e + 127) as u32) << 23) | frac,
            ));
        }
        for v in vals {
            assert_eq!(
                e4m3_rne(v),
                f32_to_e4m3(v),
                "value {v:e} ({:#x})",
                v.to_bits()
            );
        }
        assert_eq!(e4m3_rne(f32::NAN) & 0x7F, 0x7F);
    }

    fn st_bytes(entries: &[(&str, &str, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
        let mut hdr = String::from("{");
        let mut payload = Vec::new();
        for (i, (name, dtype, shape, data)) in entries.iter().enumerate() {
            if i > 0 {
                hdr.push(',');
            }
            let shape_s: Vec<String> = shape.iter().map(u64::to_string).collect();
            hdr.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                shape_s.join(","),
                payload.len(),
                payload.len() + data.len()
            ));
            payload.extend_from_slice(data);
        }
        hdr.push('}');
        let mut out = Vec::new();
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(&payload);
        out
    }

    fn tiny_moe_spec() -> ModelSpec {
        // 2 routed experts of width 128 at hidden 128: wide MLP of 3 blocks = 384 channels
        let cfg = r#"{
          "architectures": ["Qwen3_5MoeForConditionalGeneration"],
          "model_type": "qwen3_5_moe",
          "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 128, "num_hidden_layers": 4, "num_attention_heads": 16,
            "num_key_value_heads": 2, "head_dim": 256, "vocab_size": 1024,
            "full_attention_interval": 4, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 128
          }
        }"#;
        ModelSpec::from_config_json(cfg).unwrap()
    }

    /// Writes `entries` as one safetensors checkpoint in a fresh temporary directory.
    fn write_store(
        tag: &str,
        entries: &[(String, &str, Vec<u64>, Vec<u8>)],
    ) -> (TestDir, SafetensorsStore) {
        let refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = entries
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        let dir = TestDir::new(&format!("fp8pack_{tag}"));
        fs::write(dir.join("model.safetensors"), st_bytes(&refs)).unwrap();
        let store = SafetensorsStore::open(&*dir).unwrap();
        (dir, store)
    }

    #[test]
    fn fused_3d_experts_pack_like_per_expert_matrices() {
        // 2 routed experts of width 128 at hidden 128 and a shared expert of its own width 256
        let (hid, ef, sf, ne) = (128usize, 128usize, 256usize, 2usize);
        let cfg = r#"{
          "architectures": ["Qwen3_5MoeForConditionalGeneration"],
          "model_type": "qwen3_5_moe",
          "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 128, "num_hidden_layers": 4, "num_attention_heads": 16,
            "num_key_value_heads": 2, "head_dim": 256, "vocab_size": 1024,
            "full_attention_interval": 4, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 256
          }
        }"#;
        let spec = ModelSpec::from_config_json(cfg).unwrap();
        assert_eq!(spec.shared_expert_intermediate, sf as u64);
        assert_eq!(crate::engine::moe::wide_inter(&spec), (ne * ef + sf) as u64);

        let mut x = 11u32;
        let mut codes = move |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let c = (x >> 24) as u8;
                    if c & 0x7F == 0x7F {
                        c & 0xF0
                    } else {
                        c
                    }
                })
                .collect()
        };
        let sc = |v: f32| f32_to_bf16_rne(v).to_le_bytes().to_vec();
        let lp = "model.language_model.layers.0.mlp.";
        // per expert: gate, up, down codes and one scale each (exact in bf16, distinct)
        let mut per: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
        let mut fused: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
        let (mut gu_q, mut gu_s, mut d_q, mut d_s) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for e in 0..ne {
            let (g, u, d) = (codes(ef * hid), codes(ef * hid), codes(hid * ef));
            let s = [0.0078125f32, 0.01171875, 0.005859375].map(|v| v * (e + 1) as f32);
            for (pj, q, si) in [("gate_proj", &g, 0), ("up_proj", &u, 1), ("down_proj", &d, 2)] {
                per.push((format!("{lp}experts.{e}.{pj}.weight"), "F8_E4M3", vec![128, 128], q.clone()));
                per.push((format!("{lp}experts.{e}.{pj}.weight_scale_inv"), "BF16", vec![1, 1], sc(s[si])));
            }
            gu_q.extend_from_slice(&g);
            gu_q.extend_from_slice(&u);
            gu_s.extend(sc(s[0]));
            gu_s.extend(sc(s[1]));
            d_q.extend_from_slice(&d);
            d_s.extend(sc(s[2]));
        }
        fused.push((format!("{lp}experts.gate_up_proj"), "F8_E4M3", vec![2, 256, 128], gu_q));
        fused.push((format!("{lp}experts.gate_up_proj_scale_inv"), "BF16", vec![2, 2, 1], gu_s));
        fused.push((format!("{lp}experts.down_proj"), "F8_E4M3", vec![2, 128, 128], d_q));
        fused.push((format!("{lp}experts.down_proj_scale_inv"), "BF16", vec![2, 1, 1], d_s));
        // the shared expert (BF16, its own width) and the gates are the same in both checkpoints
        let bf16_rows = |n: usize, seed: u8| -> Vec<u8> {
            (0..n).flat_map(|i| f32_to_bf16_rne(((i % 61) as f32 - 30.0) / (17.0 + seed as f32)).to_le_bytes()).collect()
        };
        for ck in [&mut per, &mut fused] {
            ck.push((format!("{lp}shared_expert.gate_proj.weight"), "BF16", vec![256, 128], bf16_rows(sf * hid, 1)));
            ck.push((format!("{lp}shared_expert.up_proj.weight"), "BF16", vec![256, 128], bf16_rows(sf * hid, 2)));
            ck.push((format!("{lp}shared_expert.down_proj.weight"), "BF16", vec![128, 256], bf16_rows(hid * sf, 3)));
            ck.push((format!("{lp}gate.weight"), "BF16", vec![2, 128], vec![0u8; 2 * 128 * 2]));
            ck.push((format!("{lp}shared_expert_gate.weight"), "BF16", vec![1, 128], vec![1u8; 128 * 2]));
        }
        let (_sp_dir, sp) = write_store("per", &per);
        let (_sfu_dir, sfu) = write_store("fused", &fused);

        // dense-masked wide MLP, routed stacked experts, and the packed tier: identical bytes
        let pp = ExtPacker::new(&sp, &spec, BTreeMap::new(), None);
        let pf = ExtPacker::new(&sfu, &spec, BTreeMap::new(), None);
        let wide = (ne * ef + sf) * hid * 2;
        for (name, len) in [
            ("L0_W_gate", wide),
            ("L0_W_up", wide),
            ("L0_W_down", wide),
            ("L0_EW12", ne * 2 * ef * hid * 2),
            ("L0_EW3", ne * hid * ef * 2),
            ("L0_ES12", ne * 2 * 2),
            ("L0_ES3", ne * 2),
        ] {
            let a = pp.pack(name, true).unwrap().unwrap();
            let b = pf.pack(name, true).unwrap().unwrap();
            assert_eq!(a.len(), len, "{name}");
            assert_eq!(a.as_ref(), b.as_ref(), "{name}");
        }
        for name in ["L0_EQ12", "L0_EQ3"] {
            let a: Vec<u8> = pp.packed_parts(name).unwrap().unwrap().concat();
            let b: Vec<u8> = pf.packed_parts(name).unwrap().unwrap().concat();
            assert_eq!(a, b, "{name}");
        }
        // the up rows of the fused tensor are its rows EF..2 EF: W_up's row of expert 1, column 7
        let bf = |b: &[u8], i: usize| bf16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]]));
        let up = pf.pack("L0_W_up", true).unwrap().unwrap();
        let q = sfu.tensor_bytes(&format!("{lp}experts.gate_up_proj")).unwrap().unwrap();
        let code = q[(ef * 2 + ef + 5) * hid + 7]; // expert 1, row EF + 5
        assert_eq!(
            bf(&up, (ef + 5) * hid + 7),
            bf16_to_f32(f32_to_bf16_rne(e4m3_to_f32(code) * 0.01171875 * 2.0))
        );

        // routed form: the device MLP is the shared expert alone, at its own width
        let mut routed = spec.clone();
        routed.moe_routed = true;
        let pr = ExtPacker::new(&sfu, &routed, BTreeMap::new(), None);
        assert_eq!(pr.pack("L0_W_gate", true).unwrap().unwrap().len(), sf * hid * 2);
        assert_eq!(pr.pack("L0_W_down", true).unwrap().unwrap().len(), hid * sf * 2);
        // the experts in FP8 only where the load's graphs read them so
        for fp8 in [false, true] {
            let spec = ModelSpec { fp8_weights: fp8, ..routed.clone() };
            let cache = _sfu_dir.join("experts-cache");
            for own in [false, true] {
                let p = ExtPacker::new(&sfu, &spec, BTreeMap::new(), Some(cache.clone()));
                let p = if own { p.with_fp8_experts() } else { p };
                let codes = fp8 && own;
                for (name, rows, k) in [("L0_EW12", ne * 2 * ef, hid), ("L0_EW3", ne * hid, ef)] {
                    let w = p.pack(name, true).unwrap().unwrap();
                    assert_eq!(w.len(), rows * k * if codes { 1 } else { 2 }, "{name} fp8={fp8} own={own}");
                    let scale = p.pack(&format!("{name}_scale"), true).map(|s| s.unwrap().len());
                    assert_eq!(scale, codes.then_some(4 * rows), "{name} fp8={fp8} own={own}");
                }
            }
            assert!(!cache.exists());
        }

        // a fused tensor of the wrong shape is refused with the shape it has
        let mut bad = fused.clone();
        bad[0].2 = vec![2, 128, 256];
        let (_sb_dir, sb) = write_store("bad", &bad);
        let pb = ExtPacker::new(&sb, &spec, BTreeMap::new(), None);
        let err = pb.pack("L0_EW12", true).unwrap().unwrap_err();
        assert!(err.contains("expected [2, 256, 128]"), "{err}");
    }

    #[test]
    fn wide_moe_matrices_dequantise_and_requantise_from_block_fp8() {
        let hid = 128usize;
        let ef = 128usize;
        let mut x = 7u32;
        let mut rnd = move || {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 24) as u8
        };
        // codes away from NaN (0x7F / 0xFF)
        let mut codes = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    let c = rnd();
                    if c & 0x7F == 0x7F {
                        c & 0xF0
                    } else {
                        c
                    }
                })
                .collect()
        };
        let scale_of = |v: f32| f32_to_bf16_rne(v).to_le_bytes().to_vec();
        let mut entries: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
        let lp = "model.language_model.layers.0.mlp.";
        let block_scales = [0.0078125f32, 0.01171875, 0.005859375]; // exact in bf16, not all pow2
        for (b, who) in ["experts.0.", "experts.1.", "shared_expert."]
            .iter()
            .enumerate()
        {
            for pj in ["gate_proj", "up_proj", "down_proj"] {
                entries.push((
                    format!("{lp}{who}{pj}.weight"),
                    "F8_E4M3",
                    vec![128, 128],
                    codes(hid * ef),
                ));
                entries.push((
                    format!("{lp}{who}{pj}.weight_scale_inv"),
                    "BF16",
                    vec![1, 1],
                    scale_of(block_scales[b]),
                ));
            }
        }
        entries.push((
            format!("{lp}gate.weight"),
            "BF16",
            vec![2, 128],
            vec![0u8; 2 * 128 * 2],
        ));
        entries.push((
            format!("{lp}shared_expert_gate.weight"),
            "BF16",
            vec![1, 128],
            vec![1u8; 128 * 2],
        ));
        let (dir, store) = write_store("moe", &entries);

        let get = |n: &str| -> Vec<u8> {
            store
                .tensor_bytes(&format!("{lp}{n}"))
                .unwrap()
                .unwrap()
                .to_vec()
        };

        // ---- BF16 graphs: the checkpoint dequantised, wide layout ----
        let spec = tiny_moe_spec();
        let p = ExtPacker::new(&store, &spec, BTreeMap::new(), None);
        let wg = p.pack("L0_W_gate", true).unwrap().unwrap();
        assert_eq!(wg.len(), 3 * ef * hid * 2);
        let wd = p.pack("L0_W_down", true).unwrap().unwrap();
        assert_eq!(wd.len(), hid * 3 * ef * 2);
        let bf = |b: &[u8], i: usize| bf16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]]));
        let want = |code: u8, s: f32| bf16_to_f32(f32_to_bf16_rne(e4m3_to_f32(code) * s));
        let g1 = get("experts.1.gate_proj.weight");
        let sh = get("shared_expert.gate_proj.weight");
        // W_gate row (block 1, i = 5), column 9 = expert 1's gate row 5
        assert_eq!(
            bf(&wg, (ef + 5) * hid + 9),
            want(g1[5 * hid + 9], block_scales[1])
        );
        // block 2 = the shared expert
        assert_eq!(
            bf(&wg, (2 * ef + 127) * hid + 3),
            want(sh[127 * hid + 3], block_scales[2])
        );
        // W_down row n = concat over blocks of each block's row n
        let d0 = get("experts.0.down_proj.weight");
        let ds = get("shared_expert.down_proj.weight");
        assert_eq!(
            bf(&wd, 17 * 3 * ef + 40),
            want(d0[17 * ef + 40], block_scales[0])
        );
        assert_eq!(
            bf(&wd, 17 * 3 * ef + 2 * ef + 40),
            want(ds[17 * ef + 40], block_scales[2])
        );
        assert!(p.pack("L0_W_gate_scale", true).is_none());
        assert_eq!(
            p.pack("L0_W_router", true).unwrap().unwrap().len(),
            2 * 128 * 2
        );
        assert_eq!(p.pack("L0_W_sgate", true).unwrap().unwrap().len(), 128 * 2);
        assert!(p.pack("L0_w_in", true).is_none());
        assert!(p.pack("embed_table", true).is_none());
        assert_eq!(p.stats().dequantised_matrices, 2);

        // ---- packed expert tier: the checkpoint's codes and scales, in the stacked order, give
        // the stacked BF16 matrices back (a weight = code x scale of its 128 x 128 block) ----
        for (key, codes, scales, d1) in [("L0_EW12", "L0_EQ12", "L0_ES12", 2 * ef), ("L0_EW3", "L0_EQ3", "L0_ES3", hid)] {
            let w = p.pack(key, true).unwrap().unwrap();
            let q: Vec<u8> = p.packed_parts(codes).unwrap().unwrap().concat();
            let sc = p.pack(scales, true).unwrap().unwrap();
            assert_eq!(q.len() * 2, w.len());
            assert_eq!(sc.len(), q.len() / (128 * 128) * 2);
            for (i, &c) in q.iter().enumerate() {
                let (row, e) = ((i / hid) % d1, i / hid / d1);
                let s = bf(&sc, e * (d1 / 128) + row / 128);
                assert_eq!(bf(&w, i), want(c, s), "{key} weight {i}");
            }
        }
        assert!(p.packed_parts("L0_EW12").unwrap().is_none());
        assert!(p.packed_parts("L0_W_gate").unwrap().is_none());

        // ---- FP8 graphs: per-output-channel requantisation, cached ----
        let mut spec8 = tiny_moe_spec();
        spec8.fp8_weights = true;
        let mut act = BTreeMap::new();
        act.insert(
            "L0_h2".to_string(),
            ActScale {
                k: 3,
                amax: 12.0,
                rms: 1.0,
            },
        );
        let cache = dir.join("pc");
        let p8 = ExtPacker::new(&store, &spec8, act.clone(), Some(cache.clone()));
        let w8 = p8.pack("L0_W_down", true).unwrap().unwrap();
        let sc = p8.pack("L0_W_down_scale", true).unwrap().unwrap();
        assert_eq!(w8.len(), hid * 3 * ef);
        assert_eq!(sc.len(), hid * 4);
        for n in [0usize, 17, 127] {
            // exact f32 row, its amax, the pow2 scale and the codes
            let mut row = vec![0.0f32; 3 * ef];
            for (b, name) in ["experts.0.", "experts.1.", "shared_expert."]
                .iter()
                .enumerate()
            {
                let q = get(&format!("{name}down_proj.weight"));
                for k in 0..ef {
                    row[b * ef + k] = e4m3_to_f32(q[n * ef + k]) * block_scales[b];
                }
            }
            let amax = row.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let s = pow2_ceil(amax / FP8_MAX);
            let got_s = f32::from_le_bytes(sc[4 * n..4 * n + 4].try_into().unwrap());
            assert_eq!(got_s, s);
            assert!(s.log2().fract() == 0.0);
            for k in 0..3 * ef {
                assert_eq!(w8[n * 3 * ef + k], f32_to_e4m3(row[k] / s));
                // a requantised weight is within half a grid step of the checkpoint value
                let back = e4m3_to_f32(w8[n * 3 * ef + k]) * s;
                assert!((back - row[k]).abs() <= 0.0625 * row[k].abs().max(s * 0.015625) + 1e-12);
            }
        }
        assert_eq!(
            p8.pack("L0_h2_cs", true).unwrap().unwrap().as_ref(),
            &8.0f32.to_le_bytes()
        );
        assert_eq!(
            p8.pack("L0_h2_sa", true).unwrap().unwrap().as_ref(),
            &0.125f32.to_le_bytes()
        );
        assert!(p8.pack("L0_m_cs", true).unwrap().is_err());
        assert_eq!(p8.stats().fp8_from_cache, 0);
        // second packer: served from the cache, identical bytes
        let p8b = ExtPacker::new(&store, &spec8, act.clone(), Some(cache.clone()));
        let sc2 = p8b.pack("L0_W_down_scale", true).unwrap().unwrap();
        let w8b = p8b.pack("L0_W_down", true).unwrap().unwrap();
        assert_eq!(w8b.as_ref(), w8.as_ref());
        assert_eq!(sc2.as_ref(), sc.as_ref());
        assert_eq!(p8b.stats().fp8_from_cache, 2);
        // The load that wrote the cache and the load that read it used the same files: one
        // identity. A packer without a cache has none to name.
        let id = p8.cache_files_id();
        assert!(id.starts_with("2:"), "{id}");
        assert_eq!(p8b.cache_files_id(), id);
        let plain = ExtPacker::new(&store, &spec8, BTreeMap::new(), None);
        assert_eq!(plain.cache_files_id(), "none");
        // A cached matrix is uploaded as it is found. One that was replaced (same name, same
        // size, other codes) gives the load that uses it another identity.
        drop((w8b, sc2));
        drop(p8b);
        let codes = cache.join("L0_W_down.w8");
        let mut other = fs::read(&codes).unwrap();
        other[0] ^= 0x55;
        std::thread::sleep(std::time::Duration::from_millis(5));
        fs::write(&codes, &other).unwrap();
        let p8c = ExtPacker::new(&store, &spec8, act.clone(), Some(cache.clone()));
        let w8c = p8c.pack("L0_W_down", true).unwrap().unwrap();
        assert_eq!(w8c.as_ref(), &other[..]);
        assert_ne!(p8c.cache_files_id(), id);
        drop(w8c);
        // Pre-folded effective scale `L0_W_gate_eff`: `sa(L0_h2) * sb[n]` in 128-lane `lane256`
        // order, computed in RAM with zero on-disk cache format change.
        let p8_eff = ExtPacker::new(&store, &spec8, act.clone(), Some(cache.clone()));
        let _wg = p8_eff.pack("L0_W_gate", true).unwrap().unwrap();
        let wg_eff_warm = p8_eff.pack("L0_W_gate_eff", true).unwrap().unwrap();
        let wg_sc = p8_eff.pack("L0_W_gate_scale", true).unwrap().unwrap();
        // Cold call (no memo) on a second packer yields bit-identical bytes and writes no `.eff` file.
        let p8_eff_cold = ExtPacker::new(&store, &spec8, act.clone(), Some(cache.clone()));
        let wg_eff_cold = p8_eff_cold.pack("L0_W_gate_eff", true).unwrap().unwrap();
        assert_eq!(wg_eff_warm.as_ref(), wg_eff_cold.as_ref());
        assert_eq!(wg_eff_warm.len(), wg_sc.len());
        assert!(!cache.join("L0_W_gate.eff").exists());
        let sc_f32: Vec<f32> = wg_sc
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        let eff_f32: Vec<f32> = wg_eff_warm
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        for (c, &sb) in sc_f32.iter().enumerate() {
            let dst = crate::verified::lane256(c as u64) as usize;
            assert_eq!(eff_f32[dst].to_bits(), (0.125f32 * sb).to_bits());
        }
        // a NaN code is refused as the load-time expansion refuses it
        let nan_dir = dir.join("nan");
        fs::create_dir_all(&nan_dir).unwrap();
        for (n, _, _, b) in entries.iter_mut() {
            if n.ends_with("experts.1.down_proj.weight") {
                b[77] = 0xFF;
            }
        }
        let refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = entries
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        fs::write(nan_dir.join("model.safetensors"), st_bytes(&refs)).unwrap();
        let nan_store = SafetensorsStore::open(&nan_dir).unwrap();
        let p = ExtPacker::new(&nan_store, &spec, BTreeMap::new(), None);
        assert!(p.packed_parts("L0_EQ3").unwrap_err().contains("NaN"));
        assert!(p.packed_parts("L0_EQ12").unwrap().is_some());
    }

    #[test]
    fn act_table_must_cover_exactly_the_models_layers() {
        let spec = tiny_moe_spec();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("gaudium_act_{nanos}.txt"));
        let mut txt = String::new();
        for l in 0..4 {
            for s in LAYER_SITES {
                txt.push_str(&format!("L{l}_{s} 2 30 1.5\n"));
            }
        }
        fs::write(&path, &txt).unwrap();
        let t = load_act_table(&path, &spec).unwrap();
        assert_eq!(t.len(), 16);
        assert_eq!(t["L3_m"].k, 2);
        // matrices kept in BF16 are for engines that ask which; experts are not among them
        fs::write(&path, txt.replace("L2_m 2 30", "L2_m bf16 30")).unwrap();
        assert!(load_act_table(&path, &spec).unwrap_err().contains("L2_h2"));
        let (t, kept) = load_act_table_kept(&path, &spec).unwrap();
        assert_eq!((t.len(), kept), (16, BTreeSet::from(["L2_h2".to_string()])));
        fs::write(&path, txt.replace("L2_core 2 30", "L2_core bf16 30")).unwrap();
        assert_eq!(load_act_table_kept(&path, &spec).unwrap().1, BTreeSet::from(["L2_core".to_string()]));
        fs::write(&path, format!("{txt}L2_me bf16 30 1.5\n")).unwrap();
        assert!(load_act_table_kept(&path, &spec).unwrap_err().contains("L2_me"));
        fs::write(&path, format!("{txt}L4_h 1 50 2\n")).unwrap();
        assert!(load_act_table(&path, &spec).is_err());
        fs::write(&path, txt.replace("L2_core 2 30 1.5\n", "")).unwrap();
        assert!(load_act_table(&path, &spec).is_err());
        fs::remove_file(&path).unwrap();
        assert!(load_act_table(&path, &spec).is_err());
        assert_eq!(
            default_fp8_dir(Path::new("/models/M-FP8/")),
            PathBuf::from("/models/M-FP8-gaudium-pc")
        );
    }

    #[test]
    fn qwen4_routed_fp8_experts_and_int_scales_pack_and_cache() {
        let (hid, ef, sf, ne) = (128usize, 128usize, 128usize, 2usize);
        let cfg = r#"{
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "model_type": "qwen4_moe",
          "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 128, "num_hidden_layers": 1, "num_attention_heads": 16,
            "num_key_value_heads": 2, "head_dim": 256, "vocab_size": 1024,
            "full_attention_interval": 4, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "hc_count": 4, "hc_lowrank": 64, "ple_embed_dim": 128, "ple_layer_ids": [],
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_compress_ratio": 4, "indexer_budget": 1024
          }
        }"#;
        let mut spec = ModelSpec::from_config_json(cfg).unwrap();
        spec.moe_routed = true;
        spec.fp8_weights = true;
        let bf16_rows = |n: usize, seed: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|i| {
                    f32_to_bf16_rne(((i + seed * 7) % 41) as f32 * 0.01 - 0.2).to_le_bytes()
                })
                .collect()
        };
        let lp = "model.language_model.layers.0.mlp.";
        let entries = vec![
            (
                format!("{lp}experts.gate_up_proj"),
                "BF16",
                vec![ne as u64, (2 * ef) as u64, hid as u64],
                bf16_rows(ne * 2 * ef * hid, 1),
            ),
            (
                format!("{lp}experts.down_proj"),
                "BF16",
                vec![ne as u64, hid as u64, ef as u64],
                bf16_rows(ne * hid * ef, 2),
            ),
            (
                format!("{lp}shared_expert.gate_proj.weight"),
                "BF16",
                vec![sf as u64, hid as u64],
                bf16_rows(sf * hid, 3),
            ),
        ];
        let (_store_dir, store) = write_store("q4_fp8", &entries);
        let mut act = BTreeMap::new();
        act.insert("L0_me".to_string(), ActScale { k: 2, amax: 20.0, rms: 0.0 });
        act.insert("L0_me0".to_string(), ActScale { k: 4, amax: 5.0, rms: 0.0 });
        // expert 1 absent -> must fall back to L0_me (k = 2 -> sa = 0.25)
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let cache = std::env::temp_dir().join(format!("gaudium_q4_fp8_cache_{nanos}"));
        let p = ExtPacker::new(&store, &spec, act.clone(), Some(cache.clone()));
        let ew12 = p.pack("L0_EW12", true).unwrap().unwrap();
        let s12 = p.pack("L0_EW12_scale", true).unwrap().unwrap();
        let ew3 = p.pack("L0_EW3", true).unwrap().unwrap();
        let s3 = p.pack("L0_EW3_scale", true).unwrap().unwrap();
        let sint = p.pack("L0_EW_int_sa", true).unwrap().unwrap();
        assert_eq!(ew12.len(), ne * 2 * ef * hid);
        assert_eq!(s12.len(), ne * 2 * ef * 4);
        assert_eq!(ew3.len(), ne * hid * ef);
        assert_eq!(s3.len(), ne * hid * 4);
        assert_eq!(sint.len(), ne * 4);
        let sa0 = f32::from_le_bytes(sint[0..4].try_into().unwrap());
        let sa1 = f32::from_le_bytes(sint[4..8].try_into().unwrap());
        assert_eq!(sa0, 0.0625); // 2^-4 from L0_me0
        assert_eq!(sa1, 0.25);   // 2^-2 fallback from L0_me
        // Second packer hits cache with byte-identical outputs
        let p2 = ExtPacker::new(&store, &spec, act, Some(cache.clone()));
        assert_eq!(p2.pack("L0_EW12", true).unwrap().unwrap().as_ref(), ew12.as_ref());
        assert_eq!(p2.pack("L0_EW12_scale", true).unwrap().unwrap().as_ref(), s12.as_ref());
        assert_eq!(p2.pack("L0_EW3", true).unwrap().unwrap().as_ref(), ew3.as_ref());
        assert_eq!(p2.pack("L0_EW3_scale", true).unwrap().unwrap().as_ref(), s3.as_ref());
        assert_eq!(p2.stats().fp8_from_cache, 2);

        // The FP8 release has the same matrices, an expert each, in blocks with a scale of their own.
        let mut native = Vec::new();
        for e in 0..ne {
            for (j, pj) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
                let codes = (0..ef * hid).map(|i| ((i * 7 + e * 3 + j) % 0x7F) as u8 | (i as u8 & 1) << 7).collect();
                native.push((format!("{lp}experts.{e}.{pj}.weight"), "F8_E4M3", vec![128, 128], codes));
                let scale = (0.0037f32 * (1 + e + j) as f32).to_le_bytes().to_vec();
                native.push((format!("{lp}experts.{e}.{pj}.weight_scale_inv"), "F32", vec![1, 1], scale));
            }
        }
        let (_native_dir, other) = write_store("q4_native", &native);
        let mut own = spec.clone();
        own.fp8_quantized = true;
        let files = || {
            let mut all: Vec<_> = fs::read_dir(&cache).unwrap().map(|f| f.unwrap().path()).map(|p| (p.clone(), fs::read(p).unwrap())).collect();
            all.sort();
            all
        };
        let before = files();
        let fresh = ExtPacker::new(&other, &own, BTreeMap::new(), None);
        // A cache of the other release is neither used nor changed.
        let shared = ExtPacker::new(&other, &own, BTreeMap::new(), Some(cache.clone()));
        for name in ["L0_EW12", "L0_EW12_scale", "L0_EW3", "L0_EW3_scale"] {
            let (a, b) = (fresh.pack(name, true).unwrap().unwrap(), shared.pack(name, true).unwrap().unwrap());
            assert!(a == b && a != p2.pack(name, true).unwrap().unwrap(), "{name}");
        }
        assert_eq!((shared.stats().fp8_from_cache, shared.cache_files_id().as_str()), (0, "none"));
        assert!(files() == before);
        // A layer the table keeps in BF16 gets its experts dequantised, one after the other.
        let kept = ModelSpec { bf16_sites: BTreeSet::from(["L0_me".to_string()]), ..own.clone() };
        let kept = ExtPacker::new(&other, &kept, BTreeMap::new(), None);
        let bf16 = kept.pack("L0_EW12", true).unwrap().unwrap();
        assert_eq!(bf16.len(), 2 * ew12.len());
        // expert 1, row 5 of its up matrix, column 9
        let at = (3 * ef + 5) * hid + 9;
        let i = 5 * hid + 9;
        let code = ((i * 7 + 3 + 1) % 0x7F) as u8 | (i as u8 & 1) << 7;
        let want = f32_to_bf16_rne(e4m3_to_f32(code) * (0.0037f32 * 3.0));
        assert_eq!(u16::from_le_bytes([bf16[2 * at], bf16[2 * at + 1]]), want);
        let _ = fs::remove_dir_all(&cache);
    }

    /// The opt-in FP8 readout matrix: codes in the checkpoint's row order, one scale per
    /// vocabulary row under either rule, the cast scale from the final norm's weight, and a
    /// cache entry per rule.
    #[test]
    fn lm_head_packs_codes_row_scales_and_the_norm_cast() {
        use crate::engine::lm_head::{LmHeadPrecision, CAST_CS, CAST_SA, FP8_NAME, FP8_SCALE};
        let mut spec = tiny_moe_spec();
        spec.fp8_weights = true;
        let (v, h) = (spec.vocab as usize, spec.hidden as usize);
        // row r spans [-m, m] with m = (r % 7 + 1) * 0.37; row 5 is all zero
        let w: Vec<f32> = (0..v * h)
            .map(|i| {
                let (r, c) = (i / h, i % h);
                if r == 5 {
                    return 0.0;
                }
                let x = (c as f32 - 63.5) / 63.5 * (r % 7 + 1) as f32 * 0.37;
                bf16_to_f32(f32_to_bf16_rne(x))
            })
            .collect();
        let wb: Vec<u8> = w.iter().flat_map(|&x| f32_to_bf16_rne(x).to_le_bytes()).collect();
        // final norm: weights 0.5 and one 1.5
        let mut nw = vec![0.5f32; h];
        nw[9] = 1.5;
        let nb: Vec<u8> = nw.iter().flat_map(|&x| f32_to_bf16_rne(x).to_le_bytes()).collect();
        let (_store_dir, store) = write_store(
            "lmhead",
            &[
                ("lm_head.weight".to_string(), "BF16", vec![v as u64, h as u64], wb),
                (format!("{}norm.weight", spec.text_prefix), "BF16", vec![h as u64], nb),
            ],
        );
        let f32s = |b: &[u8]| -> Vec<f32> {
            b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
        };
        let amax = |r: usize| w[r * h..(r + 1) * h].iter().fold(0.0f32, |a, x| a.max(x.abs()));
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let cache = std::env::temp_dir().join(format!("gaudium_lmhead_cache_{nanos}"));

        // the BF16 head: no FP8 readout tensor is packed
        let p = ExtPacker::new(&store, &spec, BTreeMap::new(), None);
        assert!(p.pack(FP8_NAME, true).unwrap().is_err());

        let mut by_rule = Vec::new();
        for (prec, entry) in [
            (LmHeadPrecision::Fp8, "W_lm8"),
            (LmHeadPrecision::Fp8Amax, "W_lm8_amax"),
        ] {
            let mut s = spec.clone();
            s.lm_head = prec;
            let p = ExtPacker::new(&store, &s, BTreeMap::new(), Some(cache.clone()));
            let codes = p.pack(FP8_NAME, true).unwrap().unwrap().into_owned();
            let scales = f32s(&p.pack(FP8_SCALE, true).unwrap().unwrap());
            assert_eq!((codes.len(), scales.len()), (v * h, v), "{entry}");
            assert_eq!(p.stats().fp8_from_cache, 0);
            for r in 0..v {
                let (a, sc) = (amax(r), scales[r]);
                let row = &codes[r * h..(r + 1) * h];
                let top = row.iter().map(|&c| e4m3_to_f32(c).abs()).fold(0.0f32, f32::max);
                if a == 0.0 {
                    assert_eq!(sc, 1.0, "{entry} row {r}");
                    assert!(row.iter().all(|&c| c & 0x7F == 0), "{entry} row {r}");
                    continue;
                }
                match prec {
                    // the smallest power of two that puts the row on the grid
                    LmHeadPrecision::Fp8 => {
                        assert_eq!(sc.to_bits() & 0x007F_FFFF, 0, "{entry} row {r}: {sc}");
                        assert!(a / sc <= FP8_MAX && a / sc > FP8_MAX / 2.0, "{entry} row {r}");
                    }
                    // the row's largest weight on the top code
                    _ => {
                        assert_eq!(sc, a / FP8_MAX, "{entry} row {r}");
                        assert_eq!(top, FP8_MAX, "{entry} row {r}");
                    }
                }
                // the checkpoint's row order: every code decodes to its own weight, to the
                // grid's 3 mantissa bits (or its subnormal step)
                for c in (0..h).step_by(13) {
                    let (x, y) = (w[r * h + c], e4m3_to_f32(row[c]) * sc);
                    assert!(
                        (x - y).abs() <= x.abs() / 16.0 + sc / 1024.0,
                        "{entry} row {r} col {c}: {x} vs {y}"
                    );
                }
            }
            // the cast scale: sqrt(128) * (1 + 1.5) = 28.3 -> 2^3
            let cs = f32s(&p.pack(CAST_CS, true).unwrap().unwrap());
            let sa = f32s(&p.pack(CAST_SA, true).unwrap().unwrap());
            assert!(s.norm_plus1);
            assert_eq!((cs, sa), (vec![8.0], vec![0.125]), "{entry}");
            // its own cache entry, read back byte-identical; the scales alone come from it too
            assert!(cache.join(format!("{entry}.w8")).exists(), "{entry}");
            let p2 = ExtPacker::new(&store, &s, BTreeMap::new(), Some(cache.clone()));
            assert_eq!(f32s(&p2.pack(FP8_SCALE, true).unwrap().unwrap()), scales, "{entry}");
            assert_eq!(p2.pack(FP8_NAME, true).unwrap().unwrap().as_ref(), &codes[..], "{entry}");
            assert_eq!(p2.stats().fp8_from_cache, 2, "{entry}");
            by_rule.push((codes, scales));
        }
        // two rules, two sets of codes
        assert_ne!(by_rule[0].0, by_rule[1].0);
        assert_ne!(by_rule[0].1, by_rule[1].1);
        // a checkpoint without the norm's weight has no cast scale
        let mut s = spec.clone();
        s.lm_head = LmHeadPrecision::Fp8;
        s.text_prefix = "absent.".into();
        let p = ExtPacker::new(&store, &s, BTreeMap::new(), None);
        assert!(p.pack(CAST_CS, true).unwrap().unwrap_err().contains("absent.norm.weight"));
        let _ = fs::remove_dir_all(&cache);
    }

    /// A readout row of weights near 1e-37, and one row that holds an infinity or a NaN.
    #[test]
    fn dead_rows_load_and_bad_rows_are_refused_by_name() {
        use crate::engine::lm_head::{LmHeadPrecision, FP8_NAME, FP8_SCALE};
        let mut spec = tiny_moe_spec();
        spec.fp8_weights = true;
        spec.lm_head = LmHeadPrecision::Fp8;
        let (v, h) = (spec.vocab as usize, spec.hidden as usize);
        let head = |special: &[(usize, u16)]| -> Vec<u8> {
            let mut w = vec![f32_to_bf16_rne(0.37); v * h];
            w[5 * h..6 * h].fill(f32_to_bf16_rne(1.175e-37));
            for &(at, bits) in special {
                w[at] = bits;
            }
            w.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        let store_of = |tag: &str, w: Vec<u8>| {
            write_store(tag, &[("lm_head.weight".to_string(), "BF16", vec![v as u64, h as u64], w)])
        };
        let (_dir, store) = store_of("deadrow", head(&[]));
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let cache = std::env::temp_dir().join(format!("gaudium_deadrow_cache_{nanos}"));
        // what an earlier version left there: scale 0 for the dead row, and codes made with it
        let mut old = vec![2.0f32.powi(-9); v];
        old[5] = 0.0;
        cache_store_fp8(&cache, "W_lm8", &vec![0x77; v * h], &old).unwrap();
        for hits in [0, 2] {
            let p = ExtPacker::new(&store, &spec, BTreeMap::new(), Some(cache.clone()));
            let codes = p.pack(FP8_NAME, true).unwrap().unwrap().into_owned();
            let scales = p.pack(FP8_SCALE, true).unwrap().unwrap();
            for (r, s) in scales.as_chunks::<4>().0.iter().enumerate() {
                assert_eq!(f32::from_le_bytes(*s), if r == 5 { 1.0 } else { 2.0f32.powi(-9) }, "row {r}");
            }
            assert!(codes[5 * h..6 * h].iter().all(|&c| c == 0) && codes[..h].iter().all(|&c| c != 0x77));
            // the first load replaces the bad entry, the next one finds the good one
            assert!(p.stats().fp8_from_cache >= hits.min(1), "{:?}", p.stats());
            assert!(!p.foreign_cache.get());
        }
        let saved = crate::fp8::cache_load_fp8(&cache, "W_lm8", v, h).unwrap().unwrap();
        assert_eq!(saved.1[5], 1.0);
        for bits in [0x7F80u16, 0xFF80, 0x7FC1] {
            let (_dir, store) = store_of("badrow", head(&[(9 * h + 3, bits), (11 * h, 0x7F80)]));
            let e = ExtPacker::new(&store, &spec, BTreeMap::new(), None).pack(FP8_NAME, true).unwrap().unwrap_err();
            assert!(e.contains("W_lm8: row 9 of ") && e.contains("infinite or NaN"), "{e}");
        }
        let _ = fs::remove_dir_all(&cache);
    }

    #[test]
    fn row_scale_rules() {
        // the power-of-two rule is the trunk's: the smallest 2^e with amax / 2^e on the grid
        assert_eq!(RowScale::Pow2.of(240.0), 1.0);
        assert_eq!(RowScale::Pow2.of(241.0), 2.0);
        assert_eq!(RowScale::Pow2.of(0.37), 1.0 / 512.0);
        assert_eq!(RowScale::Amax.of(240.0), 1.0);
        assert_eq!(RowScale::Amax.of(0.37), 0.37 / 240.0);
        for rule in [RowScale::Pow2, RowScale::Amax] {
            assert_eq!(rule.of(0.0), 1.0);
            assert_eq!(rule.of(f32::NAN), 1.0);
        }
        // a row too small to count, down to numbers whose power of two would be 0
        let least = 240.0 * crate::fp8::MIN_WEIGHT_SCALE;
        for rule in [RowScale::Pow2, RowScale::Amax] {
            assert_eq!(rule.of(least), crate::fp8::MIN_WEIGHT_SCALE);
            for dead in [least * 0.996, 1.175e-37, 1e-40, f32::INFINITY] {
                assert_eq!(rule.of(dead), 1.0, "{dead:e}");
            }
        }
    }

    #[test]
    fn resolve_precision_refuses_the_formats_of_qwen4_on_all_unwired_families() {
        use crate::model_spec::ModelFamily;
        let mut cfg = Qwen3Config::new(PathBuf::new(), PathBuf::new());
        for (precision, word) in [
            (crate::engine::fp8_graph::WeightPrecision::HybridMoeFp8, "hybrid-moe-fp8"),
        ] {
            cfg.precision = precision;
            for family in [
                ModelFamily::Qwen3,
                ModelFamily::Qwen3Moe,
                ModelFamily::Qwen35Dense,
                ModelFamily::Qwen35Moe,
                ModelFamily::Gemma4,
                ModelFamily::Gemma4Assistant,
            ] {
                let mut spec = tiny_moe_spec();
                spec.family = family;
                let err = resolve_precision(&cfg, &mut spec).unwrap_err();
                assert!(
                    err.contains(word) && err.contains(&format!("{family:?}")),
                    "{family:?}: {err}"
                );
            }
        }
    }

    /// The forms publishers write an FP8 matrix in: its scales by either name, one a block or one a row.
    #[test]
    fn every_form_of_a_published_fp8_matrix_reads_as_its_values() {
        let (rows, cols) = (200usize, 300usize);
        let code = |i: usize| if (i * 37) as u8 & 0x7F == 0x7F { 0 } else { (i * 37) as u8 };
        let codes: Vec<u8> = (0..rows * cols).map(code).collect();
        let scales = |n: usize| (0..n).map(|i| f32_to_bf16_rne(0.003 + 0.0007 * i as f32));
        let bf16 = |n| scales(n).flat_map(u16::to_le_bytes).collect::<Vec<u8>>();
        let wide = scales(6).flat_map(|s| bf16_to_f32(s).to_le_bytes()).collect::<Vec<u8>>();
        let mut nan = codes.clone();
        nan[cols + 5] = 0xFF;
        let shape = || vec![rows as u64, cols as u64];
        let entry = |name: &str, dtype, shape, data| (name.to_string(), dtype, shape, data);
        let (_dir, store) = write_store("forms", &[
            entry("block.weight", "F8_E4M3", shape(), codes.clone()),
            entry("block.weight_scale", "BF16", vec![2, 3], bf16(6)),
            entry("inv.weight", "F8_E4M3", shape(), codes.clone()),
            entry("inv.weight_scale_inv", "F32", vec![2, 3], wide),
            entry("row.weight", "F8_E4M3", shape(), codes.clone()),
            entry("row.weight_scale", "BF16", vec![rows as u64, 1], bf16(rows)),
            entry("plain.weight", "BF16", shape(), vec![7; 2 * rows * cols]),
            entry("alone.weight", "F8_E4M3", shape(), codes.clone()),
            entry("odd.weight", "F8_E4M3", shape(), codes.clone()),
            entry("odd.weight_scale", "BF16", vec![1], bf16(1)),
            entry("nan.weight", "F8_E4M3", shape(), nan),
            entry("nan.weight_scale", "BF16", vec![2, 3], bf16(6)),
            entry("int.weight", "I8", shape(), codes.clone()),
        ]);
        let (lut, scale) = (decode_lut(), scales(rows).map(bf16_to_f32).collect::<Vec<_>>());
        let size = [rows as u64, cols as u64];
        for (name, of) in [("block", [128, 128]), ("inv", [128, 128]), ("row", [1, cols])] {
            let full = format!("{name}.weight");
            check_matrices(&store, [(full.clone(), size)]).unwrap();
            let norm = vec![1.0; cols];
            let expected = crate::engine::qwen3::kv8::analytical_v_bounds_block_fp8(
                &norm, &codes, &scale[..rows.div_ceil(of[0]) * cols.div_ceil(of[1])],
                2, 100, of[0], of[1],
            ).unwrap();
            assert_eq!(fp8_value_bounds(&store, &full, &norm, 2, 100).unwrap(), expected);
            let made = matrix_bf16(&store, &full, size).unwrap();
            assert!(matches!(made, Cow::Owned(_)));
            for (i, &v) in made.as_chunks::<2>().0.iter().enumerate() {
                let (r, c) = (i / cols, i % cols);
                let s = scale[r / of[0] * cols.div_ceil(of[1]) + c / of[1]];
                assert_eq!(u16::from_le_bytes(v), f32_to_bf16_rne(lut[code(i) as usize] * s), "{name} [{r}, {c}]");
            }
        }
        // a matrix in BF16 is the file's own bytes
        assert!(matches!(matrix_bf16(&store, "plain.weight", size).unwrap(), Cow::Borrowed(b) if b == &vec![7; 2 * rows * cols][..]));
        for (name, why) in [("alone", "has no"), ("odd", "expected BF16 or F32"), ("int", "dtype I8"), ("gone", "missing")] {
            let e = check_matrices(&store, [(format!("{name}.weight"), size)]).unwrap_err();
            assert!(e.contains(why), "{name}: {e}");
        }
        assert!(check_matrices(&store, [("block.weight".into(), [300, 200])]).is_err());
        assert!(matrix_bf16(&store, "nan.weight", size).unwrap_err().contains("NaN"));
    }

    #[test]
    fn f32_weight_scale_inv_2d_dense_and_3d_fused_experts_and_packed_keys() {
        let (hid, ef, sf, ne) = (256usize, 128usize, 128usize, 2usize);
        let cfg = r#"{
          "architectures": ["Qwen3_5MoeForConditionalGeneration"],
          "model_type": "qwen3_5_moe",
          "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 256, "num_hidden_layers": 1, "num_attention_heads": 1,
            "num_key_value_heads": 1, "head_dim": 256, "vocab_size": 1024,
            "full_attention_interval": 1,
            "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128
          }
        }"#;
        let mut spec = ModelSpec::from_config_json(cfg).unwrap();
        spec.moe_routed = true;

        let mut x = 29u32;
        let mut codes = move |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let c = (x >> 24) as u8;
                    if c & 0x7F == 0x7F {
                        c & 0xF0
                    } else {
                        c
                    }
                })
                .collect()
        };
        let f32_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let lp = "model.language_model.layers.0.";

        // 2-D dense o_proj [256, 256] with [2, 2] F32 weight_scale_inv (non-BF16-exact f32 scales!)
        let o_q = codes(hid * hid);
        let o_sc = [0.0031415927f32, 0.007319283f32, 0.011235813f32, 0.0054321098f32];
        // Fused 3-D experts: gate_up_proj [2, 256, 256] with [2, 2, 2] F32 scales;
        // down_proj [2, 256, 128] with [2, 2, 1] F32 scales.
        let gu_q = codes(ne * 2 * ef * hid);
        let gu_sc = [
            0.004123456f32, 0.006234567f32, 0.008345678f32, 0.010456789f32,
            0.005111111f32, 0.007222222f32, 0.009333333f32, 0.011444444f32,
        ];
        let dn_q = codes(ne * hid * ef);
        let dn_sc = [0.003555555f32, 0.006666666f32, 0.008777777f32, 0.012888888f32];

        let entries = vec![
            (format!("{lp}self_attn.o_proj.weight"), "F8_E4M3", vec![256, 256], o_q.clone()),
            (format!("{lp}self_attn.o_proj.weight_scale_inv"), "F32", vec![2, 2], f32_bytes(&o_sc)),
            (format!("{lp}mlp.experts.gate_up_proj"), "F8_E4M3", vec![2, 256, 256], gu_q.clone()),
            (format!("{lp}mlp.experts.gate_up_proj_scale_inv"), "F32", vec![2, 2, 2], f32_bytes(&gu_sc)),
            (format!("{lp}mlp.experts.down_proj"), "F8_E4M3", vec![2, 256, 128], dn_q.clone()),
            (format!("{lp}mlp.experts.down_proj_scale_inv"), "F32", vec![2, 2, 1], f32_bytes(&dn_sc)),
            (format!("{lp}mlp.shared_expert.gate_proj.weight"), "BF16", vec![sf as u64, hid as u64], vec![0u8; sf * hid * 2]),
        ];
        let (_store_dir, store) = write_store("f32_scale_inv", &entries);
        let p = ExtPacker::new(&store, &spec, BTreeMap::new(), None);
        let bf = |b: &[u8], i: usize| bf16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]]));
        let lut = decode_lut();

        // 2-D dense Src::row_f32 exact f32 accuracy across all 4 (rb, cb) blocks
        let src_o = p.src(&format!("{lp}self_attn.o_proj.weight"), 256, 256).unwrap();
        assert!(src_o.scale.unwrap().f32);
        let mut row_buf = vec![0.0f32; hid];
        for (r, rb) in [(5usize, 0usize), (133, 1)] {
            assert!(src_o.row_f32(r, &lut, &mut row_buf));
            for (c, cb) in [(7usize, 0usize), (199, 1)] {
                let want = e4m3_to_f32(o_q[r * hid + c]) * o_sc[rb * 2 + cb];
                assert_eq!(row_buf[c], want, "2D dense row_f32 ({r},{c})");
            }
        }
        // 2-D dense dequantise to BF16
        let o_bf16 = p.pack("L0_W_o", true).unwrap().unwrap();
        assert_eq!(o_bf16.len(), hid * hid * 2);
        assert_eq!(
            bf(&o_bf16, 133 * hid + 199),
            bf16_to_f32(f32_to_bf16_rne(e4m3_to_f32(o_q[133 * hid + 199]) * o_sc[3]))
        );

        // 3-D fused expert Src::row_f32 exact f32 accuracy for both experts
        for e in 0..ne {
            let src_gu = p
                .src_expert(&format!("{lp}mlp.experts.gate_up_proj"), e as u64, 256, 256)
                .unwrap();
            assert!(src_gu.scale.unwrap().f32);
            assert!(src_gu.row_f32(130, &lut, &mut row_buf));
            let code = gu_q[(e * 256 + 130) * hid + 140];
            let want = e4m3_to_f32(code) * gu_sc[e * 4 + 1 * 2 + 1];
            assert_eq!(row_buf[140], want, "3D fused expert {e} gate_up row_f32");
        }
        // Dequantised L0_EW12 / L0_EW3 verify expert 1 up-proj and down-proj
        let ew12 = p.pack("L0_EW12", true).unwrap().unwrap();
        assert_eq!(ew12.len(), ne * 2 * ef * hid * 2);
        let idx12 = (1 * 2 * ef + ef + 2) * hid + 140;
        assert_eq!(
            bf(&ew12, idx12),
            bf16_to_f32(f32_to_bf16_rne(e4m3_to_f32(gu_q[idx12]) * gu_sc[4 + 2 + 1]))
        );
        let ew3 = p.pack("L0_EW3", true).unwrap().unwrap();
        assert_eq!(ew3.len(), ne * hid * ef * 2);
        let idx3 = (1 * hid + 135) * ef + 11;
        assert_eq!(
            bf(&ew3, idx3),
            bf16_to_f32(f32_to_bf16_rne(e4m3_to_f32(dn_q[idx3]) * dn_sc[3]))
        );

        // PACKED_KEYS (L0_ES12, L0_ES3) must convert F32 block scales to 2-byte BF16 (never raw F32)
        let es12 = p.pack("L0_ES12", true).unwrap().unwrap();
        assert_eq!(es12.len(), gu_sc.len() * 2);
        for (i, &v) in gu_sc.iter().enumerate() {
            assert_eq!(
                u16::from_le_bytes([es12[2 * i], es12[2 * i + 1]]),
                f32_to_bf16_rne(v),
                "L0_ES12[{i}]"
            );
        }
        let es3 = p.pack("L0_ES3", true).unwrap().unwrap();
        assert_eq!(es3.len(), dn_sc.len() * 2);
        for (i, &v) in dn_sc.iter().enumerate() {
            assert_eq!(
                u16::from_le_bytes([es3[2 * i], es3[2 * i + 1]]),
                f32_to_bf16_rne(v),
                "L0_ES3[{i}]"
            );
        }

        // Unsupported scale dtype (e.g. F16) is rejected cleanly
        let (_bad_store_dir, bad_store) = write_store(
            "f16_scale_inv_bad",
            &[
                (format!("{lp}self_attn.o_proj.weight"), "F8_E4M3", vec![256, 256], o_q),
                (format!("{lp}self_attn.o_proj.weight_scale_inv"), "F16", vec![2, 2], vec![0u8; 8]),
            ],
        );
        let p_bad = ExtPacker::new(&bad_store, &spec, BTreeMap::new(), None);
        let err = p_bad.pack("L0_W_o", true).unwrap().unwrap_err();
        assert!(err.contains("expected BF16 or F32"), "{err}");
    }

    #[test]
    fn qwen4_hybrid_moe_fp8_packs_routed_fp8_and_lm_head_uses_hc_norm_sqrt_hidden() {
        use crate::engine::lm_head::{LmHeadPrecision, CAST_CS, CAST_SA, FP8_NAME, FP8_SCALE};
        let (hid, ef, sf, ne, hc, vocab) = (128usize, 128usize, 128usize, 2usize, 4usize, 256usize);
        let rw = hc * hid; // 512
        let cfg = r#"{
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "model_type": "qwen4_moe",
          "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 128, "num_hidden_layers": 1, "num_attention_heads": 1,
            "num_key_value_heads": 1, "head_dim": 128, "vocab_size": 256,
            "full_attention_interval": 1,
            "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "hc_count": 4, "hc_lowrank": 64, "ple_embed_dim": 128, "ple_layer_ids": [],
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_compress_ratio": 4, "indexer_budget": 1024
          }
        }"#;
        let mut spec = ModelSpec::from_config_json(cfg).unwrap();
        spec.moe_routed = true;
        spec.fp8_weights = false;
        spec.fp8_moe_experts = true;
        spec.lm_head = LmHeadPrecision::Fp8;

        let bf16_rows = |n: usize, seed: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|i| {
                    f32_to_bf16_rne(((i + seed * 11) % 37) as f32 * 0.01 - 0.18).to_le_bytes()
                })
                .collect()
        };
        let lp = "model.language_model.layers.0.";
        // Choose hc_norm weight so max_i |1 + w_i| = 1.5:
        //   - Using sqrt(hidden = 128): bound = 11.3137 * 1.5 = 16.97 -> 240 / 16.97 = 14.14 -> k = 3 (cs = 8.0)
        //   - Wrong sqrt(S * H = 512): bound = 22.6274 * 1.5 = 33.94 -> 240 / 33.94 = 7.07 -> k = 2 (cs = 4.0)
        // Thus k == 3 (cs == 8.0) strictly proves sqrt(spec.hidden) is used, NOT sqrt(w.len())!
        let mut hc_w = vec![0.0f32; rw];
        hc_w[rw - 1] = 0.5; // |1 + 0.5| = 1.5 in the last stream
        let hc_w_bytes: Vec<u8> = hc_w
            .iter()
            .flat_map(|&v| f32_to_bf16_rne(v).to_le_bytes())
            .collect();
        // Put F8_E4M3 + F32 scale on o_proj to also verify dense block-FP8 dequantizes to BF16 in hybrid mode
        let o_q = vec![0x38u8; hid * hid]; // e4m3(0x38) = 1.0
        let o_sc = 0.25f32.to_le_bytes().to_vec();
        let entries = vec![
            (format!("{lp}self_attn.o_proj.weight"), "F8_E4M3", vec![hid as u64, hid as u64], o_q),
            (format!("{lp}self_attn.o_proj.weight_scale_inv"), "F32", vec![1, 1], o_sc),
            (format!("{lp}mlp.experts.gate_up_proj"), "BF16", vec![ne as u64, (2 * ef) as u64, hid as u64], bf16_rows(ne * 2 * ef * hid, 1)),
            (format!("{lp}mlp.experts.down_proj"), "BF16", vec![ne as u64, hid as u64, ef as u64], bf16_rows(ne * hid * ef, 2)),
            (format!("{lp}mlp.shared_expert.gate_proj.weight"), "BF16", vec![sf as u64, hid as u64], bf16_rows(sf * hid, 3)),
            ("lm_head.weight".to_string(), "BF16", vec![vocab as u64, hid as u64], bf16_rows(vocab * hid, 4)),
            ("model.language_model.hyper_connection_mixer.hc_norm.weight".to_string(), "BF16", vec![rw as u64], hc_w_bytes),
        ];
        let (_store_dir, store) = write_store("q4_hybrid_lm8", &entries);
        let mut act = BTreeMap::new();
        act.insert("L0_h2".to_string(), ActScale { k: 2, amax: 20.0, rms: 1.0 });
        act.insert("L0_me".to_string(), ActScale { k: 3, amax: 10.0, rms: 0.0 });
        let p = ExtPacker::new(&store, &spec, act, None);

        // Routed experts + their scales + fallback moe_hf8 cast scales pack cleanly
        assert_eq!(p.pack("L0_EW12", true).unwrap().unwrap().len(), ne * 2 * ef * hid);
        assert_eq!(p.pack("L0_EW12_scale", true).unwrap().unwrap().len(), ne * 2 * ef * 4);
        assert_eq!(p.pack("L0_EW3", true).unwrap().unwrap().len(), ne * hid * ef);
        assert_eq!(p.pack("L0_EW3_scale", true).unwrap().unwrap().len(), ne * hid * 4);
        assert_eq!(p.pack("L0_EW_int_sa", true).unwrap().unwrap().len(), ne * 4);
        assert_eq!(p.pack("L0_h2_cs", true).unwrap().unwrap().as_ref(), &4.0f32.to_le_bytes());
        assert_eq!(p.pack("L0_h2_sa", true).unwrap().unwrap().as_ref(), &0.25f32.to_le_bytes());

        // Dense projections stay BF16 (block-FP8 dense dequantizes to BF16; no dense _scale)
        let o_bf16 = p.pack("L0_W_o", true).unwrap().unwrap();
        assert_eq!(o_bf16.len(), hid * hid * 2);
        assert_eq!(bf16_to_f32(u16::from_le_bytes([o_bf16[0], o_bf16[1]])), 0.25);
        assert!(p.pack("L0_W_o_scale", true).is_none());
        assert!(p.pack("L0_W_gate_scale", true).is_none());
        // Shared expert packs as BF16 (`sf * hid * 2` bytes)
        assert_eq!(p.pack("L0_W_gate", true).unwrap().unwrap().len(), sf * hid * 2);

        // Qwen4 FP8 lm_head codes, row scales, and analytical sqrt(hidden) cast scale
        assert_eq!(p.pack(FP8_NAME, true).unwrap().unwrap().len(), vocab * hid);
        assert_eq!(p.pack(FP8_SCALE, true).unwrap().unwrap().len(), vocab * 4);
        let cs = f32::from_le_bytes(p.pack(CAST_CS, true).unwrap().unwrap().as_ref().try_into().unwrap());
        let sa = f32::from_le_bytes(p.pack(CAST_SA, true).unwrap().unwrap().as_ref().try_into().unwrap());
        assert_eq!(cs, 8.0, "must use sqrt(hidden=128) -> k=3, NOT sqrt(S*H=512) -> k=2");
        assert_eq!(sa, 0.125);
    }
}
