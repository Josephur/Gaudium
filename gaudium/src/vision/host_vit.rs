//! Host-CPU vision tower for the Qwen3.5 / 3.8 / Qwen4 ViT architecture (issue #283).
//!
//! Runs the entire image tower on host CPU from system RAM so zero HBM is planned or allocated
//! for vision:
//! - Weights stay in host RAM in compact BF16 (pre-packed into 16-column panels for AVX2+FMA
//!   streaming without needing `qr_W` / `kr_W` copies).
//! - Per-image working memory is allocated on demand in one `AnonMap` slab (backed by huge pages,
//!   checked against the verified host-memory budget before allocation) and unmapped immediately
//!   when the image's encode returns.
//! - Bidirectional self-attention runs in tiles (online softmax, O(1) working memory per thread),
//!   and the block MLP and merger run in patch/token strips, so peak host working memory is
//!   strictly linear in the patch count `N` instead of growing with `N^2`.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::hostmem::{AnonMap, HostMemory, HUGE_PAGE};
use crate::safetensors::SafetensorsStore;
use crate::verified::{align_up, vis_host_admit, vis_host_budget, vis_host_work_bytes};
use crate::vision::packer::{merge_order, pos_embed, VisionPacker};
use crate::vision::preprocess::PreparedImage;
use crate::vision::VisionSpec;

const LAYER_NORM_EPS: f32 = 1e-6;

/// Safety reserve kept free on the host/cgroup so an image encode never triggers OOM (1 GiB).
pub const HOST_VISION_RESERVE_BYTES: u64 = 1 << 30;

/// Register tile dimensions for the AVX2+FMA / scalar microkernel.
const MR: usize = 6;
const NR: usize = 16;

/// Cache blocking for linear GEMMs.
const MC_TILE: usize = 48; // multiple of MR (6)
const NC_TILE: usize = 128; // multiple of NR (16)
const KC_BLOCK: usize = 256;

/// Strip sizes for linear QKV / MLP and Merger so intermediate activations stay O(1) in N.
const STRIP_PATCHES: usize = 1024;
const MERGE_STRIP_TOKENS: usize = 512;

/// Tiled online-softmax attention block sizes (O(1) scratch per thread).
const ATTN_BQ: usize = 48; // multiple of MR (6)
const ATTN_BK: usize = 128; // multiple of NR (16)

/// Per-thread scratch allowance counted in the verified host-memory admission.
const PER_THREAD_SCRATCH_BYTES: u64 = 2 * 1024 * 1024;

/// Number of worker threads for host vision compute.
/// On wide SMT hosts (> 24 logical CPUs) dense FMA-bound GEMMs run fastest near physical core
/// count (avoiding L1/L2 cache contention between sibling hardware threads).
fn host_vision_threads() -> usize {
    let n = std::thread::available_parallelism().map_or(1, |p| p.get());
    if n > 24 {
        (n / 2).max(24).min(n)
    } else {
        n.max(1)
    }
}

/// Linear per-patch working bytes inside the per-image `AnonMap` slab:
/// `x`, `norm_x`, `q_h`, `k_h`, `v_h` (5 * hidden f32) + `cos`/`sin` (head_dim f32).
pub fn host_per_patch_bytes(vs: &VisionSpec) -> u64 {
    (5 * vs.hidden + vs.head_dim()) * 4
}

/// Fixed (patch-count-independent) working bytes inside the per-image `AnonMap` slab:
/// strip scratch (shared across patch-embed `patch_row`, QKV `3*hidden`, MLP `intermediate`,
/// and Merger `merged_width`), merger output strip, and 64-byte section alignment slack across
/// all 9 slab partitions.
pub fn host_fixed_slab_bytes(vs: &VisionSpec) -> u64 {
    let strip_elems = (STRIP_PATCHES as u64 * vs.intermediate)
        .max(STRIP_PATCHES as u64 * 3 * vs.hidden)
        .max(STRIP_PATCHES as u64 * vs.patch_row())
        .max(MERGE_STRIP_TOKENS as u64 * vs.merged_width());
    let strip_bytes = align_up(strip_elems * 4, 64);
    let merge_out_bytes = align_up(MERGE_STRIP_TOKENS as u64 * vs.out_hidden * 4, 64);
    // 9 slab partitions, each rounded up to 64 bytes (at most 64 bytes slack per partition).
    strip_bytes + merge_out_bytes + 9 * 64
}

/// Fixed (patch-count-independent) working bytes for one image encode:
/// fixed slab buffers plus per-thread packing/attention scratch.
pub fn host_fixed_work_bytes(vs: &VisionSpec) -> u64 {
    let threads = host_vision_threads() as u64;
    host_fixed_slab_bytes(vs) + threads * PER_THREAD_SCRATCH_BYTES
}

/// Output embedding bytes (BF16) for `image_tokens` decoder tokens.
pub fn host_emb_bytes(vs: &VisionSpec, image_tokens: u64) -> Option<u64> {
    image_tokens
        .checked_mul(vs.out_hidden)?
        .checked_mul(2)
}

/// Total host working bytes needed to encode an image of `n_patches` patches while holding
/// `request_image_tokens` BF16 embedding rows, via the verified `vis_host_work_bytes`
/// (huge-page aligned slab + embeddings).
pub fn host_encode_need_bytes(
    vs: &VisionSpec,
    n_patches: u64,
    request_image_tokens: u64,
) -> Option<u64> {
    let emb = host_emb_bytes(vs, request_image_tokens)?;
    vis_host_work_bytes(
        n_patches,
        host_per_patch_bytes(vs),
        host_fixed_work_bytes(vs),
        emb,
        HUGE_PAGE,
    )
}

/// Diagnostic estimate of the largest patch count (multiple of `patches_per_token`) whose linear
/// working memory fits inside `budget_bytes` (used only for error message reporting).
pub fn host_max_patches_for_budget(vs: &VisionSpec, budget_bytes: u64) -> u64 {
    let ppt = vs.patches_per_token();
    if ppt == 0 {
        return 0;
    }
    let emb_per_patch = (vs.out_hidden * 2).div_ceil(ppt);
    let per_patch = host_per_patch_bytes(vs).saturating_add(emb_per_patch);
    if per_patch == 0 {
        return 0;
    }
    let fixed = host_fixed_work_bytes(vs).saturating_add(HUGE_PAGE);
    let raw = budget_bytes.saturating_sub(fixed) / per_patch;
    raw - (raw % ppt)
}

/// Checks whether encoding an image of `n_patches` patches (within a request of
/// `request_image_tokens` total image tokens) fits the host-memory budget (`configured_budget_bytes`
/// where 0 = automatic against live available host/cgroup memory minus reserve).
/// Delegates every decision to the verified `vis_host_work_bytes`, `vis_host_budget`, and
/// `vis_host_admit`.
pub fn check_host_vision_admit(
    vs: &VisionSpec,
    n_patches: u64,
    request_image_tokens: u64,
    configured_budget_bytes: u64,
    mem: &HostMemory,
) -> Result<u64, String> {
    let avail = mem.available();
    let budget = vis_host_budget(configured_budget_bytes, avail, HOST_VISION_RESERVE_BYTES);
    let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
    let gib = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
    let Some(need) = host_encode_need_bytes(vs, n_patches, request_image_tokens) else {
        return Err(format!(
            "image of {n_patches} patches ({request_image_tokens} tokens) overflows host vision memory accounting"
        ));
    };
    if !vis_host_admit(need, configured_budget_bytes, avail, HOST_VISION_RESERVE_BYTES) {
        let max_p = host_max_patches_for_budget(vs, budget);
        let cfg_note = if configured_budget_bytes > 0 {
            format!("configured budget {:.1} MiB, ", mib(configured_budget_bytes))
        } else {
            String::new()
        };
        return Err(format!(
            "image of {n_patches} patches ({request_image_tokens} tokens) needs {:.1} MiB of host memory to encode, exceeding the effective host vision budget of {:.1} MiB ({cfg_note}available {:.2} GiB minus {:.2} GiB reserve; at most {max_p} patches fit now; {})",
            mib(need),
            mib(budget),
            gib(avail),
            gib(HOST_VISION_RESERVE_BYTES),
            mem.describe()
        ));
    }
    Ok(need)
}

/// A linear weight matrix `[out_dim, in_dim]` stored in host RAM as BF16 pre-packed into
/// `NR`-column (`16`-column) `k`-major panels: `[n_panels][in_dim][NR]` (`u16`), plus bias in F32.
/// Packing once at load adds zero memory overhead for dimensions divisible by 16 and lets the
/// AVX2+FMA microkernel stream weights sequentially without transposing.
#[derive(Clone)]
struct PackedLinear {
    out_dim: usize,
    in_dim: usize,
    n_panels: usize,
    /// Layout: `panel * (in_dim * NR) + k * NR + j` for `j in 0..NR`.
    w_packed: Vec<u16>,
    bias: Vec<f32>,
}

impl PackedLinear {
    /// Packs row-major BF16 bytes `[out_dim, in_dim]` and BF16 bias `[out_dim]`.
    fn from_bf16_bytes(w_bytes: &[u8], b_bytes: &[u8], out_dim: usize, in_dim: usize) -> Self {
        debug_assert_eq!(w_bytes.len(), out_dim * in_dim * 2);
        debug_assert_eq!(b_bytes.len(), out_dim * 2);
        let n_panels = out_dim.div_ceil(NR);
        let mut w_packed = vec![0u16; n_panels * in_dim * NR];
        for p in 0..n_panels {
            let n0 = p * NR;
            let nr = NR.min(out_dim - n0);
            let dst_base = p * in_dim * NR;
            for j in 0..nr {
                let src_row = &w_bytes[(n0 + j) * in_dim * 2..(n0 + j + 1) * in_dim * 2];
                for (k, c) in src_row.as_chunks::<2>().0.iter().enumerate() {
                    w_packed[dst_base + k * NR + j] = u16::from_le_bytes(*c);
                }
            }
        }
        let bias: Vec<f32> = b_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect();
        Self {
            out_dim,
            in_dim,
            n_panels,
            w_packed,
            bias,
        }
    }

    fn host_bytes(&self) -> u64 {
        (self.w_packed.len() * 2 + self.bias.len() * 4) as u64
    }
}

#[derive(Clone)]
struct LayerNormWeights {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNormWeights {
    fn from_f32_bytes(w_bytes: &[u8], b_bytes: &[u8], dim: usize) -> Self {
        let decode = |src: &[u8]| -> Vec<f32> {
            debug_assert_eq!(src.len(), dim * 4);
            src.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };
        Self {
            w: decode(w_bytes),
            b: decode(b_bytes),
        }
    }

    fn host_bytes(&self) -> u64 {
        ((self.w.len() + self.b.len()) * 4) as u64
    }
}

#[derive(Clone)]
struct BlockWeights {
    n1: LayerNormWeights,
    /// Fused `[3 * hidden, hidden]` QKV weight (no `qr_W` / `kr_W` needed on host).
    qkv: PackedLinear,
    o: PackedLinear,
    n2: LayerNormWeights,
    fc1: PackedLinear,
    fc2: PackedLinear,
}

impl BlockWeights {
    fn host_bytes(&self) -> u64 {
        self.n1.host_bytes()
            + self.qkv.host_bytes()
            + self.o.host_bytes()
            + self.n2.host_bytes()
            + self.fc1.host_bytes()
            + self.fc2.host_bytes()
    }
}

/// Host-resident vision tower weights and per-request BF16 output embeddings.
/// Holds zero per-image working buffers at rest.
pub struct HostVision {
    vs: VisionSpec,
    budget_bytes: u64,
    patch: PackedLinear,
    pos_table: Vec<u16>,
    blocks: Vec<BlockWeights>,
    m_norm: LayerNormWeights,
    m_fc1: PackedLinear,
    m_fc2: PackedLinear,
    /// Current request's merged embeddings `[total_tokens * out_hidden]` BF16, allocated on
    /// demand for an image request and cleared afterwards.
    request_emb: Vec<u16>,
    request_tokens: usize,
}

impl HostVision {
    /// Loads and packs the vision tower weights into host RAM (compact BF16). Nothing is
    /// allocated on the card and no per-image working buffers are reserved here.
    pub fn load(
        store: &SafetensorsStore,
        vs: &VisionSpec,
        budget_bytes: u64,
    ) -> Result<Self, String> {
        let packer = VisionPacker::new(store, vs);
        let h = vs.hidden as usize;
        let inter = vs.intermediate as usize;
        let row = vs.patch_row() as usize;
        let mw = vs.merged_width() as usize;
        let out = vs.out_hidden as usize;

        let patch = PackedLinear::from_bf16_bytes(
            &packer.pack("V_patch_W")?,
            &packer.pack("V_patch_b")?,
            h,
            row,
        );
        let pos_table = packer.pos_table()?;

        let mut blocks = Vec::with_capacity(vs.depth as usize);
        for l in 0..vs.depth {
            let n1 = LayerNormWeights::from_f32_bytes(
                &packer.pack(&format!("V{l}_n1_w"))?,
                &packer.pack(&format!("V{l}_n1_b"))?,
                h,
            );
            // Stitch Q, K, V back into one fused [3H, H] matrix (works identically for safetensors
            // and GGUF mmproj stores).
            let mut qkv_w = Vec::with_capacity(3 * h * h * 2);
            qkv_w.extend_from_slice(&packer.pack(&format!("V{l}_q_W"))?);
            qkv_w.extend_from_slice(&packer.pack(&format!("V{l}_k_W"))?);
            qkv_w.extend_from_slice(&packer.pack(&format!("V{l}_v_W"))?);
            let mut qkv_b = Vec::with_capacity(3 * h * 2);
            qkv_b.extend_from_slice(&packer.pack(&format!("V{l}_q_b"))?);
            qkv_b.extend_from_slice(&packer.pack(&format!("V{l}_k_b"))?);
            qkv_b.extend_from_slice(&packer.pack(&format!("V{l}_v_b"))?);
            let qkv = PackedLinear::from_bf16_bytes(&qkv_w, &qkv_b, 3 * h, h);

            let o = PackedLinear::from_bf16_bytes(
                &packer.pack(&format!("V{l}_o_W"))?,
                &packer.pack(&format!("V{l}_o_b"))?,
                h,
                h,
            );
            let n2 = LayerNormWeights::from_f32_bytes(
                &packer.pack(&format!("V{l}_n2_w"))?,
                &packer.pack(&format!("V{l}_n2_b"))?,
                h,
            );
            let fc1 = PackedLinear::from_bf16_bytes(
                &packer.pack(&format!("V{l}_fc1_W"))?,
                &packer.pack(&format!("V{l}_fc1_b"))?,
                inter,
                h,
            );
            let fc2 = PackedLinear::from_bf16_bytes(
                &packer.pack(&format!("V{l}_fc2_W"))?,
                &packer.pack(&format!("V{l}_fc2_b"))?,
                h,
                inter,
            );
            blocks.push(BlockWeights {
                n1,
                qkv,
                o,
                n2,
                fc1,
                fc2,
            });
        }

        let m_norm = LayerNormWeights::from_f32_bytes(
            &packer.pack("V_m_n_w")?,
            &packer.pack("V_m_n_b")?,
            h,
        );
        let m_fc1 = PackedLinear::from_bf16_bytes(
            &packer.pack("V_m_fc1_W")?,
            &packer.pack("V_m_fc1_b")?,
            mw,
            mw,
        );
        let m_fc2 = PackedLinear::from_bf16_bytes(
            &packer.pack("V_m_fc2_W")?,
            &packer.pack("V_m_fc2_b")?,
            out,
            mw,
        );

        Ok(Self {
            vs: vs.clone(),
            budget_bytes,
            patch,
            pos_table,
            blocks,
            m_norm,
            m_fc1,
            m_fc2,
            request_emb: Vec::new(),
            request_tokens: 0,
        })
    }

    /// Host RAM held permanently by the packed vision tower weights (bytes).
    pub fn weights_bytes(&self) -> u64 {
        let blocks: u64 = self.blocks.iter().map(BlockWeights::host_bytes).sum();
        self.patch.host_bytes()
            + (self.pos_table.len() * 2) as u64
            + blocks
            + self.m_norm.host_bytes()
            + self.m_fc1.host_bytes()
            + self.m_fc2.host_bytes()
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    /// Allocates the request's host embedding buffer for `total_tokens` image tokens, or frees it
    /// completely when `total_tokens == 0`.
    pub fn begin_request(&mut self, total_tokens: usize) -> Result<(), String> {
        if total_tokens == 0 {
            self.release_request_embeddings();
            return Ok(());
        }
        let need_elems = total_tokens
            .checked_mul(self.vs.out_hidden as usize)
            .ok_or("host vision embedding buffer size overflow")?;
        let need_bytes = (need_elems as u64)
            .checked_mul(2)
            .ok_or("host vision embedding bytes overflow")?;
        let mem = HostMemory::read();
        if !vis_host_admit(
            need_bytes,
            self.budget_bytes,
            mem.available(),
            HOST_VISION_RESERVE_BYTES,
        ) {
            return Err(format!(
                "request needs {:.1} MiB of host memory for {total_tokens} image embedding rows, exceeding the effective host vision budget",
                need_bytes as f64 / (1024.0 * 1024.0)
            ));
        }
        self.request_emb = vec![0u16; need_elems];
        self.request_tokens = total_tokens;
        Ok(())
    }

    /// Frees the current request's host embedding buffer back to zero capacity.
    pub fn release_request_embeddings(&mut self) {
        self.request_emb = Vec::new();
        self.request_tokens = 0;
    }

    /// Slice of BF16 bytes for embedding rows `[emb_row .. emb_row + n_rows)`.
    pub fn embeddings_bytes_slice(&self, emb_row: usize, n_rows: usize) -> Result<&[u8], String> {
        let out_h = self.vs.out_hidden as usize;
        let start = emb_row
            .checked_mul(out_h)
            .ok_or("host vision embedding row offset overflow")?;
        let end = emb_row
            .checked_add(n_rows)
            .and_then(|r| r.checked_mul(out_h))
            .ok_or("host vision embedding row end overflow")?;
        if end > self.request_emb.len() {
            return Err(format!(
                "host vision embeddings out of bounds: requested rows {emb_row}..{} of {}",
                emb_row + n_rows,
                self.request_tokens
            ));
        }
        let slice = &self.request_emb[start..end];
        // SAFETY: `u16` has no padding and target is little-endian (matching device BF16 bytes).
        Ok(unsafe {
            std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice))
        })
    }

    /// Encodes one image on the host CPU and writes its `img.n_tokens()` BF16 embedding rows at
    /// `emb_row` in `self.request_emb`.
    ///
    /// Allocates its working memory in one `AnonMap` slab (checked against the verified host
    /// memory budget first) and unmaps it immediately before returning.
    pub fn encode_image(&mut self, img: &PreparedImage, emb_row: usize) -> Result<(), String> {
        let n = img.n_patches();
        let m_tok = img.n_tokens();
        let out_h = self.vs.out_hidden as usize;
        if img.row_len as u64 != self.vs.patch_row() || img.pixels.len() != n * img.row_len {
            return Err("prepared image does not match this model's patch layout".into());
        }
        let emb_end = emb_row
            .checked_add(m_tok)
            .ok_or("host vision emb_row overflow")?;
        if emb_end > self.request_tokens {
            return Err(format!(
                "host vision embedding buffer holds {} tokens, need {emb_end}",
                self.request_tokens
            ));
        }

        // Verified host-memory admission check right before allocating the working slab.
        let mem = HostMemory::read();
        let _need = check_host_vision_admit(
            &self.vs,
            n as u64,
            self.request_tokens as u64,
            self.budget_bytes,
            &mem,
        )?;

        let mut emb = std::mem::take(&mut self.request_emb);
        let res = self.encode_into(img, &mut emb[emb_row * out_h..emb_end * out_h], &mem);
        self.request_emb = emb;
        res
    }

    /// Core host ViT forward pass writing BF16 merged rows into `out_bf16`.
    fn encode_into(
        &self,
        img: &PreparedImage,
        out_bf16: &mut [u16],
        mem: &HostMemory,
    ) -> Result<(), String> {
        let vs = &self.vs;
        let n = img.n_patches();
        let m_tok = img.n_tokens();
        let h = vs.hidden as usize;
        let nh = vs.n_heads as usize;
        let dh = vs.head_dim() as usize;
        let half = dh / 2;
        let inter = vs.intermediate as usize;
        let mw = vs.merged_width() as usize;
        let out_h = vs.out_hidden as usize;
        let patch_row = vs.patch_row() as usize;

        // Partition one anonymous huge-page-backed working slab; dropped (unmapped) at function exit.
        let align64 = |b: usize| (b + 63) & !63;
        let b_x = align64(n * h * 4);
        let b_norm = align64(n * h * 4);
        let b_q = align64(n * h * 4);
        let b_k = align64(n * h * 4);
        let b_v = align64(n * h * 4);
        let b_cos = align64(n * half * 4);
        let b_sin = align64(n * half * 4);
        let strip_elems = (STRIP_PATCHES.min(n) * inter)
            .max(STRIP_PATCHES.min(n) * 3 * h)
            .max(STRIP_PATCHES.min(n) * patch_row)
            .max(MERGE_STRIP_TOKENS.min(m_tok) * mw);
        let b_strip = align64(strip_elems * 4);
        let b_merge_out = align64(MERGE_STRIP_TOKENS.min(m_tok) * out_h * 4);

        let total_slab = b_x + b_norm + b_q + b_k + b_v + b_cos + b_sin + b_strip + b_merge_out;
        let mapped_bytes = AnonMap::mapped_len(total_slab as u64);
        let verified_slab_bytes = vis_host_work_bytes(
            n as u64,
            host_per_patch_bytes(vs),
            host_fixed_slab_bytes(vs),
            0,
            HUGE_PAGE,
        )
        .ok_or("host vision working slab size overflow")?;
        if mapped_bytes > verified_slab_bytes {
            return Err(format!(
                "host vision working slab ({mapped_bytes} B) exceeds verified plan ({verified_slab_bytes} B)"
            ));
        }
        let mut leave = mem.admit("host vision working slab", mapped_bytes)?;
        let mut slab = AnonMap::new(total_slab as u64, &mut leave)?;

        // Carve disjoint f32 slices out of the single 64-byte-aligned mapping.
        let raw = slab.as_mut_slice();
        let (s_x, rest) = raw.split_at_mut(b_x);
        let (s_norm, rest) = rest.split_at_mut(b_norm);
        let (s_q, rest) = rest.split_at_mut(b_q);
        let (s_k, rest) = rest.split_at_mut(b_k);
        let (s_v, rest) = rest.split_at_mut(b_v);
        let (s_cos, rest) = rest.split_at_mut(b_cos);
        let (s_sin, rest) = rest.split_at_mut(b_sin);
        let (s_strip, rest) = rest.split_at_mut(b_strip);
        let (s_merge_out, _) = rest.split_at_mut(b_merge_out);

        let as_f32_mut = |b: &mut [u8], len: usize| -> &mut [f32] {
            debug_assert!(b.len() >= len * 4);
            debug_assert!((b.as_ptr() as usize).is_multiple_of(4));
            // SAFETY: `AnonMap` is page-aligned and every slice offset is 64-byte aligned.
            unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<f32>(), len) }
        };

        let x = as_f32_mut(s_x, n * h);
        let norm_x = as_f32_mut(s_norm, n * h);
        let q_h = as_f32_mut(s_q, nh * n * dh);
        let k_h = as_f32_mut(s_k, nh * n * dh);
        let v_h = as_f32_mut(s_v, nh * n * dh);
        let cos = as_f32_mut(s_cos, n * half);
        let sin = as_f32_mut(s_sin, n * half);
        let strip = as_f32_mut(s_strip, strip_elems);
        let merge_out = as_f32_mut(s_merge_out, MERGE_STRIP_TOKENS.min(m_tok) * out_h);

        let threads = host_vision_threads();

        // 1. Patch embedding (in strips so input pixels convert BF16->F32 inside `strip`) + pos_embed
        let mut p0 = 0usize;
        while p0 < n {
            let m = STRIP_PATCHES.min(n - p0);
            let pix_f32 = &mut strip[..m * patch_row];
            let pix_src = &img.pixels[p0 * patch_row..(p0 + m) * patch_row];
            for (dst, &src) in pix_f32.iter_mut().zip(pix_src) {
                *dst = bf16_to_f32(src);
            }
            gemm_bf16_linear(
                pix_f32,
                &self.patch,
                &mut x[p0 * h..(p0 + m) * h],
                m,
                false,
                threads,
            );
            p0 += m;
        }
        {
            let pos = pos_embed(vs, &self.pos_table, img.grid_h, img.grid_w);
            for (xv, &pv) in x.iter_mut().zip(&pos) {
                *xv += bf16_to_f32(pv);
            }
        }

        // 2. Compact 2-D RoPE tables `[N, dh/2]` (shared across all heads)
        build_compact_rope(vs, img.grid_h, img.grid_w, cos, sin);
        let qscale = 1.0f32 / (dh as f32).sqrt();

        // 3. Transformer blocks (reusing the same slab across all `depth` blocks)
        for blk in &self.blocks {
            // 3a. LayerNorm 1
            layer_norm_rows(x, norm_x, &blk.n1, n, h, threads);

            // 3b. Fused QKV projection in strips + inline 2-D RoPE + scatter to head-major [nh, N, dh]
            let mut p0 = 0usize;
            while p0 < n {
                let m = STRIP_PATCHES.min(n - p0);
                let qkv_buf = &mut strip[..m * 3 * h];
                gemm_bf16_linear(
                    &norm_x[p0 * h..(p0 + m) * h],
                    &blk.qkv,
                    qkv_buf,
                    m,
                    false,
                    threads,
                );
                scatter_qkv_rope(
                    qkv_buf,
                    &cos[p0 * half..(p0 + m) * half],
                    &sin[p0 * half..(p0 + m) * half],
                    q_h,
                    k_h,
                    v_h,
                    p0,
                    m,
                    n,
                    nh,
                    dh,
                    qscale,
                    threads,
                );
                p0 += m;
            }

            // 3c. Tiled bidirectional online-softmax attention: [nh, N, dh] -> unheaded `norm_x [N, H]`
            tiled_attention(q_h, k_h, v_h, norm_x, n, nh, dh, threads);

            // 3d. Attention output projection + residual directly into `x`
            gemm_bf16_linear(norm_x, &blk.o, x, n, true, threads);

            // 3e. LayerNorm 2
            layer_norm_rows(x, norm_x, &blk.n2, n, h, threads);

            // 3f. Strip-chunked MLP + residual directly into `x`
            let mut p0 = 0usize;
            while p0 < n {
                let m = STRIP_PATCHES.min(n - p0);
                let mlp_buf = &mut strip[..m * inter];
                gemm_bf16_linear(
                    &norm_x[p0 * h..(p0 + m) * h],
                    &blk.fc1,
                    mlp_buf,
                    m,
                    false,
                    threads,
                );
                apply_gelu_inplace(mlp_buf, vs.gelu_tanh, threads);
                gemm_bf16_linear(
                    mlp_buf,
                    &blk.fc2,
                    &mut x[p0 * h..(p0 + m) * h],
                    m,
                    true,
                    threads,
                );
                p0 += m;
            }
        }

        // 4. Merger: LayerNorm -> zero-copy 2x2 merge view [M, 4H] -> fc1 -> exact GELU -> fc2 -> BF16
        layer_norm_rows(x, norm_x, &self.m_norm, n, h, threads);
        let mut t0 = 0usize;
        while t0 < m_tok {
            let m = MERGE_STRIP_TOKENS.min(m_tok - t0);
            let m_buf = &mut strip[..m * mw];
            gemm_bf16_linear(
                &norm_x[t0 * mw..(t0 + m) * mw],
                &self.m_fc1,
                m_buf,
                m,
                false,
                threads,
            );
            // Merger ALWAYS uses exact GELU (matching `vit.rs:366`).
            apply_gelu_inplace(m_buf, false, threads);
            let out_f32 = &mut merge_out[..m * out_h];
            gemm_bf16_linear(m_buf, &self.m_fc2, out_f32, m, false, threads);
            let dst = &mut out_bf16[t0 * out_h..(t0 + m) * out_h];
            for (o, &v) in dst.iter_mut().zip(out_f32.iter()) {
                *o = f32_to_bf16_rne(v);
            }
            t0 += m;
        }

        // `slab` drops here -> `munmap` immediately returns all working pages to the OS.
        drop(slab);
        Ok(())
    }
}

// ============================================================================
// Compact 2-D RoPE, LayerNorm, QKV scatter, and GELU
// ============================================================================

fn build_compact_rope(
    vs: &VisionSpec,
    grid_h: usize,
    grid_w: usize,
    cos: &mut [f32],
    sin: &mut [f32],
) {
    let dh = vs.head_dim() as usize;
    let half = dh / 2;
    let quarter = dh / 4;
    let inv: Vec<f32> = (0..quarter)
        .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / half as f32))
        .collect();
    for (p, (y, x)) in merge_order(grid_h, grid_w, vs.merge as usize)
        .into_iter()
        .enumerate()
    {
        let (row, col) = (y as f32, x as f32);
        let c_row = &mut cos[p * half..(p + 1) * half];
        let s_row = &mut sin[p * half..(p + 1) * half];
        for j in 0..quarter {
            let ang_r = row * inv[j];
            c_row[j] = ang_r.cos();
            s_row[j] = ang_r.sin();
            let ang_c = col * inv[j];
            c_row[quarter + j] = ang_c.cos();
            s_row[quarter + j] = ang_c.sin();
        }
    }
}

fn layer_norm_rows(
    x: &[f32],
    out: &mut [f32],
    ln: &LayerNormWeights,
    rows: usize,
    dim: usize,
    threads: usize,
) {
    let chunk_rows = rows.div_ceil(threads).max(16);
    let w = &ln.w;
    let b = &ln.b;
    let inv_dim = 1.0f32 / dim as f32;
    std::thread::scope(|sc| {
        for (ci, out_chunk) in out.chunks_mut(chunk_rows * dim).enumerate() {
            let r0 = ci * chunk_rows;
            let nr = out_chunk.len() / dim;
            let x_chunk = &x[r0 * dim..(r0 + nr) * dim];
            sc.spawn(move || {
                for r in 0..nr {
                    let xr = &x_chunk[r * dim..(r + 1) * dim];
                    let yr = &mut out_chunk[r * dim..(r + 1) * dim];
                    let mut sum = 0.0f32;
                    for &v in xr {
                        sum += v;
                    }
                    let mean = sum * inv_dim;
                    let mut var = 0.0f32;
                    for &v in xr {
                        let d = v - mean;
                        var += d * d;
                    }
                    let rstd = 1.0f32 / (var * inv_dim + LAYER_NORM_EPS).sqrt();
                    for c in 0..dim {
                        yr[c] = (xr[c] - mean) * rstd * w[c] + b[c];
                    }
                }
            });
        }
    });
}

#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);
// SAFETY: callers strictly partition writes into disjoint slices across worker threads.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

impl SendMutPtr {
    #[inline(always)]
    fn ptr(self) -> *mut f32 {
        self.0
    }
}

/// Scatters fused QKV strip `[m, 3 * H]` into head-major `q_h / k_h / v_h [nh, N, dh]` at row
/// offset `p0`, applying 2-D rotary embeddings (and `qscale` on Q) inline.
#[allow(clippy::too_many_arguments)]
fn scatter_qkv_rope(
    qkv: &[f32],
    cos: &[f32],
    sin: &[f32],
    q_h: &mut [f32],
    k_h: &mut [f32],
    v_h: &mut [f32],
    p0: usize,
    m: usize,
    n_total: usize,
    nh: usize,
    dh: usize,
    qscale: f32,
    threads: usize,
) {
    let h = nh * dh;
    let half = dh / 2;
    let q_ptr = SendMutPtr(q_h.as_mut_ptr());
    let k_ptr = SendMutPtr(k_h.as_mut_ptr());
    let v_ptr = SendMutPtr(v_h.as_mut_ptr());
    let rows_per = m.div_ceil(threads).max(16);
    std::thread::scope(|sc| {
        let mut r_start = 0usize;
        while r_start < m {
            let r_end = (r_start + rows_per).min(m);
            sc.spawn(move || {
                for r in r_start..r_end {
                    let base = r * 3 * h;
                    let q_src = &qkv[base..base + h];
                    let k_src = &qkv[base + h..base + 2 * h];
                    let v_src = &qkv[base + 2 * h..base + 3 * h];
                    let c_row = &cos[r * half..(r + 1) * half];
                    let s_row = &sin[r * half..(r + 1) * half];
                    let dst_p = p0 + r;
                    for head in 0..nh {
                        let off = (head * n_total + dst_p) * dh;
                        let h_off = head * dh;
                        // SAFETY: each thread owns a disjoint range of `dst_p` rows across all heads.
                        unsafe {
                            let qd = q_ptr.ptr().add(off);
                            let kd = k_ptr.ptr().add(off);
                            let vd = v_ptr.ptr().add(off);
                            for d in 0..half {
                                let c = c_row[d];
                                let s = s_row[d];
                                let q0 = q_src[h_off + d];
                                let q1 = q_src[h_off + half + d];
                                *qd.add(d) = (q0 * c - q1 * s) * qscale;
                                *qd.add(half + d) = (q1 * c + q0 * s) * qscale;
                                let k0 = k_src[h_off + d];
                                let k1 = k_src[h_off + half + d];
                                *kd.add(d) = k0 * c - k1 * s;
                                *kd.add(half + d) = k1 * c + k0 * s;
                            }
                            std::ptr::copy_nonoverlapping(v_src.as_ptr().add(h_off), vd, dh);
                        }
                    }
                }
            });
            r_start = r_end;
        }
    });
}

/// High-precision pure-Rust `erf(x)` (Abramowitz & Stegun 7.1.26 in `f64`, max error < 1.5e-7).
#[inline]
fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f64 } else { 1.0f64 };
    let ax = f64::from(x.abs());
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t) - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    (sign * (1.0 - poly * (-ax * ax).exp())) as f32
}

#[inline]
fn gelu_scalar(x: f32, tanh_approx: bool) -> f32 {
    if tanh_approx {
        const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
        0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh())
    } else {
        0.5 * x * (1.0 + erf_f32(x * std::f32::consts::FRAC_1_SQRT_2))
    }
}

fn apply_gelu_inplace(buf: &mut [f32], tanh_approx: bool, threads: usize) {
    let chunk = buf.len().div_ceil(threads).max(4096);
    std::thread::scope(|sc| {
        for part in buf.chunks_mut(chunk) {
            sc.spawn(move || {
                for v in part.iter_mut() {
                    *v = gelu_scalar(*v, tanh_approx);
                }
            });
        }
    });
}

// ============================================================================
// High-throughput AVX2+FMA 6x16 blocked SGEMM (BF16 packed weights & F32 attention)
// ============================================================================

/// Packs `mr <= MR` rows of `a[M, K]` starting at `(m0, k0)` for `kc` columns into `MR`-strided
/// `k`-major panel `dst[kc * MR]`.
#[inline]
fn pack_a_panel(a: &[f32], k_stride: usize, m0: usize, mr: usize, k0: usize, kc: usize, dst: &mut [f32]) {
    if mr == MR {
        for k in 0..kc {
            let kk = k0 + k;
            let o = k * MR;
            unsafe {
                let ap = a.as_ptr();
                *dst.get_unchecked_mut(o) = *ap.add(m0 * k_stride + kk);
                *dst.get_unchecked_mut(o + 1) = *ap.add((m0 + 1) * k_stride + kk);
                *dst.get_unchecked_mut(o + 2) = *ap.add((m0 + 2) * k_stride + kk);
                *dst.get_unchecked_mut(o + 3) = *ap.add((m0 + 3) * k_stride + kk);
                *dst.get_unchecked_mut(o + 4) = *ap.add((m0 + 4) * k_stride + kk);
                *dst.get_unchecked_mut(o + 5) = *ap.add((m0 + 5) * k_stride + kk);
            }
        }
    } else {
        for k in 0..kc {
            let kk = k0 + k;
            let o = k * MR;
            for i in 0..mr {
                dst[o + i] = a[(m0 + i) * k_stride + kk];
            }
            for i in mr..MR {
                dst[o + i] = 0.0;
            }
        }
    }
}

/// 6x16 AVX2+FMA microkernel: `c[6, 16] += a_pack[kc, 6] @ bf16_to_f32(b_pack[kc, 16])`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn microkernel_6x16_bf16_avx2(
    kc: usize,
    a_pack: *const f32,
    b_pack_bf16: *const u16,
    c: &mut [f32; MR * NR],
) {
    use std::arch::x86_64::*;

    let cp = c.as_mut_ptr();
    let mut c00 = _mm256_loadu_ps(cp);
    let mut c01 = _mm256_loadu_ps(cp.add(8));
    let mut c10 = _mm256_loadu_ps(cp.add(16));
    let mut c11 = _mm256_loadu_ps(cp.add(24));
    let mut c20 = _mm256_loadu_ps(cp.add(32));
    let mut c21 = _mm256_loadu_ps(cp.add(40));
    let mut c30 = _mm256_loadu_ps(cp.add(48));
    let mut c31 = _mm256_loadu_ps(cp.add(56));
    let mut c40 = _mm256_loadu_ps(cp.add(64));
    let mut c41 = _mm256_loadu_ps(cp.add(72));
    let mut c50 = _mm256_loadu_ps(cp.add(80));
    let mut c51 = _mm256_loadu_ps(cp.add(88));

    let mut ap = a_pack;
    let mut bp = b_pack_bf16;
    for _ in 0..kc {
        let w0 = _mm_loadu_si128(bp as *const __m128i);
        let w1 = _mm_loadu_si128(bp.add(8) as *const __m128i);
        let b0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w0), 16));
        let b1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w1), 16));

        let a0 = _mm256_broadcast_ss(&*ap);
        c00 = _mm256_fmadd_ps(a0, b0, c00);
        c01 = _mm256_fmadd_ps(a0, b1, c01);

        let a1 = _mm256_broadcast_ss(&*ap.add(1));
        c10 = _mm256_fmadd_ps(a1, b0, c10);
        c11 = _mm256_fmadd_ps(a1, b1, c11);

        let a2 = _mm256_broadcast_ss(&*ap.add(2));
        c20 = _mm256_fmadd_ps(a2, b0, c20);
        c21 = _mm256_fmadd_ps(a2, b1, c21);

        let a3 = _mm256_broadcast_ss(&*ap.add(3));
        c30 = _mm256_fmadd_ps(a3, b0, c30);
        c31 = _mm256_fmadd_ps(a3, b1, c31);

        let a4 = _mm256_broadcast_ss(&*ap.add(4));
        c40 = _mm256_fmadd_ps(a4, b0, c40);
        c41 = _mm256_fmadd_ps(a4, b1, c41);

        let a5 = _mm256_broadcast_ss(&*ap.add(5));
        c50 = _mm256_fmadd_ps(a5, b0, c50);
        c51 = _mm256_fmadd_ps(a5, b1, c51);

        ap = ap.add(MR);
        bp = bp.add(NR);
    }

    _mm256_storeu_ps(cp, c00);
    _mm256_storeu_ps(cp.add(8), c01);
    _mm256_storeu_ps(cp.add(16), c10);
    _mm256_storeu_ps(cp.add(24), c11);
    _mm256_storeu_ps(cp.add(32), c20);
    _mm256_storeu_ps(cp.add(40), c21);
    _mm256_storeu_ps(cp.add(48), c30);
    _mm256_storeu_ps(cp.add(56), c31);
    _mm256_storeu_ps(cp.add(64), c40);
    _mm256_storeu_ps(cp.add(72), c41);
    _mm256_storeu_ps(cp.add(80), c50);
    _mm256_storeu_ps(cp.add(88), c51);
}

/// Portable scalar 6x16 BF16 microkernel fallback.
fn microkernel_6x16_bf16_scalar(
    kc: usize,
    a_pack: &[f32],
    b_pack_bf16: &[u16],
    c: &mut [f32; MR * NR],
) {
    for k in 0..kc {
        let ar = &a_pack[k * MR..(k + 1) * MR];
        let br = &b_pack_bf16[k * NR..(k + 1) * NR];
        let mut bf = [0.0f32; NR];
        for j in 0..NR {
            bf[j] = bf16_to_f32(br[j]);
        }
        for i in 0..MR {
            let ai = ar[i];
            let cr = &mut c[i * NR..(i + 1) * NR];
            for j in 0..NR {
                cr[j] += ai * bf[j];
            }
        }
    }
}

/// 6x16 AVX2+FMA microkernel for F32 operands: `c[6, 16] += a_pack[kc, 6] @ b_pack[kc, 16]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn microkernel_6x16_f32_avx2(
    kc: usize,
    a_pack: *const f32,
    b_pack: *const f32,
    c: &mut [f32; MR * NR],
) {
    use std::arch::x86_64::*;

    let cp = c.as_mut_ptr();
    let mut c00 = _mm256_loadu_ps(cp);
    let mut c01 = _mm256_loadu_ps(cp.add(8));
    let mut c10 = _mm256_loadu_ps(cp.add(16));
    let mut c11 = _mm256_loadu_ps(cp.add(24));
    let mut c20 = _mm256_loadu_ps(cp.add(32));
    let mut c21 = _mm256_loadu_ps(cp.add(40));
    let mut c30 = _mm256_loadu_ps(cp.add(48));
    let mut c31 = _mm256_loadu_ps(cp.add(56));
    let mut c40 = _mm256_loadu_ps(cp.add(64));
    let mut c41 = _mm256_loadu_ps(cp.add(72));
    let mut c50 = _mm256_loadu_ps(cp.add(80));
    let mut c51 = _mm256_loadu_ps(cp.add(88));

    let mut ap = a_pack;
    let mut bp = b_pack;
    for _ in 0..kc {
        let b0 = _mm256_loadu_ps(bp);
        let b1 = _mm256_loadu_ps(bp.add(8));

        let a0 = _mm256_broadcast_ss(&*ap);
        c00 = _mm256_fmadd_ps(a0, b0, c00);
        c01 = _mm256_fmadd_ps(a0, b1, c01);

        let a1 = _mm256_broadcast_ss(&*ap.add(1));
        c10 = _mm256_fmadd_ps(a1, b0, c10);
        c11 = _mm256_fmadd_ps(a1, b1, c11);

        let a2 = _mm256_broadcast_ss(&*ap.add(2));
        c20 = _mm256_fmadd_ps(a2, b0, c20);
        c21 = _mm256_fmadd_ps(a2, b1, c21);

        let a3 = _mm256_broadcast_ss(&*ap.add(3));
        c30 = _mm256_fmadd_ps(a3, b0, c30);
        c31 = _mm256_fmadd_ps(a3, b1, c31);

        let a4 = _mm256_broadcast_ss(&*ap.add(4));
        c40 = _mm256_fmadd_ps(a4, b0, c40);
        c41 = _mm256_fmadd_ps(a4, b1, c41);

        let a5 = _mm256_broadcast_ss(&*ap.add(5));
        c50 = _mm256_fmadd_ps(a5, b0, c50);
        c51 = _mm256_fmadd_ps(a5, b1, c51);

        ap = ap.add(MR);
        bp = bp.add(NR);
    }

    _mm256_storeu_ps(cp, c00);
    _mm256_storeu_ps(cp.add(8), c01);
    _mm256_storeu_ps(cp.add(16), c10);
    _mm256_storeu_ps(cp.add(24), c11);
    _mm256_storeu_ps(cp.add(32), c20);
    _mm256_storeu_ps(cp.add(40), c21);
    _mm256_storeu_ps(cp.add(48), c30);
    _mm256_storeu_ps(cp.add(56), c31);
    _mm256_storeu_ps(cp.add(64), c40);
    _mm256_storeu_ps(cp.add(72), c41);
    _mm256_storeu_ps(cp.add(80), c50);
    _mm256_storeu_ps(cp.add(88), c51);
}

fn microkernel_6x16_f32_scalar(
    kc: usize,
    a_pack: &[f32],
    b_pack: &[f32],
    c: &mut [f32; MR * NR],
) {
    for k in 0..kc {
        let ar = &a_pack[k * MR..(k + 1) * MR];
        let br = &b_pack[k * NR..(k + 1) * NR];
        for i in 0..MR {
            let ai = ar[i];
            let cr = &mut c[i * NR..(i + 1) * NR];
            for j in 0..NR {
                cr[j] += ai * br[j];
            }
        }
    }
}

fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Computes `y[m, n] = (add_to_y ? y[m, n] : 0) + a[m, k] @ w^T + bias[n]` across `threads`
/// workers using dynamic `(m_tile, n_tile)` work stealing.
fn gemm_bf16_linear(
    a: &[f32],
    w: &PackedLinear,
    y: &mut [f32],
    m_rows: usize,
    add_to_y: bool,
    threads: usize,
) {
    let k_dim = w.in_dim;
    let n_dim = w.out_dim;
    let n_panels = w.n_panels;
    debug_assert_eq!(a.len(), m_rows * k_dim);
    debug_assert_eq!(y.len(), m_rows * n_dim);
    if m_rows == 0 || n_dim == 0 {
        return;
    }

    let use_avx2 = has_avx2_fma();
    let m_tiles = m_rows.div_ceil(MC_TILE);
    let panels_per_ntile = (NC_TILE / NR).max(1);
    let n_tiles = n_panels.div_ceil(panels_per_ntile);
    let total_tiles = m_tiles * n_tiles;
    let workers = threads.min(total_tiles).max(1);
    let next_tile = AtomicUsize::new(0);
    let y_ptr = SendMutPtr(y.as_mut_ptr());

    std::thread::scope(|sc| {
        for _ in 0..workers {
            let next_tile = &next_tile;
            sc.spawn(move || {
                let mut a_pack = vec![0.0f32; MC_TILE * KC_BLOCK];
                let mut tile_acc = vec![0.0f32; MC_TILE * NC_TILE];
                loop {
                    let tid = next_tile.fetch_add(1, Ordering::Relaxed);
                    if tid >= total_tiles {
                        break;
                    }
                    let mt = tid / n_tiles;
                    let nt = tid % n_tiles;
                    let m0 = mt * MC_TILE;
                    let mc = MC_TILE.min(m_rows - m0);
                    let p_start = nt * panels_per_ntile;
                    let p_end = (p_start + panels_per_ntile).min(n_panels);
                    let np = p_end - p_start;
                    let nc_padded = np * NR;
                    let n0 = p_start * NR;
                    let nc = (n_dim - n0).min(nc_padded);

                    // Initialize tile accumulator from bias (+ existing Y when `add_to_y`).
                    for i in 0..mc {
                        let dst = &mut tile_acc[i * nc_padded..i * nc_padded + nc];
                        if add_to_y {
                            // SAFETY: `(m0 + i, n0..n0 + nc)` belongs exclusively to this tile.
                            unsafe {
                                let yp = y_ptr.ptr().add((m0 + i) * n_dim + n0);
                                for j in 0..nc {
                                    dst[j] = *yp.add(j) + w.bias[n0 + j];
                                }
                            }
                        } else {
                            dst.copy_from_slice(&w.bias[n0..n0 + nc]);
                        }
                        for j in nc..nc_padded {
                            tile_acc[i * nc_padded + j] = 0.0;
                        }
                    }

                    let mr_blocks = mc.div_ceil(MR);
                    let mut k0 = 0usize;
                    while k0 < k_dim {
                        let kc = KC_BLOCK.min(k_dim - k0);
                        // Pack A[m0..m0+mc, k0..k0+kc] once and reuse across all `np` B panels.
                        for mb in 0..mr_blocks {
                            let mr = MR.min(mc - mb * MR);
                            pack_a_panel(
                                a,
                                k_dim,
                                m0 + mb * MR,
                                mr,
                                k0,
                                kc,
                                &mut a_pack[mb * kc * MR..(mb + 1) * kc * MR],
                            );
                        }
                        for pi in 0..np {
                            let panel = p_start + pi;
                            let b_off = panel * k_dim * NR + k0 * NR;
                            let b_slice = &w.w_packed[b_off..b_off + kc * NR];
                            for mb in 0..mr_blocks {
                                let mr = MR.min(mc - mb * MR);
                                let a_slice = &a_pack[mb * kc * MR..(mb + 1) * kc * MR];
                                let mut c_reg = [0.0f32; MR * NR];
                                for i in 0..mr {
                                    let row_off = (mb * MR + i) * nc_padded + pi * NR;
                                    c_reg[i * NR..(i + 1) * NR]
                                        .copy_from_slice(&tile_acc[row_off..row_off + NR]);
                                }
                                #[cfg(target_arch = "x86_64")]
                                {
                                    if use_avx2 {
                                        // SAFETY: AVX2+FMA verified; slices have exact kc*MR / kc*NR length.
                                        unsafe {
                                            microkernel_6x16_bf16_avx2(
                                                kc,
                                                a_slice.as_ptr(),
                                                b_slice.as_ptr(),
                                                &mut c_reg,
                                            );
                                        }
                                    } else {
                                        microkernel_6x16_bf16_scalar(kc, a_slice, b_slice, &mut c_reg);
                                    }
                                }
                                #[cfg(not(target_arch = "x86_64"))]
                                {
                                    let _ = use_avx2;
                                    microkernel_6x16_bf16_scalar(kc, a_slice, b_slice, &mut c_reg);
                                }
                                for i in 0..mr {
                                    let row_off = (mb * MR + i) * nc_padded + pi * NR;
                                    tile_acc[row_off..row_off + NR]
                                        .copy_from_slice(&c_reg[i * NR..(i + 1) * NR]);
                                }
                            }
                        }
                        k0 += kc;
                    }

                    // Write completed tile back to `y`.
                    for i in 0..mc {
                        // SAFETY: disjoint tile rectangle `(m0 + i, n0..n0 + nc)`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                tile_acc.as_ptr().add(i * nc_padded),
                                y_ptr.ptr().add((m0 + i) * n_dim + n0),
                                nc,
                            );
                        }
                    }
                }
            });
        }
    });
}

// ============================================================================
// Tiled bidirectional online-softmax attention (O(1) working memory per thread)
// ============================================================================

/// Computes bidirectional multi-head attention in tiles (`ATTN_BQ x ATTN_BK`) with online
/// softmax, writing unheaded `[N, nh * dh]` directly into `out`.
/// `q_h` is already scaled by `1 / sqrt(dh)` and both `q_h` and `k_h` already have 2-D RoPE.
#[allow(clippy::too_many_arguments)]
fn tiled_attention(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    out: &mut [f32],
    n: usize,
    nh: usize,
    dh: usize,
    threads: usize,
) {
    let h = nh * dh;
    let use_avx2 = has_avx2_fma();
    let q_tiles = n.div_ceil(ATTN_BQ);
    let total_jobs = nh * q_tiles;
    let workers = threads.min(total_jobs).max(1);
    let next_job = AtomicUsize::new(0);
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    let dh_panels = dh.div_ceil(NR);
    let dh_pad = dh_panels * NR;
    let bk_panels = ATTN_BK.div_ceil(NR);
    let bq_blocks = ATTN_BQ.div_ceil(MR);

    std::thread::scope(|sc| {
        for _ in 0..workers {
            let next_job = &next_job;
            sc.spawn(move || {
                // All attention working memory lives in these fixed O(1) thread-local buffers.
                let mut q_pack = vec![0.0f32; bq_blocks * dh * MR];
                let mut k_pack = vec![0.0f32; bk_panels * dh * NR];
                let mut scores = vec![0.0f32; ATTN_BQ * ATTN_BK];
                let mut p_pack = vec![0.0f32; bq_blocks * ATTN_BK * MR];
                let mut v_pack = vec![0.0f32; dh_panels * ATTN_BK * NR];
                let mut acc = vec![0.0f32; ATTN_BQ * dh_pad];
                let mut m_row = vec![f32::NEG_INFINITY; ATTN_BQ];
                let mut l_row = vec![0.0f32; ATTN_BQ];

                loop {
                    let jid = next_job.fetch_add(1, Ordering::Relaxed);
                    if jid >= total_jobs {
                        break;
                    }
                    let head = jid / q_tiles;
                    let qt = jid % q_tiles;
                    let q0 = qt * ATTN_BQ;
                    let bq = ATTN_BQ.min(n - q0);
                    let qb = bq.div_ceil(MR);

                    let q_head = &q_h[head * n * dh..(head + 1) * n * dh];
                    let k_head = &k_h[head * n * dh..(head + 1) * n * dh];
                    let v_head = &v_h[head * n * dh..(head + 1) * n * dh];

                    // Pack Q_tile[q0..q0+bq, 0..dh] once for the entire sweep over K/V.
                    for mb in 0..qb {
                        let mr = MR.min(bq - mb * MR);
                        pack_a_panel(
                            q_head,
                            dh,
                            q0 + mb * MR,
                            mr,
                            0,
                            dh,
                            &mut q_pack[mb * dh * MR..(mb + 1) * dh * MR],
                        );
                    }

                    m_row[..bq].fill(f32::NEG_INFINITY);
                    l_row[..bq].fill(0.0);
                    acc[..bq * dh_pad].fill(0.0);

                    let mut k0 = 0usize;
                    while k0 < n {
                        let bk = ATTN_BK.min(n - k0);
                        let kp_cnt = bk.div_ceil(NR);
                        let bk_pad = kp_cnt * NR;

                        // Pack K_tile[k0..k0+bk, 0..dh] -> k_pack[kp_cnt, dh, NR] (transpose).
                        for kp in 0..kp_cnt {
                            let j0 = kp * NR;
                            let nr = NR.min(bk - j0);
                            let dst = &mut k_pack[kp * dh * NR..(kp + 1) * dh * NR];
                            dst.fill(0.0);
                            for j in 0..nr {
                                let kr = &k_head[(k0 + j0 + j) * dh..(k0 + j0 + j + 1) * dh];
                                for d in 0..dh {
                                    dst[d * NR + j] = kr[d];
                                }
                            }
                        }

                        // 1. S[bq, bk] = Q_tile @ K_tile^T via 6x16 F32 microkernel.
                        for kp in 0..kp_cnt {
                            let b_slice = &k_pack[kp * dh * NR..(kp + 1) * dh * NR];
                            for mb in 0..qb {
                                let mr = MR.min(bq - mb * MR);
                                let a_slice = &q_pack[mb * dh * MR..(mb + 1) * dh * MR];
                                let mut c_reg = [0.0f32; MR * NR];
                                #[cfg(target_arch = "x86_64")]
                                {
                                    if use_avx2 {
                                        unsafe {
                                            microkernel_6x16_f32_avx2(
                                                dh,
                                                a_slice.as_ptr(),
                                                b_slice.as_ptr(),
                                                &mut c_reg,
                                            );
                                        }
                                    } else {
                                        microkernel_6x16_f32_scalar(dh, a_slice, b_slice, &mut c_reg);
                                    }
                                }
                                #[cfg(not(target_arch = "x86_64"))]
                                {
                                    let _ = use_avx2;
                                    microkernel_6x16_f32_scalar(dh, a_slice, b_slice, &mut c_reg);
                                }
                                for i in 0..mr {
                                    let dst = &mut scores[(mb * MR + i) * bk_pad + kp * NR
                                        ..(mb * MR + i) * bk_pad + (kp + 1) * NR];
                                    dst.copy_from_slice(&c_reg[i * NR..(i + 1) * NR]);
                                }
                            }
                        }

                        // 2. Online softmax over `scores[bq, bk]` -> `P` in place, rescaling `acc`.
                        for i in 0..bq {
                            let sr = &mut scores[i * bk_pad..i * bk_pad + bk];
                            let mut m_tile = f32::NEG_INFINITY;
                            for &v in sr.iter() {
                                if v > m_tile {
                                    m_tile = v;
                                }
                            }
                            let m_old = m_row[i];
                            let m_new = m_old.max(m_tile);
                            if m_old > f32::NEG_INFINITY && m_new > m_old {
                                let alpha = (m_old - m_new).exp();
                                l_row[i] *= alpha;
                                let ar = &mut acc[i * dh_pad..i * dh_pad + dh];
                                for v in ar.iter_mut() {
                                    *v *= alpha;
                                }
                            }
                            m_row[i] = m_new;
                            let mut sum_p = 0.0f32;
                            for v in sr.iter_mut() {
                                let p = (*v - m_new).exp();
                                *v = p;
                                sum_p += p;
                            }
                            l_row[i] += sum_p;
                        }

                        // Pack P[bq, bk] -> p_pack[qb, bk, MR] and V[k0..k0+bk, dh] -> v_pack[dh_panels, bk, NR].
                        for mb in 0..qb {
                            let mr = MR.min(bq - mb * MR);
                            pack_a_panel(
                                &scores,
                                bk_pad,
                                mb * MR,
                                mr,
                                0,
                                bk,
                                &mut p_pack[mb * bk * MR..(mb + 1) * bk * MR],
                            );
                        }
                        for dp in 0..dh_panels {
                            let d0 = dp * NR;
                            let nr = NR.min(dh - d0);
                            let dst = &mut v_pack[dp * bk * NR..(dp + 1) * bk * NR];
                            for k in 0..bk {
                                let vr = &v_head[(k0 + k) * dh + d0..(k0 + k) * dh + d0 + nr];
                                let dr = &mut dst[k * NR..(k + 1) * NR];
                                dr[..nr].copy_from_slice(vr);
                                for v in dr[nr..].iter_mut() {
                                    *v = 0.0;
                                }
                            }
                        }

                        // 3. acc[bq, dh] += P @ V_tile via 6x16 F32 microkernel.
                        for dp in 0..dh_panels {
                            let b_slice = &v_pack[dp * bk * NR..(dp + 1) * bk * NR];
                            for mb in 0..qb {
                                let mr = MR.min(bq - mb * MR);
                                let a_slice = &p_pack[mb * bk * MR..(mb + 1) * bk * MR];
                                let mut c_reg = [0.0f32; MR * NR];
                                for i in 0..mr {
                                    let off = (mb * MR + i) * dh_pad + dp * NR;
                                    c_reg[i * NR..(i + 1) * NR]
                                        .copy_from_slice(&acc[off..off + NR]);
                                }
                                #[cfg(target_arch = "x86_64")]
                                {
                                    if use_avx2 {
                                        unsafe {
                                            microkernel_6x16_f32_avx2(
                                                bk,
                                                a_slice.as_ptr(),
                                                b_slice.as_ptr(),
                                                &mut c_reg,
                                            );
                                        }
                                    } else {
                                        microkernel_6x16_f32_scalar(bk, a_slice, b_slice, &mut c_reg);
                                    }
                                }
                                #[cfg(not(target_arch = "x86_64"))]
                                {
                                    let _ = use_avx2;
                                    microkernel_6x16_f32_scalar(bk, a_slice, b_slice, &mut c_reg);
                                }
                                for i in 0..mr {
                                    let off = (mb * MR + i) * dh_pad + dp * NR;
                                    acc[off..off + NR]
                                        .copy_from_slice(&c_reg[i * NR..(i + 1) * NR]);
                                }
                            }
                        }

                        k0 += bk;
                    }

                    // Normalize by `l_row` and write unheaded into `out[q0+i, head*dh .. (head+1)*dh]`.
                    for i in 0..bq {
                        let inv_l = 1.0f32 / l_row[i];
                        let ar = &acc[i * dh_pad..i * dh_pad + dh];
                        // SAFETY: `(q0 + i, head*dh .. (head+1)*dh)` is disjoint for every `(head, qt)` job.
                        unsafe {
                            let dst = out_ptr.ptr().add((q0 + i) * h + head * dh);
                            for d in 0..dh {
                                *dst.add(d) = ar[d] * inv_l;
                            }
                        }
                    }
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::test_util::qwen38_vision_spec;

    fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn f32_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|&x| f32_to_bf16_rne(x).to_le_bytes())
            .collect()
    }

    #[test]
    fn erf_matches_known_values() {
        for (x, want) in [
            (0.0f32, 0.0f32),
            (0.5, 0.52049988),
            (1.0, 0.84270079),
            (2.0, 0.99532227),
            (-1.0, -0.84270079),
            (-3.0, -0.99997791),
        ] {
            assert!(
                (erf_f32(x) - want).abs() < 2e-6,
                "erf({x}) = {}, want {want}",
                erf_f32(x)
            );
        }
    }

    #[test]
    fn blocked_bf16_gemm_matches_scalar_reference() {
        // Test non-multiples of MR (6) and NR (16) and KC (256) too!
        for (m, k, n, add) in [(7, 19, 23, false), (55, 300, 145, true), (48, 256, 128, false)] {
            let a = det_f32(1, m * k, 1.0);
            let w_f32 = det_f32(2, n * k, 0.5);
            let b_f32 = det_f32(3, n, 0.25);
            let w_bytes = f32_to_bf16_bytes(&w_f32);
            let b_bytes = f32_to_bf16_bytes(&b_f32);
            let packed = PackedLinear::from_bf16_bytes(&w_bytes, &b_bytes, n, k);

            let mut y_got = det_f32(4, m * n, 0.3);
            let mut y_ref = y_got.clone();
            gemm_bf16_linear(&a, &packed, &mut y_got, m, add, 4);

            for i in 0..m {
                for j in 0..n {
                    let mut s = if add { y_ref[i * n + j] } else { 0.0 } + packed.bias[j];
                    for kk in 0..k {
                        let wv = bf16_to_f32(u16::from_le_bytes([
                            w_bytes[(j * k + kk) * 2],
                            w_bytes[(j * k + kk) * 2 + 1],
                        ]));
                        s += a[i * k + kk] * wv;
                    }
                    y_ref[i * n + j] = s;
                }
            }
            let max_diff = y_got
                .iter()
                .zip(&y_ref)
                .map(|(g, r)| (g - r).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "m={m} k={k} n={n} add={add}: max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn tiled_attention_matches_naive_full_attention() {
        // Test across multiple Q and K tiles (n = 175 > ATTN_BK = 128 and > ATTN_BQ = 48)
        let (n, nh, dh) = (175, 4, 24);
        let q = det_f32(10, nh * n * dh, 0.2);
        let k = det_f32(11, nh * n * dh, 0.2);
        let v = det_f32(12, nh * n * dh, 0.5);

        let mut got = vec![0.0f32; n * nh * dh];
        tiled_attention(&q, &k, &v, &mut got, n, nh, dh, 4);

        let mut want = vec![0.0f32; n * nh * dh];
        for head in 0..nh {
            let qh = &q[head * n * dh..(head + 1) * n * dh];
            let kh = &k[head * n * dh..(head + 1) * n * dh];
            let vh = &v[head * n * dh..(head + 1) * n * dh];
            for i in 0..n {
                let mut scores = vec![0.0f32; n];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..n {
                    let mut s = 0.0f32;
                    for d in 0..dh {
                        s += qh[i * dh + d] * kh[j * dh + d];
                    }
                    scores[j] = s;
                    mx = mx.max(s);
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    denom += *s;
                }
                for d in 0..dh {
                    let mut acc = 0.0f32;
                    for j in 0..n {
                        acc += scores[j] * vh[j * dh + d];
                    }
                    want[i * nh * dh + head * dh + d] = acc / denom;
                }
            }
        }
        let max_diff = got
            .iter()
            .zip(&want)
            .map(|(g, r)| (g - r).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 2e-5, "tiled attention max_diff={max_diff}");
    }

    #[test]
    fn host_vision_forward_matches_textbook_reference_end_to_end() {
        let mut vs = qwen38_vision_spec();
        vs.depth = 2;
        vs.hidden = 32;
        vs.n_heads = 4; // dh = 8
        vs.intermediate = 48;
        vs.in_channels = 3;
        vs.patch = 4;
        vs.temporal = 2;
        vs.merge = 2;
        vs.out_hidden = 40;
        vs.n_pos = 16; // 4 x 4
        vs.gelu_tanh = true;

        let h = vs.hidden as usize;
        let nh = vs.n_heads as usize;
        let dh = vs.head_dim() as usize;
        let inter = vs.intermediate as usize;
        let row = vs.patch_row() as usize;
        let mw = vs.merged_width() as usize;
        let out_h = vs.out_hidden as usize;

        let mk_lin = |seed: u64, o: usize, i: usize| -> PackedLinear {
            let wb = f32_to_bf16_bytes(&det_f32(seed, o * i, 0.15));
            let bb = f32_to_bf16_bytes(&det_f32(seed + 100, o, 0.05));
            PackedLinear::from_bf16_bytes(&wb, &bb, o, i)
        };
        let mk_ln = |seed: u64, d: usize| LayerNormWeights {
            w: det_f32(seed, d, 0.2).into_iter().map(|v| 1.0 + v).collect(),
            b: det_f32(seed + 100, d, 0.05),
        };

        let pos_table: Vec<u16> = det_f32(1, vs.n_pos as usize * h, 0.1)
            .into_iter()
            .map(f32_to_bf16_rne)
            .collect();
        let blocks: Vec<BlockWeights> = (0..2)
            .map(|l| BlockWeights {
                n1: mk_ln(10 + l * 20, h),
                qkv: mk_lin(11 + l * 20, 3 * h, h),
                o: mk_lin(12 + l * 20, h, h),
                n2: mk_ln(13 + l * 20, h),
                fc1: mk_lin(14 + l * 20, inter, h),
                fc2: mk_lin(15 + l * 20, h, inter),
            })
            .collect();

        let mut hv = HostVision {
            vs: vs.clone(),
            budget_bytes: 0,
            patch: mk_lin(2, h, row),
            pos_table: pos_table.clone(),
            blocks: blocks.clone(),
            m_norm: mk_ln(80, h),
            m_fc1: mk_lin(81, mw, mw),
            m_fc2: mk_lin(82, out_h, mw),
            request_emb: Vec::new(),
            request_tokens: 0,
        };

        // 6 x 8 patch grid = 48 patches -> 12 tokens
        let (gh, gw) = (6, 8);
        let n = gh * gw;
        let pixels: Vec<u16> = det_f32(99, n * row, 0.5)
            .into_iter()
            .map(f32_to_bf16_rne)
            .collect();
        let img = PreparedImage {
            src_width: gw * vs.patch as usize,
            src_height: gh * vs.patch as usize,
            width: gw * vs.patch as usize,
            height: gh * vs.patch as usize,
            grid_h: gh,
            grid_w: gw,
            row_len: row,
            merge: vs.merge as usize,
            pixels: pixels.clone(),
        };

        hv.begin_request(img.n_tokens()).unwrap();
        hv.encode_image(&img, 0).unwrap();
        let got: Vec<f32> = hv.request_emb.iter().map(|&v| bf16_to_f32(v)).collect();

        // Textbook scalar reference using `vit_rope_tables` from `packer.rs` directly
        let lin_ref = |x: &[f32], rows: usize, l: &PackedLinear| -> Vec<f32> {
            let mut y = vec![0.0f32; rows * l.out_dim];
            for r in 0..rows {
                for o in 0..l.out_dim {
                    let p = o / NR;
                    let j = o % NR;
                    let mut s = l.bias[o];
                    for k in 0..l.in_dim {
                        let wv = bf16_to_f32(l.w_packed[p * l.in_dim * NR + k * NR + j]);
                        s += x[r * l.in_dim + k] * wv;
                    }
                    y[r * l.out_dim + o] = s;
                }
            }
            y
        };
        let ln_ref = |x: &[f32], rows: usize, ln: &LayerNormWeights| -> Vec<f32> {
            let mut y = vec![0.0f32; rows * h];
            for r in 0..rows {
                let mean = x[r * h..(r + 1) * h].iter().sum::<f32>() / h as f32;
                let var = x[r * h..(r + 1) * h]
                    .iter()
                    .map(|&v| (v - mean) * (v - mean))
                    .sum::<f32>()
                    / h as f32;
                let rstd = 1.0 / (var + LAYER_NORM_EPS).sqrt();
                for c in 0..h {
                    y[r * h + c] = (x[r * h + c] - mean) * rstd * ln.w[c] + ln.b[c];
                }
            }
            y
        };

        let pix_f32: Vec<f32> = pixels.iter().map(|&v| bf16_to_f32(v)).collect();
        let mut x = lin_ref(&pix_f32, n, &hv.patch);
        let pos = pos_embed(&vs, &pos_table, gh, gw);
        for (xv, &pv) in x.iter_mut().zip(&pos) {
            *xv += bf16_to_f32(pv);
        }
        let rope = crate::vision::packer::vit_rope_tables(&vs, gh, gw);
        let rot_half = |u: &[f32]| -> Vec<f32> {
            let mut r = vec![0.0f32; dh];
            for d in 0..dh / 2 {
                r[d] = -u[d + dh / 2];
                r[d + dh / 2] = u[d];
            }
            r
        };
        for blk in &blocks {
            let h1 = ln_ref(&x, n, &blk.n1);
            let qkv = lin_ref(&h1, n, &blk.qkv);
            let mut q = vec![0.0f32; n * h];
            let mut k = vec![0.0f32; n * h];
            let mut v = vec![0.0f32; n * h];
            for p in 0..n {
                for head in 0..nh {
                    let o = p * h + head * dh;
                    let qr = rot_half(&qkv[p * 3 * h + head * dh..p * 3 * h + (head + 1) * dh]);
                    let kr = rot_half(
                        &qkv[p * 3 * h + h + head * dh..p * 3 * h + h + (head + 1) * dh],
                    );
                    for d in 0..dh {
                        q[o + d] = qkv[p * 3 * h + head * dh + d] * rope.cos_q[o + d]
                            + qr[d] * rope.sin_q[o + d];
                        k[o + d] = qkv[p * 3 * h + h + head * dh + d] * rope.cos_k[o + d]
                            + kr[d] * rope.sin_k[o + d];
                        v[o + d] = qkv[p * 3 * h + 2 * h + head * dh + d];
                    }
                }
            }
            let mut attn = vec![0.0f32; n * h];
            for head in 0..nh {
                for i in 0..n {
                    let mut sc = vec![0.0f32; n];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..n {
                        let mut s = 0.0f32;
                        for d in 0..dh {
                            s += q[i * h + head * dh + d] * k[j * h + head * dh + d];
                        }
                        sc[j] = s;
                        mx = mx.max(s);
                    }
                    let mut sum = 0.0f32;
                    for s in &mut sc {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    for d in 0..dh {
                        let mut acc = 0.0f32;
                        for j in 0..n {
                            acc += sc[j] * v[j * h + head * dh + d];
                        }
                        attn[i * h + head * dh + d] = acc / sum;
                    }
                }
            }
            let o = lin_ref(&attn, n, &blk.o);
            for (xv, ov) in x.iter_mut().zip(&o) {
                *xv += ov;
            }
            let h2 = ln_ref(&x, n, &blk.n2);
            let mut f1 = lin_ref(&h2, n, &blk.fc1);
            for v in &mut f1 {
                *v = gelu_scalar(*v, vs.gelu_tanh);
            }
            let f2 = lin_ref(&f1, n, &blk.fc2);
            for (xv, fv) in x.iter_mut().zip(&f2) {
                *xv += fv;
            }
        }
        let mn = ln_ref(&x, n, &hv.m_norm);
        let mut mf1 = lin_ref(&mn, img.n_tokens(), &hv.m_fc1);
        for v in &mut mf1 {
            *v = gelu_scalar(*v, false);
        }
        let mf2 = lin_ref(&mf1, img.n_tokens(), &hv.m_fc2);
        let want: Vec<f32> = mf2.into_iter().map(|v| bf16_to_f32(f32_to_bf16_rne(v))).collect();

        let max_diff = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff <= 1e-2, "end-to-end host ViT max_diff={max_diff}");
        // Verify cosine similarity is virtually 1.0
        let dot: f64 = got.iter().zip(&want).map(|(&a, &b)| a as f64 * b as f64).sum();
        let na: f64 = got.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = want.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb);
        assert!(cos > 0.99999, "cosine similarity too low: {cos}");
    }

    #[test]
    fn host_memory_admission_refuses_tight_budget_with_numbers() {
        let vs = qwen38_vision_spec();
        let mem = HostMemory::of_host(32 << 30);
        // 8192 patches needs ~240 MiB working memory; a 64 MiB budget refuses cleanly
        let err = check_host_vision_admit(&vs, 8192, 2048, 64 << 20, &mem).unwrap_err();
        assert!(err.contains("8192 patches"), "{err}");
        assert!(err.contains("64.0 MiB"), "{err}");
        assert!(err.contains("patches fit"), "{err}");
        // 512 MiB budget admits 8192 patches
        assert!(check_host_vision_admit(&vs, 8192, 2048, 512 << 20, &mem).is_ok());
        // Automatic budget (0) admits 65536 patches on 32 GiB host
        assert!(check_host_vision_admit(&vs, 65_536, 16_384, 0, &mem).is_ok());
        // Exhausted host (<= 1 GiB reserve) refuses even a tiny image
        let low = HostMemory::of_host(512 << 20);
        assert!(check_host_vision_admit(&vs, 256, 64, 0, &low).is_err());
        // Exact positive-cap equality is admitted
        let need = host_encode_need_bytes(&vs, 256, 64).unwrap();
        assert!(check_host_vision_admit(&vs, 256, 64, need, &mem).is_ok());
        assert!(check_host_vision_admit(&vs, 256, 64, need - 1, &mem).is_err());
        // Diagnostic max-patches estimate stays aligned and scales with budget
        let max_small = host_max_patches_for_budget(&vs, 128 << 20);
        let max_large = host_max_patches_for_budget(&vs, 512 << 20);
        assert_eq!(max_small % vs.patches_per_token(), 0);
        assert_eq!(max_large % vs.patches_per_token(), 0);
        assert!(max_large > max_small);
        assert_eq!(host_max_patches_for_budget(&vs, 0), 0);
    }

    #[test]
    fn host_slab_mapped_bytes_stay_within_verified_plan() {
        let mut wide = qwen38_vision_spec();
        // Exercise the patch_row-dominated strip branch as well as standard Qwen4/Qwen3.8 specs.
        wide.intermediate = 64;
        wide.hidden = 128;
        wide.n_heads = 4;
        wide.patch = 32;
        for vs in [qwen38_vision_spec(), wide] {
            for &n in &[4usize, 256, 1024, 8192] {
                let m_tok = n / vs.patches_per_token() as usize;
                let h = vs.hidden as usize;
                let half = (vs.head_dim() / 2) as usize;
                let inter = vs.intermediate as usize;
                let mw = vs.merged_width() as usize;
                let out_h = vs.out_hidden as usize;
                let patch_row = vs.patch_row() as usize;
                let align64 = |b: usize| (b + 63) & !63;
                let strip_elems = (STRIP_PATCHES.min(n) * inter)
                    .max(STRIP_PATCHES.min(n) * 3 * h)
                    .max(STRIP_PATCHES.min(n) * patch_row)
                    .max(MERGE_STRIP_TOKENS.min(m_tok) * mw);
                let total_slab = 5 * align64(n * h * 4)
                    + 2 * align64(n * half * 4)
                    + align64(strip_elems * 4)
                    + align64(MERGE_STRIP_TOKENS.min(m_tok) * out_h * 4);
                let mapped = AnonMap::mapped_len(total_slab as u64);
                let verified_slab = vis_host_work_bytes(
                    n as u64,
                    host_per_patch_bytes(&vs),
                    host_fixed_slab_bytes(&vs),
                    0,
                    HUGE_PAGE,
                )
                .unwrap();
                let need = host_encode_need_bytes(&vs, n as u64, m_tok as u64).unwrap();
                assert!(
                    mapped <= verified_slab,
                    "mapped {mapped} > verified_slab {verified_slab} (n={n})"
                );
                assert!(
                    verified_slab <= need,
                    "verified_slab {verified_slab} > need {need} (n={n})"
                );
            }
        }
    }
}
