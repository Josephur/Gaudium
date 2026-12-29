//! Gated DeltaProduct (GDP) linear recurrence for NemoChonk (Mistral 5) on the Direct engine.
//!
//! # Comparison with Qwen Gated DeltaNet (`engine::direct_gdn`)
//!
//! - **Shared directly:** the exact grid-rounded FMA chain definition (`kernels/tpc/gdn_grid.h`,
//!   `GRID = 0x1.8p-50f`), MME `DenseF32Batch::strict()` FP32 type `0x0e` chaining, Cody-Waite
//!   `EXPD` + compensated `log1p` softplus, single-SFU-LUT-per-loop discipline, two-sided conv
//!   rollback (`GDN_SIDES`), and 2-slot chunk state for zero-copy draft rollback without
//!   load-after-store.
//! - **Extended / new for GDP:**
//!   1. `HK == HV = H` (`repeat = 1`, even `H <= 64`: Nano 24, Flash 40),
//!      `DK = 128`, `DV = 64` (half of Qwen's 128: one 64-lane FP32 TPC vector per head).
//!   2. `num_householder = 3` delta-rule updates per token: decay applies only on step 0, steps 1
//!      and 2 have unit decay (`g = 0`), and `q` reads the state after step 2.
//!   3. Chunk size is **16 tokens = 48 sub-steps**: stacking 48 `k` rows and 16 `q` rows gives
//!      exactly **64 rows** (`kq {128, 64, H, n}`), so all four MME products fit `DenseF32Batch`
//!      dimensions `{64, 128}` with zero wasted query rows, no token ever straddles a chunk
//!      boundary, and prefix snapshots align cleanly on multiples of 16 tokens.
//!   4. Optional log-decay lower bound (`decay_lower_bound`: `None` on Nano, `Some(-20.0)` on
//!      Flash) applied before `exp(g)`.
//!   5. Mamba2 output gate: **gate before norm** (`RMSNorm(o * silu(z), norm_eps) * o_norm_w`)
//!      with per-head weights `[H * 64]` rather than Qwen's norm-before-gate with shared `[128]`.
//!
//! Every kernel (`gdp_gate`, `gdp_prep`, `gdp_preps`, `gdp_prepj`, `gdp_grid`, `gdp_coef`,
//! `gdp_rows`, `gdp_next`, `gdp_last`, `gdp_out`, `gdp_post`) takes `H` at runtime so one ELF
//! set serves both Nano and Flash without hardcoded dimensions.

use crate::engine::{
    direct_abi::{pin, Pinned},
    direct_graph::{exact, rows_space, space, Result, Take},
    direct_order::{self, Access},
    nemochonk::spec::GdpConfig,
};

#[cfg(test)]
mod card_tests;
use g2cf_exec::{
    arena::Span,
    packets::{dag::Operation, PacketError},
    tpc::{
        Element::{Bf16, F32, I32},
        IndexSpace, KernelSpec, Operand,
        Operand::{Input, Output},
        Tensor,
    },
};
use g2cf_mme_desc::{BLayout, DenseF32Batch, Fp32Matrix};

/// Tokens per GDP recurrence chunk (`16 tokens * 3 Householder steps = 48 sub-steps`).
pub const GDP_CHUNK_TOKENS: u32 = 16;
/// Householder sub-steps per chunk (`48`), leaving 16 rows in a 64-row `kq` matrix for queries.
pub const GDP_CHUNK_SUBSTEPS: u32 = 48;
/// Key head dimension (`128`).
pub const GDP_DK: u32 = 128;
/// Value head dimension (`64`).
pub const GDP_DV: u32 = 64;
/// Householder steps per token (`3`).
pub const GDP_HOUSEHOLDER: u32 = 3;
/// Causal depthwise convolution kernel width (`4`, retaining `3` history slots).
pub const GDP_CONV_KERNEL: u32 = 4;
/// Grid rounding constant matching `kernels/tpc/gdn_grid.h` (`3 * 2^-51 = 0x1.8p-50f`).
pub const GDP_GRID_C: f32 = f32::from_bits(0x26c0_0000);
/// Largest MME `DenseF32Batch` stack count (`heads * chunks <= 1024`).
pub const MAX_STACK: u32 = 1024;
/// Cache-line alignment required for Direct HBM spans (bytes).
pub const HBM_ALIGN: u64 = 128;

/// Splits a head-major span into two equal, 128B-aligned disjoint head halves `[0..H/2)` and `[H/2..H)`.
// TODO(rusty-bends-overhaul): half == s.bytes()/2 is a positive multiple of HBM_ALIGN (128B),
// and the two returned spans partition s contiguously without overlap.
pub(crate) fn split_span_halves(s: Span) -> Result<[Span; 2]> {
    let total = s.bytes();
    if total == 0 || !total.is_multiple_of(2 * HBM_ALIGN) {
        return Err(format!(
            "GDP head ping-pong requires span bytes ({total}) to be a positive multiple of {}",
            2 * HBM_ALIGN
        )
        .into());
    }
    let half = total / 2;
    Ok([s.subspan(0, half)?, s.subspan(half, half)?])
}

/// Validated runtime GDP kernel geometry derived from [`GdpConfig`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdpGeometry {
    pub heads: u32,
    pub dk: u32,
    pub dv: u32,
    pub householder: u32,
    pub conv_kernel: u32,
    pub conv_channels: u32,
    pub decay_lower_bound: Option<f32>,
    pub norm_eps: f32,
}

// TODO(rusty-bends-overhaul): two 64-channel heads fill each BF16 vector and all head gates fit one FP32 vector.
fn valid_heads(h: u32) -> bool {
    (2..=64).contains(&h) && h.is_multiple_of(2)
}

impl GdpGeometry {
    /// Validates a [`GdpConfig`] against the Direct GDP kernel contracts before opening a card.
    // TODO(rusty-bends-overhaul): prove validated GdpGeometry guarantees `heads` in `2..=64` even
    // (supporting full 24/40 heads and 2/4-card head-sharded 6/10/12/20), `conv_channels == 704 * heads`,
    // and every derived byte count fits u64.
    pub fn from_config(cfg: &GdpConfig, norm_eps: f64) -> Result<Self> {
        if cfg.n_qk_heads != cfg.n_v_heads {
            return Err(format!(
                "GDP Direct requires n_qk_heads == n_v_heads, got {} vs {}",
                cfg.n_qk_heads, cfg.n_v_heads
            )
            .into());
        }
        let heads = u32::try_from(cfg.n_qk_heads)
            .map_err(|_| format!("GDP head count {} overflows u32", cfg.n_qk_heads))?;
        if !valid_heads(heads) {
            return Err(format!(
                "GDP Direct requires heads in 2..=64 and even, got {heads}"
            )
            .into());
        }
        if cfg.qk_head_dim != u64::from(GDP_DK) || cfg.v_head_dim != u64::from(GDP_DV) {
            return Err(format!(
                "GDP Direct requires qk_head_dim={GDP_DK} and v_head_dim={GDP_DV}, got {} and {}",
                cfg.qk_head_dim, cfg.v_head_dim
            )
            .into());
        }
        if cfg.num_householder != u64::from(GDP_HOUSEHOLDER) {
            return Err(format!(
                "GDP Direct requires num_householder={GDP_HOUSEHOLDER}, got {}",
                cfg.num_householder
            )
            .into());
        }
        if cfg.conv_kernel_size != u64::from(GDP_CONV_KERNEL) {
            return Err(format!(
                "GDP Direct requires conv_kernel_size={GDP_CONV_KERNEL}, got {}",
                cfg.conv_kernel_size
            )
            .into());
        }
        if !norm_eps.is_finite() || norm_eps <= 0.0 {
            return Err(format!("invalid GDP norm_eps {norm_eps}").into());
        }
        let lb = match cfg.decay_lower_bound {
            Some(v) if v.is_finite() => Some(v as f32),
            Some(v) => return Err(format!("non-finite GDP decay_lower_bound {v}").into()),
            None => None,
        };
        Ok(Self {
            heads,
            dk: GDP_DK,
            dv: GDP_DV,
            householder: GDP_HOUSEHOLDER,
            conv_kernel: GDP_CONV_KERNEL,
            conv_channels: heads * (GDP_DK + GDP_HOUSEHOLDER * (GDP_DK + GDP_DV)),
            decay_lower_bound: lb,
            norm_eps: norm_eps as f32,
        })
    }

    /// Local geometry and the first global head of a contiguous shard. Each
    /// projection and each convolution tap uses the same range of heads.
    // TODO(rusty-bends-overhaul): equal shards cover each full head once and never split a vector pair.
    pub fn head_shard(self, rank: u32, ranks: u32) -> Result<(Self, u32)> {
        if rank >= ranks || !self.heads.is_multiple_of(ranks) || !valid_heads(self.heads / ranks) {
            return Err(format!(
                "cannot split {} GDP heads across {ranks} ranks at rank {rank}", self.heads
            ).into());
        }
        let heads = self.heads / ranks;
        let local = Self {
            heads,
            conv_channels: self.conv_channels / ranks,
            ..self
        };
        Ok((local, rank * heads))
    }

    /// Raw IEEE-754 f32 bits passed to `gdp_gate`: `-inf` disables lower-bound clamping.
    pub fn decay_lower_bound_bits(self) -> u32 {
        self.decay_lower_bound.unwrap_or(f32::NEG_INFINITY).to_bits()
    }

    /// Number of 128-channel prep blocks (`11 * heads / 2`).
    pub const fn prep_blocks(self) -> u32 {
        11 * self.heads / 2
    }

    /// Use 16-chunk waves unless the final wave would require a partial
    /// eight-matrix group above 256. This can happen on a head shard.
    // TODO(rusty-bends-overhaul): every wave and tail has at most 256 matrices or a multiple of eight up to MAX_STACK.
    pub(crate) fn wave_rows(self, chunks: u32) -> u32 {
        const WAVE: u32 = 16;
        let tail = (chunks % WAVE) * self.heads;
        let limit = if tail > 256 && !tail.is_multiple_of(8) {
            256 / self.heads
        } else {
            WAVE
        };
        limit * GDP_CHUNK_TOKENS
    }
}

/// Mutable per-lane HBM state sizes for one GDP block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpLayerStateBytes {
    /// Recurrent state `S {64, 128, H, state_slots}` in FP32.
    pub recurrent_bytes: u64,
    /// Pending keys `KP {64, 224, H, state_slots}` in FP32.
    pub pending_k_bytes: u64,
    /// Pending deltas and decays `P {64, 64, H, state_slots}` in FP32.
    pub pending_d_bytes: u64,
    /// Convolution state `cs {704*H, 3, conv_slots}` in FP32 (`conv_slots = 1` or `2 * max_draft`).
    pub conv_bytes: u64,
    /// Total live HBM bytes for one lane of one GDP block.
    pub total_bytes: u64,
    /// Compact prefix-reuse snapshot bytes at a 16-token chunk boundary (1 `S` slot + 1 conv slot).
    pub prefix_snapshot_bytes: u64,
}

impl GdpLayerStateBytes {
    /// Computes exact per-lane bytes for one GDP block.
    /// `state_slots = 2` supports exact draft rollback; `1` suffices for `K = 0`.
    /// `max_draft_rows = 0` uses 1 conv slot (`K = 0`); `r > 0` uses a 2-sided `2 * r` ring.
    // TODO(rusty-bends-overhaul): prove total_bytes == sum of aligned sub-buffers and
    // prefix_snapshot_bytes covers the complete minimal state at any 16-token chunk boundary.
    pub const fn compute(heads: u32, state_slots: u32, max_draft_rows: u32) -> Self {
        let h = heads as u64;
        let ss = state_slots as u64;
        let cs_slots = if max_draft_rows == 0 {
            1u64
        } else {
            2u64 * max_draft_rows as u64
        };
        let one_s = 4 * (GDP_DV as u64) * (GDP_DK as u64) * h; // 32 KiB * H
        let one_conv = 4 * (704 * h) * 3; // 8,448 B * H
        let recurrent_bytes = one_s * ss;
        let pending_k_bytes = 4 * 64 * 224 * h * ss;
        let pending_d_bytes = 4 * 64 * 64 * h * ss;
        let conv_bytes = one_conv * cs_slots;
        let total_bytes = recurrent_bytes + pending_k_bytes + pending_d_bytes + conv_bytes;
        let prefix_snapshot_bytes = one_s + one_conv;
        Self {
            recurrent_bytes,
            pending_k_bytes,
            pending_d_bytes,
            conv_bytes,
            total_bytes,
            prefix_snapshot_bytes,
        }
    }
}

/// One lowered operation of a GDP Direct program.
pub enum GdpStep {
    Product(Operation),
    Kernel(Pinned, Vec<Tensor>, Vec<u32>),
}

/// Computes read/write device byte ranges of one [`GdpStep`] for shared `direct_order::predecessors`.
pub(crate) fn gdp_step_access(step: &GdpStep) -> Access {
    let mut a = Access::default();
    match step {
        GdpStep::Product(op) => match op {
            Operation::DenseF32(g) => {
                let [ma, mb, mc] = g.matrix_spans();
                a.reads.push(ma.0..ma.0 + ma.1);
                a.reads.push(mb.0..mb.0 + mb.1);
                a.writes.push(mc.0..mc.0 + mc.1);
            }
            Operation::Gemm(g) => {
                let [ma, mb, mc] = g.matrix_spans();
                a.reads.push(ma.0..ma.0 + ma.1);
                a.reads.push(mb.0..mb.0 + mb.1);
                a.writes.push(mc.0..mc.0 + mc.1);
            }
            Operation::Fp32(g) => {
                let [ma, mb, mc] = g.matrix_spans();
                a.reads.push(ma.0..ma.0 + ma.1);
                a.reads.push(mb.0..mb.0 + mb.1);
                a.writes.push(mc.0..mc.0 + mc.1);
            }
            _ => {}
        },
        GdpStep::Kernel(p, tensors, _) => {
            for (t, op) in tensors.iter().zip(p.spec.operands.iter()) {
                let r = t.buffer.address()..t.buffer.address() + t.buffer.bytes();
                match op {
                    Input(_) => a.reads.push(r),
                    Output(_) => a.writes.push(r),
                }
            }
        }
    }
    a
}

/// Derives transitively-reduced dataflow predecessor lists for a slice of [`GdpStep`]s using
/// shared [`direct_order::bounded_predecessors`], automatically overlapping independent MME
/// `DenseF32` batches and TPC kernels while keeping every node within [`direct_order::MAX_WAITS`].
// TODO(rusty-bends-overhaul): prove `gdp_dag_predecessors` preserves every RAW/WAW/WAR dataflow
// edge over `gdp_step_access` spans (plus explicit `control` edges) and bounds every node's
// wait list to `<= direct_order::MAX_WAITS` (`64`).
pub fn gdp_dag_predecessors(
    steps: &[GdpStep],
    control: &[(usize, usize)],
) -> Result<Vec<Vec<usize>>> {
    let accesses: Vec<Access> = steps.iter().map(gdp_step_access).collect();
    direct_order::bounded_predecessors(&accesses, control).map_err(Into::into)
}

/// A wide-prompt GDP tile of `16 * chunks` tokens lowered to MME `DenseF32Batch::strict()` + TPC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpTile {
    heads: u32,
    chunks: u32,
    apart: bool,
    pingpong: bool,
}

/// Device spans read and written by one [`GdpTile`] (all FP32, fastest dim first).
#[derive(Debug, Clone, Copy)]
pub struct GdpTileLayer {
    /// Packed `[48 k-rows; 16 q-rows]` per head and chunk: `{128, 64, H, n}`.
    pub kq: Span,
    /// Packed `[48 v-rows; 16 zero-rows]` per head and chunk: `{64, 64, H, n}`.
    pub v: Span,
    /// Token decay factors `{64, 16 * n}`.
    pub eg: Span,
    /// Token Householder update strengths `{64, 3, 16 * n}`.
    pub beta: Span,
    /// State entering the tile `{64, 128, H}`.
    pub from: Span,
    /// State leaving the tile `{64, 128, H}`.
    pub to: Span,
    /// Recurrence output `{64, H, 16 * n}`.
    pub o: Span,
    /// Optional partial-tile handoff into `gdp_grid` pending buffers (`None` for full tiles).
    pub end: Option<GdpTileEnd>,
}

/// Handoff buffers for a padded prompt tile whose valid prompt rows end inside the tile.
#[derive(Debug, Clone, Copy)]
pub struct GdpTileEnd {
    /// `{2}` int32: `[_, valid_rows]` (`0` = all `16 * n` rows valid).
    pub slot: Span,
    /// Pending key buffer `{64, 224, H, 2}`.
    pub kp: Span,
    /// Pending delta/decay buffer `{64, 64, H, 2}`.
    pub p: Span,
}

/// Individual scratch buffers consumed by [`GdpTile::lower_with_work`].
///
/// Separating the buffers allows callers (fused multi-wave prefill in `prefill_cache.rs`, or
/// SRAM-resident serial loops in D3) to reuse the whole-written spans (`cr`, `wc`, `wr`, `ek`,
/// `bt`, `y`, `z`, `states`) across waves or place hot serial spans into SRAM while keeping
/// chunk-written/whole-read `ab` and `d` disjoint per wave.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GdpTileWork {
    pub cr: Span,
    pub wc: Span,
    pub wr: Span,
    pub ek: Span,
    pub bt: Span,
    pub ab: Span,
    pub d: Span,
    pub y: Span,
    pub z: Span,
    pub states: Span,
}

impl GdpTile {
    /// Plans a wide-prompt tile of `rows` tokens (must be a positive multiple of 16 with
    /// `heads * (rows / 16)` accepted by `DenseF32Batch`).
    // TODO(rusty-bends-overhaul): prove `chunks >= 1`, `rows == 16 * chunks`, and `heads * chunks`
    // satisfies `DenseF32Batch::bind` count rules (`1..=256` or multiple of 8 up to 1024).
    pub fn new(geom: GdpGeometry, rows: u32) -> Result<Self> {
        if rows == 0 || !rows.is_multiple_of(GDP_CHUNK_TOKENS) {
            return Err(format!(
                "GDP wide tile rows ({rows}) must be a positive multiple of {GDP_CHUNK_TOKENS}"
            )
            .into());
        }
        let chunks = rows / GDP_CHUNK_TOKENS;
        let stack = geom.heads.checked_mul(chunks).ok_or("GDP stack count overflow")?;
        if stack == 0 || stack > MAX_STACK || (stack > 256 && !stack.is_multiple_of(8)) {
            return Err(format!(
                "GDP wide tile {rows} rows x {} heads gives unsupported MME stack {stack}",
                geom.heads
            )
            .into());
        }
        Ok(Self {
            heads: geom.heads,
            chunks,
            apart: false,
            pingpong: false,
        })
    }

    /// Allocates independent per-chunk `Z` and intermediate state buffers (required for padded
    /// tiles and single-write-per-byte programs).
    pub const fn apart(self) -> Self {
        Self {
            apart: true,
            ..self
        }
    }

    /// Enables or disables 2-group head ping-pong overlap (`[0..H/2)` vs `[H/2..H)`).
    pub const fn head_pingpong(self, enable: bool) -> Self {
        Self {
            pingpong: enable,
            ..self
        }
    }

    /// Returns true iff 2-group head ping-pong is active for this tile (`H` divisible by 4 so
    /// each half `H/2` satisfies `valid_heads(H/2)` with zero TPC kernel edits).
    // TODO(rusty-bends-overhaul): when true, H/2 is even in 2..=32 (valid for DenseF32Batch and
    // gdp_rows/gdp_next contracts) and every per-head buffer splits evenly on 256B boundaries.
    pub const fn uses_head_pingpong(self) -> bool {
        self.pingpong && self.heads.is_multiple_of(4) && (self.heads / 2) >= 2 && (self.heads / 2) <= 64
    }

    pub const fn heads(self) -> u32 {
        self.heads
    }

    pub const fn chunks(self) -> u32 {
        self.chunks
    }

    pub const fn rows(self) -> u32 {
        self.chunks * GDP_CHUNK_TOKENS
    }

    const fn sets(self) -> [u32; 2] {
        if self.apart {
            [self.chunks, if self.chunks > 2 { self.chunks - 1 } else { 1 }]
        } else {
            [1, 2]
        }
    }

    /// Scratch bytes needed by [`Self::lower`].
    // TODO(rusty-bends-overhaul): prove work_bytes() equals the exact sum of disjoint spans carved
    // by work() with 128-byte alignment.
    pub const fn work_bytes(self) -> u64 {
        let h = self.heads as u64;
        let n = self.chunks as u64;
        let [zs, between] = self.sets();
        let per_chunk = h * 4 * (
            64 * 64             // cr
            + 64 * 48           // wc
            + 64 * 64           // wr
            + 128 * 64          // ek
            + 64                // bt
            + 64 * 64           // ab
            + 64 * 64           // d
            + 64 * 64           // y
        );
        let state = h * 4 * 128 * 64;
        n * per_chunk + (zs as u64 + between as u64) * state
    }

    pub(crate) fn work(self, all: Span) -> Result<GdpTileWork> {
        let (h, n) = (self.heads, self.chunks);
        let [zs, between] = self.sets();
        let mut t = Take { from: all, used: 0 };
        let mut take = |width: u32, rows: u32| t.take(width, rows, 4);
        Ok(GdpTileWork {
            cr: take(64, 64 * h * n)?,
            wc: take(64, GDP_CHUNK_SUBSTEPS * h * n)?,
            wr: take(64, 64 * h * n)?,
            ek: take(GDP_DK, 64 * h * n)?,
            bt: take(64, h * n)?,
            ab: take(64, 64 * h * n)?,
            d: take(GDP_DV, 64 * h * n)?,
            y: take(GDP_DV, 64 * h * n)?,
            z: take(GDP_DV, GDP_DK * h * zs)?,
            states: take(GDP_DV, GDP_DK * h * between)?,
        })
    }

    /// Returns the shared scratch spans rewritten across waves (or across chunks within a non-apart
    /// tile) when `ab` and `d` are allocated disjoint per wave.
    // TODO(rusty-bends-overhaul): when uses_head_pingpong() is true, z and states are registered
    // as their exact disjoint half-spans so every chunk read/write matches a reuse span exactly.
    pub(crate) fn shared_reuse_spans(self, w: &GdpTileWork, multi_wave: bool) -> Result<Vec<Span>> {
        let h = self.heads;
        let [zs, between] = self.sets();
        let state_bytes = 4 * u64::from(GDP_DV * GDP_DK * h);
        let split = self.uses_head_pingpong();
        let mut out = Vec::with_capacity(6 + (zs + between) as usize * if split { 2 } else { 1 });
        if multi_wave {
            out.extend([w.cr, w.wc, w.wr, w.ek, w.bt, w.y]);
        }
        if multi_wave || !self.apart {
            for j in 0..zs {
                let sp = w.z.subspan(state_bytes * u64::from(j), state_bytes)?;
                if split {
                    out.extend(split_span_halves(sp)?);
                } else {
                    out.push(sp);
                }
            }
            for j in 0..between {
                let sp = w.states.subspan(state_bytes * u64::from(j), state_bytes)?;
                if split {
                    out.extend(split_span_halves(sp)?);
                } else {
                    out.push(sp);
                }
            }
        }
        Ok(out)
    }

    /// Lowers the tile to an ordered sequence of `DenseF32Batch::strict()` products and TPC launches.
    // TODO(rusty-bends-overhaul): every step reads only inputs or buffers produced by strictly
    // earlier steps, and no chunk writes a state buffer still live for another chunk.
    pub fn lower(self, layer: &GdpTileLayer, work: Span) -> Result<Vec<GdpStep>> {
        let w = self.work(work)?;
        self.lower_with_work(layer, &w)
    }

    /// Lowers the tile using an explicitly bound [`GdpTileWork`] (enables fused multi-wave reuse
    /// with per-wave `ab`/`d` and SRAM-resident serial buffers).
    pub(crate) fn lower_with_work(
        self,
        layer: &GdpTileLayer,
        w: &GdpTileWork,
    ) -> Result<Vec<GdpStep>> {
        let (h, n) = (self.heads, self.chunks);
        let at = |s: Span, j: u32| {
            let chunk_bytes = s.bytes() / u64::from(n);
            s.subspan(chunk_bytes * u64::from(j), chunk_bytes)
        };
        let state_bytes = 4 * u64::from(GDP_DV * GDP_DK * h);
        let [zs, between] = self.sets();
        let z_of = |j: u32| w.z.subspan(state_bytes * u64::from(j % zs), state_bytes);
        let behind = |j: u32| {
            w.states
                .subspan(state_bytes * u64::from(j % between), state_bytes)
        };

        let use_pingpong = self.uses_head_pingpong() && layer.end.is_none();
        let mut out = Vec::with_capacity(4 + (if use_pingpong { 8 } else { 4 }) * n as usize);
        // MME 1: CR = kq @ kq^T  [64, 128] x [64, 128]^T -> [64, 64], count = H * n.
        out.push(strict_product(
            h * n,
            [64, GDP_DK, 64],
            false,
            BLayout::Nk,
            [layer.kq, layer.kq, w.cr],
        )?);
        // TPC 1: gdp_coef
        out.push(launch(
            &GDP_COEF,
            &[
                (layer.eg, &[64, GDP_CHUNK_TOKENS * n]),
                (layer.beta, &[64, GDP_HOUSEHOLDER, GDP_CHUNK_TOKENS * n]),
                (w.cr, &[64, 64, h, n]),
                (layer.kq, &[GDP_DK, 64, h, n]),
                (w.wc, &[64, GDP_CHUNK_SUBSTEPS, h, n]),
                (w.wr, &[64, 64, h, n]),
                (w.ek, &[GDP_DK, 64, h, n]),
                (w.bt, &[64, h, n]),
            ],
            vec![h],
            rows_space(h * n),
        )?);

        if use_pingpong {
            // Bit-exact 2-group head ping-pong: split the H independent heads into
            // A = [0..H/2) and B = [H/2..H) over disjoint half-spans (0 B extra HBM) and
            // interleave MME and TPC queues across chunks j = 0..n:
            //   MME queue: MME2(0,A), MME2(0,B), MME3(0,A), MME3(0,B), MME2(1,A), MME2(1,B), ...
            //   TPC queue: rows(0,A), rows(0,B), next(0,A), next(0,B), rows(1,A), rows(1,B), ...
            // TODO(rusty-bends-overhaul): Half A and Half B touch strictly disjoint head half-spans
            // on every buffer (kq, wc, ek, bt, v, ab, d, z, from, to); within each half, chunk j+1
            // waits on chunk j's gdp_next so zs=1 and between=2 remain strictly WAR/RAW hazard-free.
            let hh = h / 2;
            let state_dims_h: &[u32] = &[GDP_DV, GDP_DK, hh];
            struct HalfChunk {
                from: [Span; 2],
                to: [Span; 2],
                z: [Span; 2],
                kq: [Span; 2],
                wc: [Span; 2],
                ek: [Span; 2],
                bt: [Span; 2],
                v: [Span; 2],
                ab: [Span; 2],
                d: [Span; 2],
            }
            let mut chunks_h = Vec::with_capacity(n as usize);
            for j in 0..n {
                let from = if j == 0 { layer.from } else { behind(j - 1)? };
                let to = if j + 1 == n { layer.to } else { behind(j)? };
                chunks_h.push(HalfChunk {
                    from: split_span_halves(from)?,
                    to: split_span_halves(to)?,
                    z: split_span_halves(z_of(j)?)?,
                    kq: split_span_halves(at(layer.kq, j)?)?,
                    wc: split_span_halves(at(w.wc, j)?)?,
                    ek: split_span_halves(at(w.ek, j)?)?,
                    bt: split_span_halves(at(w.bt, j)?)?,
                    v: split_span_halves(at(layer.v, j)?)?,
                    ab: split_span_halves(at(w.ab, j)?)?,
                    d: split_span_halves(at(w.d, j)?)?,
                });
            }
            let emit_mme2 = |c: &HalfChunk, grp: usize| {
                strict_product(hh, [64, GDP_DK, GDP_DV], false, BLayout::Kn, [c.kq[grp], c.from[grp], c.ab[grp]])
            };
            let emit_rows = |c: &HalfChunk, grp: usize| {
                launch(
                    &GDP_ROWS,
                    &[
                        (c.wc[grp], &[64, GDP_CHUNK_SUBSTEPS, hh]),
                        (c.ab[grp], &[64, 64, hh]),
                        (c.v[grp], &[GDP_DV, 64, hh]),
                        (c.bt[grp], &[64, hh]),
                        (c.d[grp], &[GDP_DV, 64, hh]),
                    ],
                    vec![],
                    rows_space(hh),
                )
            };
            let emit_mme3 = |c: &HalfChunk, grp: usize| {
                strict_product(hh, [GDP_DK, 64, GDP_DV], true, BLayout::Kn, [c.ek[grp], c.d[grp], c.z[grp]])
            };
            let emit_next = |c: &HalfChunk, grp: usize| {
                launch(
                    &GDP_NEXT,
                    &[
                        (c.from[grp], state_dims_h),
                        (c.wc[grp], &[64, GDP_CHUNK_SUBSTEPS, hh]),
                        (c.z[grp], state_dims_h),
                        (c.to[grp], state_dims_h),
                    ],
                    vec![],
                    rows_space(4 * hh),
                )
            };

            // Prime MME queue with chunk 0 Half A.
            out.push(emit_mme2(&chunks_h[0], 0)?);
            for j in 0..(n as usize) {
                let c = &chunks_h[j];
                out.push(emit_rows(c, 0)?);
                out.push(emit_mme2(c, 1)?);
                out.push(emit_mme3(c, 0)?);
                out.push(emit_rows(c, 1)?);
                out.push(emit_next(c, 0)?);
                out.push(emit_mme3(c, 1)?);
                if j + 1 < n as usize {
                    out.push(emit_mme2(&chunks_h[j + 1], 0)?);
                }
                out.push(emit_next(c, 1)?);
            }
        } else {
            for j in 0..n {
                let from = if j == 0 { layer.from } else { behind(j - 1)? };
                let to = if j + 1 == n { layer.to } else { behind(j)? };
                let z = z_of(j)?;
                let (kq, wc, ek, bt, v, ab, d) = (
                    at(layer.kq, j)?,
                    at(w.wc, j)?,
                    at(w.ek, j)?,
                    at(w.bt, j)?,
                    at(layer.v, j)?,
                    at(w.ab, j)?,
                    at(w.d, j)?,
                );
                // MME 2: AB = kq[j] @ from  [64, 128] x [128, 64] -> [64, 64], count = H.
                out.push(strict_product(
                    h,
                    [64, GDP_DK, GDP_DV],
                    false,
                    BLayout::Kn,
                    [kq, from, ab],
                )?);
                // TPC 2: gdp_rows ({H}: 1 head/core on Nano, <=2 heads/core on Flash, 4-row simultaneous accumulators)
                out.push(launch(
                    &GDP_ROWS,
                    &[
                        (wc, &[64, GDP_CHUNK_SUBSTEPS, h]),
                        (ab, &[64, 64, h]),
                        (v, &[GDP_DV, 64, h]),
                        (bt, &[64, h]),
                        (d, &[GDP_DV, 64, h]),
                    ],
                    vec![],
                    rows_space(h),
                )?);
                // MME 3: Z = ek[j]^T @ d[j]  [128, 64] x [64, 64] -> [128, 64], count = H.
                out.push(strict_product(
                    h,
                    [GDP_DK, 64, GDP_DV],
                    true,
                    BLayout::Kn,
                    [ek, d, z],
                )?);
                // TPC 3: gdp_next (or gdp_last on final chunk if padded handoff enabled)
                let state_dims: &[u32] = &[GDP_DV, GDP_DK, h];
                out.push(match layer.end.filter(|_| j + 1 == n) {
                    None => launch(
                        &GDP_NEXT,
                        &[
                            (from, state_dims),
                            (wc, &[64, GDP_CHUNK_SUBSTEPS, h]),
                            (z, state_dims),
                            (to, state_dims),
                        ],
                        vec![],
                        rows_space(4 * h),
                    )?,
                    Some(end) => {
                        if !self.apart {
                            return Err("padded GDP tile requires apart() intermediate states".into());
                        }
                        let between_chunks = if n > 1 { n - 1 } else { 1 };
                        launch(
                            &GDP_LAST,
                            &[
                                (layer.from, state_dims),
                                (w.states, &[GDP_DV, GDP_DK, h, between_chunks]),
                                (wc, &[64, GDP_CHUNK_SUBSTEPS, h]),
                                (z, state_dims),
                                (layer.kq, &[GDP_DK, 64, h, n]),
                                (w.d, &[GDP_DV, 64, h, n]),
                                (layer.eg, &[64, GDP_CHUNK_TOKENS * n]),
                                (end.slot, &[2]),
                                (to, state_dims),
                                (end.kp, &[64, 224, h, 2]),
                                (end.p, &[64, 64, h, 2]),
                            ],
                            vec![n],
                            rows_space(4 * h),
                        )?
                    }
                });
            }
        }

        // MME 4: Y = wr @ d  [64, 64] x [64, 64] -> [64, 64], count = H * n.
        out.push(strict_product(
            h * n,
            [64, 64, GDP_DV],
            false,
            BLayout::Kn,
            [w.wr, w.d, w.y],
        )?);
        // TPC 4: gdp_out
        out.push(launch(
            &GDP_OUT,
            &[
                (w.wc, &[64, GDP_CHUNK_SUBSTEPS, h, n]),
                (w.ab, &[64, 64, h, n]),
                (w.y, &[GDP_DV, 64, h, n]),
                (layer.o, &[GDP_DV, h, GDP_CHUNK_TOKENS * n]),
            ],
            vec![h],
            rows_space(h * n),
        )?);
        Ok(out)
    }
}

fn strict_product(
    count: u32,
    shape: [u32; 3],
    transposed_a: bool,
    layout: BLayout,
    [a, b, c]: [Span; 3],
) -> Result<GdpStep> {
    let [m, k, n] = shape;
    let view = |s: Span, stride: u32| Fp32Matrix::new(s.address(), s.bytes(), stride);
    let stride_a = if transposed_a { m } else { k };
    let stride_b = if layout == BLayout::Kn { n } else { k };
    let make = if transposed_a {
        DenseF32Batch::transposed_a
    } else {
        DenseF32Batch::new
    };
    let op = make(
        count,
        shape,
        layout,
        view(a, stride_a),
        view(b, stride_b),
        view(c, n),
    )?;
    Ok(GdpStep::Product(Operation::DenseF32(op.strict())))
}

/// Lowers `gdp_gate` for `rows` tokens with exact `[H, rows]` and `[3*H, rows]` inputs.
#[allow(clippy::too_many_arguments)]
pub fn lower_gate(
    geom: GdpGeometry,
    rows: u32,
    decay_in: Span,
    beta_in: Span,
    a_log: Span,
    dt_bias: Span,
    slot: Span,
    eg: Span,
    beta: Span,
) -> Result<GdpStep> {
    let h = geom.heads;
    lower_gate_strided(
        geom,
        rows,
        h,
        3 * h,
        decay_in,
        beta_in,
        a_log,
        dt_bias,
        slot,
        eg,
        beta,
    )
}

/// Lowers `gdp_gate` for `rows` tokens with padded MME projection outputs (`decay_stride >= H`,
/// `beta_stride >= 3*H`, e.g. 128-padded BF16 rows straight from `direct_dense::bf16_nk`).
#[allow(clippy::too_many_arguments)]
pub fn lower_gate_strided(
    geom: GdpGeometry,
    rows: u32,
    decay_stride: u32,
    beta_stride: u32,
    decay_in: Span,
    beta_in: Span,
    a_log: Span,
    dt_bias: Span,
    slot: Span,
    eg: Span,
    beta: Span,
) -> Result<GdpStep> {
    if rows == 0 {
        return Err("gdp_gate requires rows >= 1".into());
    }
    let h = geom.heads;
    if decay_stride < h || beta_stride < 3 * h {
        return Err(format!(
            "gdp_gate strides ({decay_stride}, {beta_stride}) smaller than ({h}, {})",
            3 * h
        )
        .into());
    }
    let rg = if rows <= 8 { 1 } else { 4 };
    let pts = rows.div_ceil(rg);
    launch(
        &GDP_GATE,
        &[
            (decay_in, &[decay_stride, rows]),
            (beta_in, &[beta_stride, rows]),
            (a_log, &[64]),
            (dt_bias, &[64]),
            (slot, &[2]),
            (eg, &[64, rows]),
            (beta, &[64, GDP_HOUSEHOLDER, rows]),
        ],
        vec![rows, h, rg, geom.decay_lower_bound_bits()],
        rows_space(pts),
    )
}

/// Lowers `gdp_prep` (plain conv4 + SiLU + L2-norm + grid projection) for `rows` tokens of one lane.
///
/// For `lanes > 1` feeding [`lower_grid`], call once per lane using each lane's contiguous
/// subspan of `q`, `k`, `v`, and `cs`.
#[allow(clippy::too_many_arguments)]
pub fn lower_prep(
    geom: GdpGeometry,
    rows: u32,
    qkv: Span,
    conv_w: Span,
    cs_in: Span,
    slot: Span,
    q_out: Span,
    k_out: Span,
    v_out: Span,
    cs_out: Span,
) -> Result<GdpStep> {
    if rows == 0 {
        return Err("gdp_prep requires rows >= 1".into());
    }
    let h = geom.heads;
    let c = geom.conv_channels;
    launch(
        &GDP_PREP,
        &[
            (qkv, &[c, rows]),
            (conv_w, &[c, GDP_CONV_KERNEL]),
            (cs_in, &[c, GDP_CONV_KERNEL - 1]),
            (slot, &[2]),
            (q_out, &[GDP_DK, h, rows]),
            (k_out, &[GDP_DK, GDP_HOUSEHOLDER, h, rows]),
            (v_out, &[GDP_DV, GDP_HOUSEHOLDER, h, rows]),
            (cs_out, &[c, GDP_CONV_KERNEL - 1]),
        ],
        vec![rows, h],
        rows_space(geom.prep_blocks()),
    )
}

/// Lowers `gdp_preps` (two-sided rollback conv4 + SiLU + L2-norm + grid projection) for drafted
/// verification of `rows` tokens using a `2 * side` ring (`side >= rows`).
#[allow(clippy::too_many_arguments)]
pub fn lower_preps(
    geom: GdpGeometry,
    rows: u32,
    side: u32,
    qkv: Span,
    conv_w: Span,
    slot: Span,
    q_out: Span,
    k_out: Span,
    v_out: Span,
    cs: Span,
) -> Result<GdpStep> {
    if rows == 0 || side < rows {
        return Err(format!("gdp_preps requires 1 <= rows ({rows}) <= side ({side})").into());
    }
    let h = geom.heads;
    let c = geom.conv_channels;
    launch(
        &GDP_PREPS,
        &[
            (qkv, &[c, rows]),
            (conv_w, &[c, GDP_CONV_KERNEL]),
            (slot, &[2]),
            (q_out, &[GDP_DK, h, rows]),
            (k_out, &[GDP_DK, GDP_HOUSEHOLDER, h, rows]),
            (v_out, &[GDP_DV, GDP_HOUSEHOLDER, h, rows]),
            (cs, &[c, GDP_CONV_KERNEL - 1, 2 * side]),
        ],
        vec![rows, h],
        rows_space(geom.prep_blocks()),
    )
}

/// Lowers `gdp_prepj` (chunk-16 joint MME layout conv4 + SiLU + L2-norm + grid projection) for
/// wide prompts of `rows = 16 * chunks` tokens.
#[allow(clippy::too_many_arguments)]
pub fn lower_prepj(
    geom: GdpGeometry,
    rows: u32,
    qkv: Span,
    conv_w: Span,
    cs_in: Span,
    slot: Span,
    kq_out: Span,
    v_out: Span,
    cs_out: Span,
) -> Result<GdpStep> {
    if rows == 0 || !rows.is_multiple_of(GDP_CHUNK_TOKENS) {
        return Err(format!(
            "gdp_prepj requires rows ({rows}) to be a positive multiple of {GDP_CHUNK_TOKENS}"
        )
        .into());
    }
    let h = geom.heads;
    let c = geom.conv_channels;
    let n = rows / GDP_CHUNK_TOKENS;
    launch(
        &GDP_PREPJ,
        &[
            (qkv, &[c, rows]),
            (conv_w, &[c, GDP_CONV_KERNEL]),
            (cs_in, &[c, GDP_CONV_KERNEL - 1]),
            (slot, &[2]),
            (kq_out, &[GDP_DK, 64, h, n]),
            (v_out, &[GDP_DV, 64, h, n]),
            (cs_out, &[c, GDP_CONV_KERNEL - 1]),
        ],
        vec![rows, h],
        rows_space(geom.prep_blocks()),
    )
}

/// Row-group width for two-phase [`lower_prepj_wide`] (multiple of `GDP_CHUNK_TOKENS = 16`).
pub const fn prepj_wide_rg(rows: u32) -> u32 {
    if rows <= 32 {
        16
    } else {
        32
    }
}

/// Intermediate FP32 buffer bytes (`y {128, rows, 4 * H}`) required between `gdp_prepja` and
/// `gdp_prepjb`.
pub const fn prepj_wide_y_bytes(geom: GdpGeometry, rows: u32) -> u64 {
    4 * (GDP_DK as u64) * (rows as u64) * 4 * (geom.heads as u64)
}

/// Lowers the two-phase single-SFU-LUT-per-kernel wide prompt prep (`gdp_prepja` conv4+SiLU
/// followed by `gdp_prepjb` tree16 L2-norm+grid projection) for `rows = 16 * chunks` tokens.
/// Bit-for-bit identical to [`lower_prepj`] across every width and padded tail.
#[allow(clippy::too_many_arguments)]
pub fn lower_prepj_wide(
    geom: GdpGeometry,
    rows: u32,
    qkv: Span,
    conv_w: Span,
    cs_in: Span,
    slot: Span,
    y_tmp: Span,
    kq_out: Span,
    v_out: Span,
    cs_out: Span,
) -> Result<[GdpStep; 2]> {
    if rows == 0 || !rows.is_multiple_of(GDP_CHUNK_TOKENS) {
        return Err(format!(
            "gdp_prepj_wide requires rows ({rows}) to be a positive multiple of {GDP_CHUNK_TOKENS}"
        )
        .into());
    }
    let h = geom.heads;
    let c = geom.conv_channels;
    let n = rows / GDP_CHUNK_TOKENS;
    let rg = prepj_wide_rg(rows);
    let nrg = rows.div_ceil(rg);
    let step_a = launch(
        &GDP_PREPJA,
        &[
            (qkv, &[c, rows]),
            (conv_w, &[c, GDP_CONV_KERNEL]),
            (cs_in, &[c, GDP_CONV_KERNEL - 1]),
            (slot, &[2]),
            (y_tmp, &[GDP_DK, rows, 4 * h]),
            (v_out, &[GDP_DV, 64, h, n]),
            (cs_out, &[c, GDP_CONV_KERNEL - 1]),
        ],
        vec![rows, h, rg],
        rows_space(geom.prep_blocks() * nrg),
    )?;
    let step_b = launch(
        &GDP_PREPJB,
        &[
            (y_tmp, &[GDP_DK, rows, 4 * h]),
            (slot, &[2]),
            (kq_out, &[GDP_DK, 64, h, n]),
        ],
        vec![rows, h, rg],
        rows_space(4 * h * nrg),
    )?;
    Ok([step_a, step_b])
}

/// Lowers `gdp_grid` for `rows` tokens (`1..=16`) across `lanes` lanes (`>= 1`) with `slots` (`1` or `2`).
#[allow(clippy::too_many_arguments)]
pub fn lower_grid(
    geom: GdpGeometry,
    rows: u32,
    lanes: u32,
    slots: u32,
    q: Span,
    k: Span,
    v: Span,
    eg: Span,
    beta: Span,
    cursor: Span,
    valid: Span,
    s: Span,
    kp: Span,
    p: Span,
    o: Span,
) -> Result<GdpStep> {
    if !(1..=GDP_CHUNK_TOKENS).contains(&rows) || lanes == 0 || !matches!(slots, 1 | 2) {
        return Err(format!(
            "gdp_grid invalid rows={rows} (1..=16), lanes={lanes}, slots={slots}"
        )
        .into());
    }
    let h = geom.heads;
    let space = grid_2d(h, lanes);
    launch(
        &GDP_GRID,
        &[
            (q, &[GDP_DK, h, rows, lanes]),
            (k, &[GDP_DK, GDP_HOUSEHOLDER, h, rows, lanes]),
            (v, &[GDP_DV, GDP_HOUSEHOLDER, h, rows, lanes]),
            (eg, &[64, rows, lanes]),
            (beta, &[64, GDP_HOUSEHOLDER, rows, lanes]),
            (cursor, &[lanes]),
            (valid, &[lanes]),
            (s, &[GDP_DV, GDP_DK, h, slots, lanes]),
            (kp, &[64, 224, h, slots, lanes]),
            (p, &[64, 64, h, slots, lanes]),
            (o, &[GDP_DV, h, rows, lanes]),
        ],
        vec![rows],
        space,
    )
}

/// Lowers `gdp_post` (Mamba2 gate-before-norm) for `rows` tokens.
#[allow(clippy::too_many_arguments)]
pub fn lower_post(
    geom: GdpGeometry,
    rows: u32,
    z_stride: u32,
    z_base: u32,
    o: Span,
    z: Span,
    norm_w: Span,
    core: Span,
) -> Result<GdpStep> {
    let out_dim = geom.heads * GDP_DV;
    if rows == 0 || z_base.checked_add(out_dim).is_none_or(|end| end > z_stride) {
        return Err("gdp_post invalid rows or z_base/z_stride".into());
    }
    launch(
        &GDP_POST,
        &[
            (o, &[GDP_DV, geom.heads, rows]),
            (z, &[z_stride, rows]),
            (norm_w, &[out_dim]),
            (core, &[out_dim, rows]),
        ],
        vec![rows, z_base, geom.norm_eps.to_bits()],
        grid_2d(geom.heads / 2, rows.div_ceil(16)),
    )
}

fn grid_2d(x: u32, y: u32) -> IndexSpace {
    let bx = if y >= 24 {
        x
    } else {
        x.div_ceil(24 / y.min(24)).max(1)
    };
    let by = y.div_ceil(24).max(1);
    space([x, y], [bx, by])
}

fn launch(
    kernel: &Kernel,
    views: &[(Span, &[u32])],
    scalars: Vec<u32>,
    space: IndexSpace,
) -> Result<GdpStep> {
    let tensors = views
        .iter()
        .map(|&(s, d)| Tensor::dense(s, d))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let spec = KernelSpec {
        text_sha384: kernel.pin,
        operands: kernel.operands,
        scalar_words: scalars.len(),
        validate: kernel.validate,
    };
    (spec.validate)(&tensors, &scalars, &space).map_err(|e| format!("{}: {e}", kernel.file))?;
    Ok(GdpStep::Kernel(
        Pinned {
            file: kernel.file,
            spec,
            scalars: &[],
            space,
        },
        tensors,
        scalars,
    ))
}

type Checked = std::result::Result<(), PacketError>;

struct Kernel {
    file: &'static str,
    pin: [u8; 48],
    operands: &'static [Operand],
    validate: fn(&[Tensor], &[u32], &IndexSpace) -> Checked,
}

const GDP_GATE: Kernel = Kernel {
    file: "gdp_gate_gaudi2.o",
    pin: pin("8b69d4ec6fb7ed71bb5c6c2c1c6ae523de7352b2f51b90b26170fd2e074adf3118b34c2b098cdf042e40ff12a2f7fe82"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(I32),
        Output(F32),
        Output(F32),
    ],
    validate: validate_gate,
};

const GDP_PREP: Kernel = Kernel {
    file: "gdp_prep_gaudi2.o",
    pin: pin("1ff2587b73465f89e195c1d15bf02d628180f51b07aafad502ad17849f5ef36a40670d98ea00b6887227f2fba700f8ec"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(I32),
        Output(F32),
        Output(F32),
        Output(F32),
        Output(F32),
    ],
    validate: validate_prep,
};

const GDP_PREPS: Kernel = Kernel {
    file: "gdp_preps_gaudi2.o",
    pin: pin("50a59b6fc15ac69d67644ce60dcb141533849ec15222550fa46450dcc77f58feeece15036b12cfe127aa3513f005b019"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(I32),
        Output(F32),
        Output(F32),
        Output(F32),
        Output(F32),
    ],
    validate: validate_preps,
};

const GDP_PREPJ: Kernel = Kernel {
    file: "gdp_prepj_gaudi2.o",
    pin: pin("fca651b2c5f3219b1b5fbb3ee3f9c713f192e0303541885d84302e03cc71ee09f2cdd8c16fc30bbfcb7d63ad19923631"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(I32),
        Output(F32),
        Output(F32),
        Output(F32),
    ],
    validate: validate_prepj,
};

const GDP_PREPJA: Kernel = Kernel {
    file: "gdp_prepja_gaudi2.o",
    pin: pin("bf5e0305ff1ac9dc669fd43b7b640e09ff52737d590e8f4a2c088d5fef0b9cea38aaa31a2d06fcb5f70235402a8cdae3"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(I32),
        Output(F32),
        Output(F32),
        Output(F32),
    ],
    validate: validate_prepja,
};

const GDP_PREPJB: Kernel = Kernel {
    file: "gdp_prepjb_gaudi2.o",
    pin: pin("318f3d04b9344ade3a6797bf70a693e60939100504b113aac423c41b981cd34f8764e675cffdbcf17bcce59bdd87a057"),
    operands: &[Input(F32), Input(I32), Output(F32)],
    validate: validate_prepjb,
};

const GDP_GRID: Kernel = Kernel {
    file: "gdp_grid_gaudi2.o",
    pin: pin("f3e8333d4c31b419f4ff0ede7c56a55843b5d7da36c0e38042ff17003255501a0ed25932b7d1959d3a3e95d632778da2"),
    operands: &[
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(I32),
        Input(I32),
        Output(F32),
        Output(F32),
        Output(F32),
        Output(F32),
    ],
    validate: validate_grid,
};

const GDP_COEF: Kernel = Kernel {
    file: "gdp_coef_gaudi2.o",
    pin: pin("db474579944e0b08a07e99dc397c1e3eedad42652ecdac51590ba86d15973e5373c6f724e905ecdae5733389617f86f6"),
    operands: &[
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Output(F32),
        Output(F32),
        Output(F32),
        Output(F32),
    ],
    validate: validate_coef,
};

const GDP_ROWS: Kernel = Kernel {
    file: "gdp_rows_gaudi2.o",
    pin: pin("d7261ab16028a2be2b616c815f9efb8e8d6ebfed96caa6248ec1b46727d39319c9e0c4706b310c42dd40a40c2e32ea35"),
    operands: &[Input(F32), Input(F32), Input(F32), Input(F32), Output(F32)],
    validate: validate_rows,
};

const GDP_NEXT: Kernel = Kernel {
    file: "gdp_next_gaudi2.o",
    pin: pin("fe0224c88a847c078c896e152a446fab264408f86eb10dac210ea22a6d0a9bb7d8a673b875aac1b0e3e048a4baeab4c3"),
    operands: &[Input(F32), Input(F32), Input(F32), Output(F32)],
    validate: validate_next,
};

const GDP_LAST: Kernel = Kernel {
    file: "gdp_last_gaudi2.o",
    pin: pin("6b4b8f5bdf8f08db8d48f5b170d10ecdbbe41631346a9539ef683aa42554b005b1fe1de22f3eb5ac6420b63c3bdbe456"),
    operands: &[
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(I32),
        Output(F32),
        Output(F32),
        Output(F32),
    ],
    validate: validate_last,
};

const GDP_OUT: Kernel = Kernel {
    file: "gdp_out_gaudi2.o",
    pin: pin("439dddc59a062622f834e69554062bd648c03f1d387a875a2ea2dac618433cdd2a02663d870b32a2db26fb1d7ddb5a51"),
    operands: &[Input(F32), Input(F32), Input(F32), Output(F32)],
    validate: validate_out,
};

const GDP_POST: Kernel = Kernel {
    file: "gdp_post_gaudi2.o",
    pin: pin("71b22ae51b95d4a4c3eeebc9931d9c4535ea4e24562d53770cb17e1964cfbd7f423dafc843a89dccf74eb5acf5668e10"),
    operands: &[Input(F32), Input(Bf16), Input(Bf16), Output(Bf16)],
    validate: validate_post,
};

fn validate_gate(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [rows, h, rg, _lb] = *s else {
        return Err(PacketError::Job);
    };
    if rows == 0 || !valid_heads(h) || rg == 0 || t.len() < 2 {
        return Err(PacketError::Job);
    }
    let d0 = t[0].size[0];
    let d1 = t[1].size[0];
    if d0 < h || d1 < 3 * h {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[d0, rows]),
            (Bf16, &[d1, rows]),
            (F32, &[64]),
            (F32, &[64]),
            (I32, &[2]),
            (F32, &[64, rows]),
            (F32, &[64, GDP_HOUSEHOLDER, rows]),
        ],
        2,
        [rows.div_ceil(rg), 1],
        sp,
    )
}

fn validate_prep(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [rows, h] = *s else {
        return Err(PacketError::Job);
    };
    if rows == 0 || !valid_heads(h) {
        return Err(PacketError::Job);
    }
    let c = h * (GDP_DK + GDP_HOUSEHOLDER * (GDP_DK + GDP_DV));
    exact(
        t,
        &[
            (Bf16, &[c, rows]),
            (Bf16, &[c, GDP_CONV_KERNEL]),
            (F32, &[c, GDP_CONV_KERNEL - 1]),
            (I32, &[2]),
            (F32, &[GDP_DK, h, rows]),
            (F32, &[GDP_DK, GDP_HOUSEHOLDER, h, rows]),
            (F32, &[GDP_DV, GDP_HOUSEHOLDER, h, rows]),
            (F32, &[c, GDP_CONV_KERNEL - 1]),
        ],
        4,
        [11 * h / 2, 1],
        sp,
    )
}

fn validate_preps(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [rows, h] = *s else {
        return Err(PacketError::Job);
    };
    if rows == 0 || !valid_heads(h) || t.len() < 7 {
        return Err(PacketError::Job);
    }
    let c = h * (GDP_DK + GDP_HOUSEHOLDER * (GDP_DK + GDP_DV));
    let total_slots = t[6].size[2];
    if !total_slots.is_multiple_of(2) || (total_slots / 2) < rows {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[c, rows]),
            (Bf16, &[c, GDP_CONV_KERNEL]),
            (I32, &[2]),
            (F32, &[GDP_DK, h, rows]),
            (F32, &[GDP_DK, GDP_HOUSEHOLDER, h, rows]),
            (F32, &[GDP_DV, GDP_HOUSEHOLDER, h, rows]),
            (F32, &[c, GDP_CONV_KERNEL - 1, total_slots]),
        ],
        4,
        [11 * h / 2, 1],
        sp,
    )
}

fn validate_prepj(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [rows, h] = *s else {
        return Err(PacketError::Job);
    };
    if rows == 0
        || !rows.is_multiple_of(GDP_CHUNK_TOKENS)
        || !valid_heads(h)
    {
        return Err(PacketError::Job);
    }
    let c = h * (GDP_DK + GDP_HOUSEHOLDER * (GDP_DK + GDP_DV));
    let n = rows / GDP_CHUNK_TOKENS;
    exact(
        t,
        &[
            (Bf16, &[c, rows]),
            (Bf16, &[c, GDP_CONV_KERNEL]),
            (F32, &[c, GDP_CONV_KERNEL - 1]),
            (I32, &[2]),
            (F32, &[GDP_DK, 64, h, n]),
            (F32, &[GDP_DV, 64, h, n]),
            (F32, &[c, GDP_CONV_KERNEL - 1]),
        ],
        3,
        [11 * h / 2, 1],
        sp,
    )
}

fn validate_prepja(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [rows, h, rg] = *s else {
        return Err(PacketError::Job);
    };
    if rows == 0
        || !rows.is_multiple_of(GDP_CHUNK_TOKENS)
        || rg == 0
        || !rg.is_multiple_of(GDP_CHUNK_TOKENS)
        || !valid_heads(h)
    {
        return Err(PacketError::Job);
    }
    let c = h * (GDP_DK + GDP_HOUSEHOLDER * (GDP_DK + GDP_DV));
    let n = rows / GDP_CHUNK_TOKENS;
    let nrg = rows.div_ceil(rg);
    exact(
        t,
        &[
            (Bf16, &[c, rows]),
            (Bf16, &[c, GDP_CONV_KERNEL]),
            (F32, &[c, GDP_CONV_KERNEL - 1]),
            (I32, &[2]),
            (F32, &[GDP_DK, rows, 4 * h]),
            (F32, &[GDP_DV, 64, h, n]),
            (F32, &[c, GDP_CONV_KERNEL - 1]),
        ],
        3,
        [(11 * h / 2) * nrg, 1],
        sp,
    )
}

fn validate_prepjb(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [rows, h, rg] = *s else {
        return Err(PacketError::Job);
    };
    if rows == 0
        || !rows.is_multiple_of(GDP_CHUNK_TOKENS)
        || rg == 0
        || !rg.is_multiple_of(GDP_CHUNK_TOKENS)
        || !valid_heads(h)
    {
        return Err(PacketError::Job);
    }
    let n = rows / GDP_CHUNK_TOKENS;
    let nrg = rows.div_ceil(rg);
    exact(
        t,
        &[
            (F32, &[GDP_DK, rows, 4 * h]),
            (I32, &[2]),
            (F32, &[GDP_DK, 64, h, n]),
        ],
        1,
        [4 * h * nrg, 1],
        sp,
    )
}

fn validate_grid(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [rows] = *s else {
        return Err(PacketError::Job);
    };
    if !(1..=GDP_CHUNK_TOKENS).contains(&rows) || t.len() < 11 {
        return Err(PacketError::Job);
    }
    let h = t[0].size[1];
    let lanes = t[0].size[3];
    let slots = t[7].size[3];
    if !valid_heads(h) || lanes == 0 || !matches!(slots, 1 | 2) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (F32, &[GDP_DK, h, rows, lanes]),
            (F32, &[GDP_DK, GDP_HOUSEHOLDER, h, rows, lanes]),
            (F32, &[GDP_DV, GDP_HOUSEHOLDER, h, rows, lanes]),
            (F32, &[64, rows, lanes]),
            (F32, &[64, GDP_HOUSEHOLDER, rows, lanes]),
            (I32, &[lanes]),
            (I32, &[lanes]),
            (F32, &[GDP_DV, GDP_DK, h, slots, lanes]),
            (F32, &[64, 224, h, slots, lanes]),
            (F32, &[64, 64, h, slots, lanes]),
            (F32, &[GDP_DV, h, rows, lanes]),
        ],
        4,
        [h, lanes],
        sp,
    )
}

fn validate_coef(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [h] = *s else {
        return Err(PacketError::Job);
    };
    let n = t.get(2).ok_or(PacketError::Job)?.size[3];
    if !valid_heads(h) || n == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (F32, &[64, GDP_CHUNK_TOKENS * n]),
            (F32, &[64, GDP_HOUSEHOLDER, GDP_CHUNK_TOKENS * n]),
            (F32, &[64, 64, h, n]),
            (F32, &[GDP_DK, 64, h, n]),
            (F32, &[64, GDP_CHUNK_SUBSTEPS, h, n]),
            (F32, &[64, 64, h, n]),
            (F32, &[GDP_DK, 64, h, n]),
            (F32, &[64, h, n]),
        ],
        4,
        [h * n, 1],
        sp,
    )
}

fn validate_rows(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    if !s.is_empty() {
        return Err(PacketError::Job);
    }
    let h = t.first().ok_or(PacketError::Job)?.size[2];
    if !valid_heads(h) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (F32, &[64, GDP_CHUNK_SUBSTEPS, h]),
            (F32, &[64, 64, h]),
            (F32, &[GDP_DV, 64, h]),
            (F32, &[64, h]),
            (F32, &[GDP_DV, 64, h]),
        ],
        1,
        [h, 1],
        sp,
    )
}

fn validate_next(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    if !s.is_empty() {
        return Err(PacketError::Job);
    }
    let h = t.first().ok_or(PacketError::Job)?.size[2];
    if !valid_heads(h) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (F32, &[GDP_DV, GDP_DK, h]),
            (F32, &[64, GDP_CHUNK_SUBSTEPS, h]),
            (F32, &[GDP_DV, GDP_DK, h]),
            (F32, &[GDP_DV, GDP_DK, h]),
        ],
        1,
        [4 * h, 1],
        sp,
    )
}

fn validate_last(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [n] = *s else {
        return Err(PacketError::Job);
    };
    let h = t.first().ok_or(PacketError::Job)?.size[2];
    let between = if n > 1 { n - 1 } else { 1 };
    if n == 0 || !valid_heads(h) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (F32, &[GDP_DV, GDP_DK, h]),
            (F32, &[GDP_DV, GDP_DK, h, between]),
            (F32, &[64, GDP_CHUNK_SUBSTEPS, h]),
            (F32, &[GDP_DV, GDP_DK, h]),
            (F32, &[GDP_DK, 64, h, n]),
            (F32, &[GDP_DV, 64, h, n]),
            (F32, &[64, GDP_CHUNK_TOKENS * n]),
            (I32, &[2]),
            (F32, &[GDP_DV, GDP_DK, h]),
            (F32, &[64, 224, h, 2]),
            (F32, &[64, 64, h, 2]),
        ],
        3,
        [4 * h, 1],
        sp,
    )
}

fn validate_out(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [h] = *s else {
        return Err(PacketError::Job);
    };
    let n = t.first().ok_or(PacketError::Job)?.size[3];
    if !valid_heads(h) || n == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (F32, &[64, GDP_CHUNK_SUBSTEPS, h, n]),
            (F32, &[64, 64, h, n]),
            (F32, &[GDP_DV, 64, h, n]),
            (F32, &[GDP_DV, h, GDP_CHUNK_TOKENS * n]),
        ],
        1,
        [h * n, 1],
        sp,
    )
}

fn validate_post(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [rows, z_base, _eps_bits] = *s else {
        return Err(PacketError::Job);
    };
    let h = t.first().ok_or(PacketError::Job)?.size[1];
    let z_stride = t.get(1).ok_or(PacketError::Job)?.size[0];
    if !valid_heads(h) {
        return Err(PacketError::Job);
    }
    let out_dim = h * GDP_DV;
    if rows == 0 || z_base.checked_add(out_dim).is_none_or(|end| end > z_stride) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (F32, &[GDP_DV, h, rows]),
            (Bf16, &[z_stride, rows]),
            (Bf16, &[out_dim]),
            (Bf16, &[out_dim, rows]),
        ],
        1,
        [h / 2, rows.div_ceil(16)],
        sp,
    )
}

// ---------------------------------------------------------------------------
// Exact CPU reference for GDP (chunk-16 grid definition + exact rollback)
// ---------------------------------------------------------------------------

#[inline]
pub fn on_grid(x: f32) -> f32 {
    (x + GDP_GRID_C) - GDP_GRID_C
}

#[inline]
pub fn grid_product(a: f32, b: f32) -> f32 {
    a.mul_add(b, GDP_GRID_C) - GDP_GRID_C
}

#[inline]
pub fn strict_fma(a: f32, b: f32, acc: f32) -> f32 {
    let r = a.mul_add(b, acc);
    if r.abs() < f32::from_bits(0x0080_0000) {
        0.0
    } else {
        r
    }
}

/// Host-side exact chunk-16 GDP recurrent state for one lane, supporting 2-slot rollback and
/// prefix save/restore.
#[derive(Debug, Clone, PartialEq)]
pub struct GdpRefLaneState {
    pub heads: usize,
    pub position: usize,
    /// Two parity slots of `S[slot][h][c * 64 + d]` (`c in 0..128, d in 0..64`).
    pub s: [Vec<f32>; 2],
    /// Pending `k[slot][h][u * 128 + c]` (`u in 0..48`).
    pub kp: [Vec<f32>; 2],
    /// Pending `d[slot][h][u * 64 + d]` (`u in 0..48`).
    pub dp: [Vec<f32>; 2],
    /// Pending `e_tok[slot][h][t * 64 + lane]` (`t in 0..16`).
    pub ep: [Vec<f32>; 2],
}

/// Minimal prefix-reuse snapshot at a 16-token chunk boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct GdpPrefixSnapshot {
    pub heads: usize,
    pub position: usize,
    pub s: Vec<f32>,
}

impl GdpRefLaneState {
    pub fn new(heads: usize) -> Self {
        let s_len = heads * (GDP_DK as usize) * (GDP_DV as usize);
        let k_len = heads * (GDP_CHUNK_SUBSTEPS as usize) * (GDP_DK as usize);
        let d_len = heads * (GDP_CHUNK_SUBSTEPS as usize) * (GDP_DV as usize);
        let e_len = heads * (GDP_CHUNK_TOKENS as usize) * 64;
        Self {
            heads,
            position: 0,
            s: [vec![0.0; s_len], vec![0.0; s_len]],
            kp: [vec![0.0; k_len], vec![0.0; k_len]],
            dp: [vec![0.0; d_len], vec![0.0; d_len]],
            ep: [vec![0.0; e_len], vec![0.0; e_len]],
        }
    }

    /// Captures a chunk-aligned prefix snapshot (requires `position % 16 == 0`).
    pub fn save_prefix(&self) -> Result<GdpPrefixSnapshot> {
        if !self.position.is_multiple_of(GDP_CHUNK_TOKENS as usize) {
            return Err(format!(
                "GDP prefix snapshot requires position multiple of {GDP_CHUNK_TOKENS}, got {}",
                self.position
            )
            .into());
        }
        let slot = (self.position / GDP_CHUNK_TOKENS as usize) & 1;
        Ok(GdpPrefixSnapshot {
            heads: self.heads,
            position: self.position,
            s: self.s[slot].clone(),
        })
    }

    /// Restores a chunk-aligned prefix snapshot into this lane.
    pub fn restore_prefix(&mut self, snap: &GdpPrefixSnapshot) -> Result<()> {
        if snap.heads != self.heads || !snap.position.is_multiple_of(GDP_CHUNK_TOKENS as usize) {
            return Err("GDP prefix snapshot geometry or alignment mismatch".into());
        }
        let slot = (snap.position / GDP_CHUNK_TOKENS as usize) & 1;
        self.s[slot].copy_from_slice(&snap.s);
        self.position = snap.position;
        Ok(())
    }

    /// Advances `tokens` tokens starting from `self.position`, updating pending/state slots with
    /// exact rollback semantics, and commits `accept` tokens (`accept <= tokens`).
    ///
    /// Inputs are grid-rounded `q[t, h, 128]`, `k[t, h, 3, 128]`, `v[t, h, 3, 64]`, `eg[t, h]`,
    /// `beta[t, h, 3]`. Returns `o[t, h, 64]` for all `tokens` evaluated rows.
    #[allow(clippy::too_many_arguments)]
    pub fn step_and_commit(
        &mut self,
        tokens: usize,
        accept: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        eg: &[f32],
        beta: &[f32],
    ) -> Result<Vec<f32>> {
        if accept > tokens {
            return Err("accept > tokens".into());
        }
        let h_cnt = self.heads;
        let dk = GDP_DK as usize;
        let dv = GDP_DV as usize;
        let ch_tok = GDP_CHUNK_TOKENS as usize;
        let ch_sub = GDP_CHUNK_SUBSTEPS as usize;
        let mut out = vec![0.0f32; tokens * h_cnt * dv];

        for step_t in 0..tokens {
            let pos = self.position + step_t;
            let t = pos % ch_tok;
            let par = (pos / ch_tok) & 1;
            let into = par ^ 1;
            for h in 0..h_cnt {
                let s_off = h * dk * dv;
                let k_off = h * ch_sub * dk;
                let d_off = h * ch_sub * dv;
                let e_off = h * ch_tok * 64;

                let mut e_vec = [0.0f32; 64];
                if t == 0 {
                    e_vec[63] = 1.0;
                } else {
                    e_vec.copy_from_slice(&self.ep[par][e_off + (t - 1) * 64..e_off + t * 64]);
                }
                let eg_val = eg[step_t * h_cnt + h];
                for val in &mut e_vec {
                    *val *= eg_val;
                }
                let g_val = e_vec[63];
                for m in 0..3 {
                    e_vec[3 * t + m] = 1.0;
                }
                self.ep[par][e_off + t * 64..e_off + (t + 1) * 64].copy_from_slice(&e_vec);

                for m in 0..3 {
                    let u = 3 * t + m;
                    let kv = &k[((step_t * h_cnt + h) * 3 + m) * dk..][..dk];
                    self.kp[par][k_off + u * dk..k_off + (u + 1) * dk].copy_from_slice(kv);

                    let mut wc = [0.0f32; GDP_CHUNK_SUBSTEPS as usize];
                    for j in 0..u {
                        let kj = &self.kp[par][k_off + j * dk..][..dk];
                        let mut c_sum = 0.0f32;
                        for c in 0..dk {
                            c_sum = strict_fma(kj[c], kv[c], c_sum);
                        }
                        wc[j] = grid_product(c_sum, e_vec[j]);
                    }
                    let bv = beta[(step_t * h_cnt + h) * 3 + m];
                    let vv = &v[((step_t * h_cnt + h) * 3 + m) * dv..][..dv];
                    for d in 0..dv {
                        let mut a_sum = 0.0f32;
                        for c in 0..dk {
                            a_sum = strict_fma(self.s[par][s_off + c * dv + d], kv[c], a_sum);
                        }
                        let mut x_sum = 0.0f32;
                        for j in 0..u {
                            x_sum = strict_fma(self.dp[par][d_off + j * dv + d], wc[j], x_sum);
                        }
                        x_sum = g_val.mul_add(a_sum, x_sum);
                        self.dp[par][d_off + u * dv + d] = grid_product(vv[d] - x_sum, bv);
                    }
                }

                let qv = &q[(step_t * h_cnt + h) * dk..][..dk];
                let mut wr = [0.0f32; GDP_CHUNK_SUBSTEPS as usize];
                for j in 0..=(3 * t + 2) {
                    let kj = &self.kp[par][k_off + j * dk..][..dk];
                    let mut r_sum = 0.0f32;
                    for c in 0..dk {
                        r_sum = strict_fma(kj[c], qv[c], r_sum);
                    }
                    wr[j] = grid_product(r_sum, e_vec[j]);
                }
                let ov = &mut out[(step_t * h_cnt + h) * dv..][..dv];
                for d in 0..dv {
                    let mut b_sum = 0.0f32;
                    for c in 0..dk {
                        b_sum = strict_fma(self.s[par][s_off + c * dv + d], qv[c], b_sum);
                    }
                    let mut y_sum = 0.0f32;
                    for j in 0..=(3 * t + 2) {
                        y_sum = strict_fma(self.dp[par][d_off + j * dv + d], wr[j], y_sum);
                    }
                    ov[d] = g_val.mul_add(b_sum, y_sum) + 0.0;
                }

                if t == ch_tok - 1 {
                    for c in 0..dk {
                        for d in 0..dv {
                            let mut z_sum = 0.0f32;
                            for u in 0..ch_sub {
                                let ek = grid_product(e_vec[u], self.kp[par][k_off + u * dk + c]);
                                z_sum = strict_fma(self.dp[par][d_off + u * dv + d], ek, z_sum);
                            }
                            self.s[into][s_off + c * dv + d] =
                                on_grid(g_val.mul_add(self.s[par][s_off + c * dv + d], z_sum));
                        }
                    }
                }
            }
        }
        self.position += accept;
        Ok(out)
    }
}

/// The file and the pin of every kernel of this file, for Rapid. It learns the shapes of each from
/// the control bind and applies them again at a replacement launch.
#[cfg(feature = "rapid-stage")]
pub(crate) fn rapid_pins() -> Vec<(&'static str, [u8; 48])> {
    [
        GDP_GATE, GDP_PREP, GDP_PREPS, GDP_PREPJ, GDP_PREPJA, GDP_PREPJB, GDP_GRID, GDP_COEF,
        GDP_ROWS, GDP_NEXT, GDP_LAST, GDP_OUT, GDP_POST,
    ]
    .into_iter()
    .map(|k| (k.file, k.pin))
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    fn nano_gdp_cfg() -> GdpConfig {
        GdpConfig {
            n_qk_heads: 24,
            n_v_heads: 24,
            qk_head_dim: 128,
            v_head_dim: 64,
            conv_kernel_size: 4,
            num_householder: 3,
            decay_lower_bound: None,
        }
    }

    fn flash_gdp_cfg() -> GdpConfig {
        GdpConfig {
            n_qk_heads: 40,
            n_v_heads: 40,
            qk_head_dim: 128,
            v_head_dim: 64,
            conv_kernel_size: 4,
            num_householder: 3,
            decay_lower_bound: Some(-20.0),
        }
    }

    #[test]
    fn geometry_validates_nano_and_flash_and_refuses_bad_shapes() {
        let nano = GdpGeometry::from_config(&nano_gdp_cfg(), 1e-5).unwrap();
        assert_eq!((nano.heads, nano.conv_channels, nano.prep_blocks()), (24, 16_896, 132));
        assert_eq!(nano.decay_lower_bound_bits(), f32::NEG_INFINITY.to_bits());

        let flash = GdpGeometry::from_config(&flash_gdp_cfg(), 1e-5).unwrap();
        assert_eq!((flash.heads, flash.conv_channels, flash.prep_blocks()), (40, 28_160, 220));
        assert_eq!(flash.decay_lower_bound_bits(), (-20.0f32).to_bits());

        let mut bad = nano_gdp_cfg();
        bad.n_v_heads = 48;
        assert!(GdpGeometry::from_config(&bad, 1e-5).is_err());

        let mut bad_h = nano_gdp_cfg();
        bad_h.n_qk_heads = 72;
        bad_h.n_v_heads = 72;
        assert!(GdpGeometry::from_config(&bad_h, 1e-5).is_err());
    }

    #[test]
    fn head_shards_conserve_state_and_cover_each_projection() {
        for cfg in [nano_gdp_cfg(), flash_gdp_cfg()] {
            let full = GdpGeometry::from_config(&cfg, 1e-5).unwrap();
            for ranks in [1, 2, 4] {
                let mut cursor = 0;
                for rank in 0..ranks {
                    let (g, first) = full.head_shard(rank, ranks).unwrap();
                    assert_eq!(first, cursor);
                    cursor += g.heads;
                    assert_eq!(g.prep_blocks() * 128, g.conv_channels);
                    assert_eq!(g.conv_channels * ranks, full.conv_channels);
                    assert_eq!(g.decay_lower_bound, full.decay_lower_bound);
                    for (slots, drafts) in [(1, 0), (2, 4), (2, 16)] {
                        let local = GdpLayerStateBytes::compute(g.heads, slots, drafts);
                        let all = GdpLayerStateBytes::compute(full.heads, slots, drafts);
                        assert_eq!(local.total_bytes * u64::from(ranks), all.total_bytes);
                        assert_eq!(local.prefix_snapshot_bytes * u64::from(ranks), all.prefix_snapshot_bytes);
                    }
                }
                assert_eq!(cursor, full.heads);
                assert!(full.head_shard(ranks, ranks).is_err());
            }
            for ranks in [0, 7, 8, u32::MAX] {
                assert!(full.head_shard(0, ranks).is_err());
            }
            assert!(GdpTile::new(full, u32::MAX - 15).is_err());
        }
        for h in 0..=70 {
            let cfg = GdpConfig { n_qk_heads: h, n_v_heads: h, ..nano_gdp_cfg() };
            assert_eq!(GdpGeometry::from_config(&cfg, 1e-5).is_ok(), h > 0 && h <= 64 && h % 2 == 0);
        }
    }

    #[test]
    fn wide_waves_always_leave_a_legal_matrix_stack() {
        for h in (2..=64).step_by(2) {
            let cfg = GdpConfig { n_qk_heads: h, n_v_heads: h, ..flash_gdp_cfg() };
            let geom = GdpGeometry::from_config(&cfg, 1e-5).unwrap();
            for chunks in 1..=64 {
                let rows = chunks * GDP_CHUNK_TOKENS;
                let wave = geom.wave_rows(chunks);
                assert!((GDP_CHUNK_TOKENS..=256).contains(&wave));
                if chunks % 16 == 0 || h % 8 == 0 {
                    assert_eq!(wave, 256);
                }
                for off in (0..rows).step_by(wave as usize) {
                    GdpTile::new(geom, wave.min(rows - off)).unwrap();
                }
            }
        }
    }

    #[test]
    fn gdp_wide_tile_lowers_and_validates_for_nano_and_flash() {
        for (cfg, rows) in [
            (nano_gdp_cfg(), 64u32),
            (nano_gdp_cfg(), 256u32),
            (flash_gdp_cfg(), 64u32),
            (flash_gdp_cfg(), 256u32),
        ] {
            let geom = GdpGeometry::from_config(&cfg, 1e-5).unwrap();
            let tile = GdpTile::new(geom, rows).unwrap().apart();
            let n = tile.chunks();
            let h = geom.heads;
            let work_bytes = tile.work_bytes();
            let total = work_bytes + 64 * 1024 * 1024;
            let arena = Arena::hbm(0x1001_6000_8000_0000, total.next_multiple_of(4096)).unwrap();
            let mut t = Take {
                from: arena.backing(),
                used: 0,
            };
            let work = t.take(work_bytes as u32 / 4, 1, 4).unwrap();
            let layer = GdpTileLayer {
                kq: t.take(GDP_DK, 64 * h * n, 4).unwrap(),
                v: t.take(GDP_DV, 64 * h * n, 4).unwrap(),
                eg: t.take(64, rows, 4).unwrap(),
                beta: t.take(64, GDP_HOUSEHOLDER * rows, 4).unwrap(),
                from: t.take(GDP_DV, GDP_DK * h, 4).unwrap(),
                to: t.take(GDP_DV, GDP_DK * h, 4).unwrap(),
                o: t.take(GDP_DV, h * rows, 4).unwrap(),
                end: Some(GdpTileEnd {
                    slot: t.take(2, 1, 4).unwrap(),
                    kp: t.take(64, 224 * h * 2, 4).unwrap(),
                    p: t.take(64, 64 * h * 2, 4).unwrap(),
                }),
            };
            let steps = tile.lower(&layer, work).unwrap();
            assert_eq!(steps.len(), 4 + 4 * n as usize);
        }
    }

    #[test]
    fn gdp_gate_prep_grid_post_lower_and_validate_single_and_multilane() {
        for cfg in [nano_gdp_cfg(), flash_gdp_cfg()] {
            let geom = GdpGeometry::from_config(&cfg, 1e-5).unwrap();
            let h = geom.heads;
            let c = geom.conv_channels;
            let rows = 4u32;
            let lanes = 3u32;
            let slots = 2u32;
            let arena = Arena::hbm(0x1001_6000_8000_0000, 128 * 1024 * 1024).unwrap();
            let mut t = Take {
                from: arena.backing(),
                used: 0,
            };

            let decay_in = t.take(h, rows * lanes, 2).unwrap();
            let beta_in = t.take(3 * h, rows * lanes, 2).unwrap();
            let a_log = t.take(64, 1, 4).unwrap();
            let dt_bias = t.take(64, 1, 4).unwrap();
            let slot = t.take(2, 1, 4).unwrap();
            let eg = t.take(64, rows * lanes, 4).unwrap();
            let beta = t.take(64, 3 * rows * lanes, 4).unwrap();
            let _ = lower_gate(
                geom,
                rows * lanes,
                decay_in,
                beta_in,
                a_log,
                dt_bias,
                slot,
                eg,
                beta,
            )
            .unwrap();

            let qkv = t.take(c, rows, 2).unwrap();
            let conv_w = t.take(c, 4, 2).unwrap();
            let cs_in = t.take(c, 3, 4).unwrap();
            let cs_out = t.take(c, 3, 4).unwrap();
            let cs_sides = t.take(c, 3 * 2 * rows, 4).unwrap();
            let q = t.take(GDP_DK, h * rows * lanes, 4).unwrap();
            let k = t.take(GDP_DK, 3 * h * rows * lanes, 4).unwrap();
            let v = t.take(GDP_DV, 3 * h * rows * lanes, 4).unwrap();

            let q_l0 = q.subspan(0, q.bytes() / u64::from(lanes)).unwrap();
            let k_l0 = k.subspan(0, k.bytes() / u64::from(lanes)).unwrap();
            let v_l0 = v.subspan(0, v.bytes() / u64::from(lanes)).unwrap();
            let _ = lower_prep(geom, rows, qkv, conv_w, cs_in, slot, q_l0, k_l0, v_l0, cs_out)
                .unwrap();
            let _ = lower_preps(geom, rows, rows, qkv, conv_w, slot, q_l0, k_l0, v_l0, cs_sides)
                .unwrap();

            let p_rows = 64u32;
            let p_chunks = p_rows / GDP_CHUNK_TOKENS;
            let qkv_p = t.take(c, p_rows, 2).unwrap();
            let y_p = t.take(GDP_DK, p_rows * 4 * h, 4).unwrap();
            let kq_p = t.take(GDP_DK, 64 * h * p_chunks, 4).unwrap();
            let v_p = t.take(GDP_DV, 64 * h * p_chunks, 4).unwrap();
            let _ = lower_prepj(geom, p_rows, qkv_p, conv_w, cs_in, slot, kq_p, v_p, cs_out)
                .unwrap();
            let _ = lower_prepj_wide(
                geom, p_rows, qkv_p, conv_w, cs_in, slot, y_p, kq_p, v_p, cs_out,
            )
            .unwrap();

            let cursor = t.take(lanes, 1, 4).unwrap();
            let valid = t.take(lanes, 1, 4).unwrap();
            let s = t.take(GDP_DV, GDP_DK * h * slots * lanes, 4).unwrap();
            let kp = t.take(64, 224 * h * slots * lanes, 4).unwrap();
            let p = t.take(64, 64 * h * slots * lanes, 4).unwrap();
            let o = t.take(GDP_DV, h * rows * lanes, 4).unwrap();
            let _ = lower_grid(
                geom, rows, lanes, slots, q, k, v, eg, beta, cursor, valid, s, kp, p, o,
            )
            .unwrap();

            let out_dim = h * GDP_DV;
            let z = t.take(out_dim, rows * lanes, 2).unwrap();
            let norm_w = t.take(out_dim, 1, 2).unwrap();
            let core = t.take(out_dim, rows * lanes, 2).unwrap();
            let _ = lower_post(geom, rows * lanes, out_dim, 0, o, z, norm_w, core).unwrap();
            assert!(lower_post(geom, rows, out_dim, u32::MAX, o, z, norm_w, core).is_err());
        }
    }

    #[test]
    fn gdp_ref_state_is_bit_invariant_across_tile_sizes_rollbacks_and_prefix_resume() {
        let h = 4usize;
        let total = 48usize;
        let dk = GDP_DK as usize;
        let dv = GDP_DV as usize;
        let mut seed = 0x9e37_79b9_u64;
        let mut next_f = |mid: f32, span: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((seed >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
            mid + span * u
        };
        let q: Vec<f32> = (0..total * h * dk).map(|_| on_grid(next_f(0.0, 0.3))).collect();
        let k: Vec<f32> = (0..total * h * 3 * dk).map(|_| on_grid(next_f(0.0, 0.3))).collect();
        let v: Vec<f32> = (0..total * h * 3 * dv).map(|_| next_f(0.0, 0.8)).collect();
        let eg: Vec<f32> = (0..total * h).map(|_| next_f(0.65, 0.3)).collect();
        let beta: Vec<f32> = (0..total * h * 3).map(|_| next_f(0.5, 0.45)).collect();

        // Single-row golden trace
        let mut st1 = GdpRefLaneState::new(h);
        let mut out1 = Vec::with_capacity(total * h * dv);
        for t in 0..total {
            let o = st1
                .step_and_commit(
                    1,
                    1,
                    &q[t * h * dk..(t + 1) * h * dk],
                    &k[t * h * 3 * dk..(t + 1) * h * 3 * dk],
                    &v[t * h * 3 * dv..(t + 1) * h * 3 * dv],
                    &eg[t * h..(t + 1) * h],
                    &beta[t * h * 3..(t + 1) * h * 3],
                )
                .unwrap();
            out1.extend_from_slice(&o);
        }

        // Drafted steps with rejections crossing 16-token boundaries
        let mut st_draft = GdpRefLaneState::new(h);
        let mut out_draft = Vec::with_capacity(total * h * dv);
        let sched = [(5, 3), (8, 5), (12, 10), (14, 11), (10, 8), (11, 11)]; // accepts = 48
        for (draft_n, acc_n) in sched {
            let p = st_draft.position;
            let o = st_draft
                .step_and_commit(
                    draft_n,
                    acc_n,
                    &q[p * h * dk..(p + draft_n) * h * dk],
                    &k[p * h * 3 * dk..(p + draft_n) * h * 3 * dk],
                    &v[p * h * 3 * dv..(p + draft_n) * h * 3 * dv],
                    &eg[p * h..(p + draft_n) * h],
                    &beta[p * h * 3..(p + draft_n) * h * 3],
                )
                .unwrap();
            out_draft.extend_from_slice(&o[..acc_n * h * dv]);
        }
        assert_eq!(out1, out_draft);
        assert_eq!(st1.s[(total / 16) & 1], st_draft.s[(total / 16) & 1]);

        // Prefix save at 32 tokens, restore into a brand new lane, run 32..48
        let mut st_pre = GdpRefLaneState::new(h);
        let _ = st_pre
            .step_and_commit(
                32,
                32,
                &q[..32 * h * dk],
                &k[..32 * h * 3 * dk],
                &v[..32 * h * 3 * dv],
                &eg[..32 * h],
                &beta[..32 * h * 3],
            )
            .unwrap();
        let snap = st_pre.save_prefix().unwrap();
        let mut st_res = GdpRefLaneState::new(h);
        st_res.restore_prefix(&snap).unwrap();
        let out_tail = st_res
            .step_and_commit(
                16,
                16,
                &q[32 * h * dk..],
                &k[32 * h * 3 * dk..],
                &v[32 * h * 3 * dv..],
                &eg[32 * h..],
                &beta[32 * h * 3..],
            )
            .unwrap();
        assert_eq!(&out1[32 * h * dv..], &out_tail[..]);
        assert_eq!(st1.s[(total / 16) & 1], st_res.s[(total / 16) & 1]);
    }

    #[test]
    fn all_13_gdp_kernels_cover_exact_walked_grid_for_widths_1_to_1024() {
        let arena = Arena::hbm(0x1001_6000_8000_0000, 16u64 << 30).unwrap();
        let assert_step_grid = |step: &GdpStep, want_dim0: u32, want_dim1: u32| {
            let GdpStep::Kernel(p, _, _) = step else { panic!("expected kernel step") };
            assert_eq!(p.space.grid, [want_dim0, want_dim1, 1, 1, 1], "{} grid mismatch", p.file);
            assert_eq!(p.space.base, [0; 5], "{} base must be zero", p.file);
            assert_eq!(p.space.first_tpc, 0, "{} first_tpc must be 0", p.file);
            assert!(p.space.box_size[0] >= 1 && p.space.box_size[1] >= 1);
            let mut cov0 = 0u64;
            let mut x = 0u32;
            while x < p.space.grid[0] {
                let bx = p.space.box_size[0].min(p.space.grid[0] - x);
                cov0 += u64::from(bx);
                x += bx;
            }
            assert_eq!(cov0, u64::from(want_dim0));
            let mut cov1 = 0u64;
            let mut y = 0u32;
            while y < p.space.grid[1] {
                let by = p.space.box_size[1].min(p.space.grid[1] - y);
                cov1 += u64::from(by);
                y += by;
            }
            assert_eq!(cov1, u64::from(want_dim1));
        };
        let mut seen = std::collections::BTreeSet::new();
        for (h, lb) in [
            (6u32, None),
            (10u32, Some(-20.0)),
            (12u32, None),
            (20u32, Some(-20.0)),
            (24u32, None),
            (40u32, Some(-20.0)),
        ] {
            let cfg = GdpConfig {
                n_qk_heads: u64::from(h), n_v_heads: u64::from(h), qk_head_dim: 128, v_head_dim: 64,
                conv_kernel_size: 4, num_householder: 3, decay_lower_bound: lb,
            };
            let geom = GdpGeometry::from_config(&cfg, 1e-5).unwrap();
            let c = geom.conv_channels;
            let out_dim = h * GDP_DV;
            let mut t = Take { from: arena.backing(), used: 0 };
            let dec = t.take(h, 1024, 2).unwrap();
            let bet_in = t.take(3 * h, 1024, 2).unwrap();
            let alog = t.take(64, 1, 4).unwrap();
            let dt = t.take(64, 1, 4).unwrap();
            let slot = t.take(2, 1, 4).unwrap();
            let eg = t.take(64, 1024, 4).unwrap();
            let beta = t.take(64, 3 * 1024, 4).unwrap();
            let qkv = t.take(c, 1024, 2).unwrap();
            let cw = t.take(c, 4, 2).unwrap();
            let csin = t.take(c, 3, 4).unwrap();
            let csout = t.take(c, 3, 4).unwrap();
            let csring = t.take(c, 3 * 32, 4).unwrap();
            let q = t.take(GDP_DK, h * 1024, 4).unwrap();
            let k = t.take(GDP_DK, 3 * h * 1024, 4).unwrap();
            let v = t.take(GDP_DV, 3 * h * 1024, 4).unwrap();
            let y_wide = t.take(GDP_DK, 1024 * 4 * h, 4).unwrap();
            let kq = t.take(GDP_DK, 64 * h * 64, 4).unwrap();
            let tv = t.take(GDP_DV, 64 * h * 64, 4).unwrap();
            let o = t.take(GDP_DV, h * 1024, 4).unwrap();
            let z = t.take(out_dim, 1024, 2).unwrap();
            let nw = t.take(out_dim, 1, 2).unwrap();
            let core = t.take(out_dim, 1024, 2).unwrap();
            let cur = t.take(16, 1, 4).unwrap();
            let val = t.take(16, 1, 4).unwrap();
            let s_st = t.take(GDP_DV, GDP_DK * h * 2 * 16, 4).unwrap();
            let kp = t.take(64, 224 * h * 2 * 16, 4).unwrap();
            let p_buf = t.take(64, 64 * h * 2 * 16, 4).unwrap();
            let work = t.take(1024, 128 * 1024, 4).unwrap();

            for rows in 1u32..=1024 {
                let r = u64::from(rows);
                let rg = if rows <= 8 { 1 } else { 4 };
                let st = lower_gate(geom, rows, dec.subspan(0, u64::from(h) * r * 2).unwrap(), bet_in.subspan(0, u64::from(3 * h) * r * 2).unwrap(), alog, dt, slot, eg.subspan(0, 64 * r * 4).unwrap(), beta.subspan(0, 64 * 3 * r * 4).unwrap()).unwrap();
                if let GdpStep::Kernel(p, ..) = &st { seen.insert(p.file); }
                assert_step_grid(&st, rows.div_ceil(rg), 1);

                let st = lower_prep(geom, rows, qkv.subspan(0, u64::from(c) * r * 2).unwrap(), cw, csin, slot, q.subspan(0, u64::from(GDP_DK * h) * r * 4).unwrap(), k.subspan(0, u64::from(GDP_DK * 3 * h) * r * 4).unwrap(), v.subspan(0, u64::from(GDP_DV * 3 * h) * r * 4).unwrap(), csout).unwrap();
                if let GdpStep::Kernel(p, ..) = &st { seen.insert(p.file); }
                assert_step_grid(&st, 11 * h / 2, 1);

                if rows <= 16 {
                    let st = lower_preps(geom, rows, 16, qkv.subspan(0, u64::from(c) * r * 2).unwrap(), cw, slot, q.subspan(0, u64::from(GDP_DK * h) * r * 4).unwrap(), k.subspan(0, u64::from(GDP_DK * 3 * h) * r * 4).unwrap(), v.subspan(0, u64::from(GDP_DV * 3 * h) * r * 4).unwrap(), csring).unwrap();
                    if let GdpStep::Kernel(p, ..) = &st { seen.insert(p.file); }
                    assert_step_grid(&st, 11 * h / 2, 1);

                    for &lanes in &[1u32, 4, 16] {
                        let st = lower_grid(geom, rows, lanes, 2, q.subspan(0, u64::from(GDP_DK * h * rows * lanes) * 4).unwrap(), k.subspan(0, u64::from(GDP_DK * 3 * h * rows * lanes) * 4).unwrap(), v.subspan(0, u64::from(GDP_DV * 3 * h * rows * lanes) * 4).unwrap(), eg.subspan(0, 64 * u64::from(rows * lanes) * 4).unwrap(), beta.subspan(0, 64 * 3 * u64::from(rows * lanes) * 4).unwrap(), cur.subspan(0, u64::from(lanes) * 4).unwrap(), val.subspan(0, u64::from(lanes) * 4).unwrap(), s_st.subspan(0, u64::from(GDP_DV * GDP_DK * h * 2 * lanes) * 4).unwrap(), kp.subspan(0, 64 * 224 * u64::from(h * 2 * lanes) * 4).unwrap(), p_buf.subspan(0, 64 * 64 * u64::from(h * 2 * lanes) * 4).unwrap(), o.subspan(0, u64::from(GDP_DV * h * rows * lanes) * 4).unwrap()).unwrap();
                        if let GdpStep::Kernel(p, ..) = &st { seen.insert(p.file); }
                        assert_step_grid(&st, h, lanes);
                    }
                }
                if rows.is_multiple_of(16) {
                    let n = rows / 16;
                    let st = lower_prepj(geom, rows, qkv.subspan(0, u64::from(c) * r * 2).unwrap(), cw, csin, slot, kq.subspan(0, u64::from(GDP_DK * 64 * h * n) * 4).unwrap(), tv.subspan(0, u64::from(GDP_DV * 64 * h * n) * 4).unwrap(), csout).unwrap();
                    if let GdpStep::Kernel(p, ..) = &st { seen.insert(p.file); }
                    assert_step_grid(&st, 11 * h / 2, 1);

                    let rg = prepj_wide_rg(rows);
                    let nrg = rows.div_ceil(rg);
                    let [sta, stb] = lower_prepj_wide(
                        geom,
                        rows,
                        qkv.subspan(0, u64::from(c) * r * 2).unwrap(),
                        cw,
                        csin,
                        slot,
                        y_wide.subspan(0, prepj_wide_y_bytes(geom, rows)).unwrap(),
                        kq.subspan(0, u64::from(GDP_DK * 64 * h * n) * 4).unwrap(),
                        tv.subspan(0, u64::from(GDP_DV * 64 * h * n) * 4).unwrap(),
                        csout,
                    )
                    .unwrap();
                    if let GdpStep::Kernel(p, ..) = &sta { seen.insert(p.file); }
                    if let GdpStep::Kernel(p, ..) = &stb { seen.insert(p.file); }
                    assert_step_grid(&sta, (11 * h / 2) * nrg, 1);
                    assert_step_grid(&stb, 4 * h * nrg, 1);

                    if h * n <= 1024 && (h * n <= 256 || (h * n).is_multiple_of(8)) {
                        for &with_end in &[false, true] {
                            let tile = if with_end { GdpTile::new(geom, rows).unwrap().apart() } else { GdpTile::new(geom, rows).unwrap() };
                            let layer = GdpTileLayer {
                                kq: kq.subspan(0, u64::from(GDP_DK * 64 * h * n) * 4).unwrap(),
                                v: tv.subspan(0, u64::from(GDP_DV * 64 * h * n) * 4).unwrap(),
                                eg: eg.subspan(0, 64 * r * 4).unwrap(),
                                beta: beta.subspan(0, 64 * 3 * r * 4).unwrap(),
                                from: s_st.subspan(0, u64::from(GDP_DV * GDP_DK * h) * 4).unwrap(),
                                to: s_st.subspan(u64::from(GDP_DV * GDP_DK * h) * 4, u64::from(GDP_DV * GDP_DK * h) * 4).unwrap(),
                                o: o.subspan(0, u64::from(GDP_DV * h) * r * 4).unwrap(),
                                end: with_end.then(|| GdpTileEnd {
                                    slot,
                                    kp: kp.subspan(0, 64 * 224 * u64::from(h * 2) * 4).unwrap(),
                                    p: p_buf.subspan(0, 64 * 64 * u64::from(h * 2) * 4).unwrap(),
                                }),
                            };
                            for step in tile.lower(&layer, work.subspan(0, tile.work_bytes()).unwrap()).unwrap() {
                                if let GdpStep::Kernel(p, ..) = &step {
                                    seen.insert(p.file);
                                    let want0 = match p.file {
                                        "gdp_coef_gaudi2.o" | "gdp_out_gaudi2.o" => h * n,
                                        "gdp_rows_gaudi2.o" => h,
                                        "gdp_next_gaudi2.o" | "gdp_last_gaudi2.o" => 4 * h,
                                        other => panic!("unexpected GDP tile kernel {other}"),
                                    };
                                    assert_step_grid(&step, want0, 1);
                                }
                            }
                        }
                    }
                }
                let st = lower_post(geom, rows, out_dim, 0, o.subspan(0, u64::from(GDP_DV * h) * r * 4).unwrap(), z.subspan(0, u64::from(out_dim) * r * 2).unwrap(), nw, core.subspan(0, u64::from(out_dim) * r * 2).unwrap()).unwrap();
                if let GdpStep::Kernel(p, ..) = &st { seen.insert(p.file); }
                assert_step_grid(&st, h / 2, rows.div_ceil(16));
            }
        }
        assert_eq!(seen.len(), 13, "expected all 13 GDP kernels checked, got {:?}", seen);
    }

    #[test]
    fn gdp_dag_predecessors_enforces_wait_limit_controls_rejections_and_interlocking_joins() {
        let arena = Arena::hbm(0x1001_6000_8000_0000, 64 * 1024 * 1024).unwrap();
        let mat_bytes = 64u64 * 64 * 4;
        let in_a = arena.backing().subspan(0, mat_bytes).unwrap();
        let in_b = arena.backing().subspan(mat_bytes, mat_bytes).unwrap();
        let in_b_wide = arena.backing().subspan(2 * mat_bytes, 140 * mat_bytes).unwrap();
        let out_pool = arena.backing().subspan(160 * mat_bytes, 140 * mat_bytes).unwrap();
        let final_out = arena.backing().subspan(320 * mat_bytes, 140 * mat_bytes).unwrap();

        let make_writer = |idx: usize| -> GdpStep {
            let dst = out_pool.subspan(idx as u64 * mat_bytes, mat_bytes).unwrap();
            strict_product(1, [64, 64, 64], false, BLayout::Kn, [in_a, in_b, dst]).unwrap()
        };

        // 1) Exact MAX_WAITS (64) stays unchanged; over-limit (65, 130) repairs to <= MAX_WAITS.
        for writers in [direct_order::MAX_WAITS, direct_order::MAX_WAITS + 1, 130] {
            let mut steps: Vec<GdpStep> = (0..writers).map(&make_writer).collect();
            let a_all = out_pool.subspan(0, writers as u64 * mat_bytes).unwrap();
            let b_all = in_b_wide.subspan(0, writers as u64 * mat_bytes).unwrap();
            let c_all = final_out.subspan(0, writers as u64 * mat_bytes).unwrap();
            steps.push(strict_product(writers as u32, [64, 64, 64], false, BLayout::Kn, [a_all, b_all, c_all]).unwrap());

            let accesses: Vec<Access> = steps.iter().map(gdp_step_access).collect();
            let got = gdp_dag_predecessors(&steps, &[]).unwrap();
            assert_eq!(got, direct_order::bounded_predecessors(&accesses, &[]).unwrap());
            assert!(got.iter().all(|p| p.len() <= direct_order::MAX_WAITS));
            if writers == direct_order::MAX_WAITS {
                assert_eq!(got, direct_order::predecessors(&accesses, &[]).unwrap());
                assert_eq!(got[writers].len(), direct_order::MAX_WAITS);
            } else {
                assert_eq!(got[writers].len(), direct_order::MAX_WAITS);
            }
        }

        // 2) Valid control edges are preserved; invalid control edges match direct_order errors.
        let ctrl_steps: Vec<GdpStep> = (0..4).map(&make_writer).collect();
        let ctrl_preds = gdp_dag_predecessors(&ctrl_steps, &[(0, 2), (2, 3)]).unwrap();
        assert_eq!(ctrl_preds, vec![vec![], vec![], vec![0], vec![2]]);
        let accesses: Vec<Access> = ctrl_steps.iter().map(gdp_step_access).collect();
        for bad in [&[(2, 1)][..], &[(0, 4)][..], &[(1, 1)][..]] {
            let err = gdp_dag_predecessors(&ctrl_steps, bad).unwrap_err().to_string();
            assert_eq!(err, direct_order::bounded_predecessors(&accesses, bad).unwrap_err());
        }

        // 3) Adversarial 2-stage interlocking cascade built from real GdpSteps:
        //    steps[0..64]   -> out_pool[0..64]
        //    steps[64..128] -> out_pool[64..128]
        //    steps[128]     -> reads out_pool[0..64] (64 waits), writes c_out right after out_pool[127]
        //    steps[129]     -> reads out_pool[64..128] + c_out[0] (65 waits -> repair pushes 128 to 65!)
        let mut cascade: Vec<GdpStep> = (0..128).map(&make_writer).collect();
        let buf_a = out_pool.subspan(0, 64 * mat_bytes).unwrap();
        let b64 = in_b_wide.subspan(0, 64 * mat_bytes).unwrap();
        let c_out = arena.backing().subspan((160 + 128) * mat_bytes, 64 * mat_bytes).unwrap();
        cascade.push(strict_product(64, [64, 64, 64], false, BLayout::Kn, [buf_a, b64, c_out]).unwrap());
        // Contiguous span covering out_pool[64..128] (64 matrices) + first matrix of c_out (1 matrix) = 65 matrices.
        let buf_b_and_c = arena.backing().subspan((160 + 64) * mat_bytes, 65 * mat_bytes).unwrap();
        let b65 = in_b_wide.subspan(0, 65 * mat_bytes).unwrap();
        let fin65 = arena.backing().subspan(400 * mat_bytes, 65 * mat_bytes).unwrap();
        cascade.push(strict_product(65, [64, 64, 64], false, BLayout::Kn, [buf_b_and_c, b65, fin65]).unwrap());

        let cas_accesses: Vec<Access> = cascade.iter().map(gdp_step_access).collect();
        let raw = direct_order::predecessors(&cas_accesses, &[]).unwrap();
        assert_eq!((raw[128].len(), raw[129].len()), (64, 65));
        let got = gdp_dag_predecessors(&cascade, &[]).unwrap();
        assert_eq!(got, direct_order::bounded_predecessors(&cas_accesses, &[]).unwrap());
        assert!(got.iter().all(|p| p.len() <= direct_order::MAX_WAITS));
        // Every writer 0..128 and step 128 must still reach step 129.
        let mut reach = vec![vec![false; cascade.len()]; cascade.len()];
        for (j, list) in got.iter().enumerate() {
            for &p in list {
                reach[j][p] = true;
                for i in 0..p {
                    if reach[p][i] {
                        reach[j][i] = true;
                    }
                }
            }
        }
        for i in 0..64 {
            assert!(reach[128][i], "GDP cascade lost dependency {i} -> 128");
        }
        for i in 64..=128 {
            assert!(reach[129][i], "GDP cascade lost dependency {i} -> 129");
        }
    }
}
