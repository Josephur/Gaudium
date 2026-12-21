//! Deterministic HBM layout for Muse Glimmer 1.5 30B Direct-SCAL (BF16 or FP8 dense weights, 1 lane,
//! up to 1,048,576 context).
use super::{
    is_full_layer, Result, DG_FC_IN, DG_KP, DG_KV_DIM, DG_LAYERS, DG_Q_DIM, HEAD_DIM, HIDDEN,
    INTER, KV_CHUNK, KV_DIM, MAX_CHUNKS, MAX_CTX, N_KV_HEADS, N_LAYERS, PF_M_ATTN, PF_SUB,
    PF_SUBS, PF_SWA_SUB, PREFILL_ROWS, PV_CHUNK, Q_DIM, ROWS,
    SWA_RING, VOCAB, VOCAB_PAD,
};
use crate::engine::direct_pages::program;
use crate::engine::direct_select::{SelectGeometry, SelectScratch, SelectWeights, DEFAULT_CHUNKS};
use g2cf_exec::arena::{Arena, Span, CACHE_LINE};

/// Query rows per KV head for `Gemm::bf16_nk` in paged decode (padded to 512 so T=1 and T=16
/// share the exact same `K Q^T` tile geometry).
pub(super) const DECODE_Q_ROWS: u32 = 512;
/// Live query rows processed after `K Q^T` (`attn_cols_exp`, `V^T P^T`, `fold`, `finish`):
/// 128 for `T = 1` (16 active query heads), 256 for `T = 16` (16 * 16 active query rows).
pub(super) const T1_LIVE_ROWS: u32 = 128;
pub(super) const BLOCK_LIVE_ROWS: u32 = 16 * ROWS;

/// On-card selector geometry of Muse Glimmer's DFlash2 drafter.
pub(super) const DRAFT_SELECT_GEOM: SelectGeometry = SelectGeometry {
    vocab_pad: VOCAB_PAD,
    vocab: VOCAB as u32,
    rows: ROWS,
    hidden: HIDDEN,
    chunks: DEFAULT_CHUNKS,
};

#[derive(Clone, Copy, Debug)]
pub(super) struct LayerSpans<S = Span> {
    pub(super) in_norm: Span,
    pub(super) post_attn_norm: Span,
    pub(super) pre_ff_norm: Span,
    pub(super) post_ff_norm: Span,
    pub(super) q_proj: Span,
    pub(super) kv_proj: Span, // [512, 6656] = k_proj [256, 6656] || v_proj [256, 6656]
    pub(super) gate_proj: Span,
    pub(super) o_proj: Span,
    pub(super) mlp_gate: Span,
    pub(super) mlp_up: Span,
    pub(super) mlp_down: Span,
    /// `[64] f32` static FP8 scale table (`fp8_onescale::sidx`); unused with BF16 weights.
    pub(super) scale: S,
    /// SWA layers: `[128, SWA_RING, 2]` BF16.
    /// Full layers: `k_cache` = `[128, 16384, 2, 64]` BF16, `v_cache` = `[128, 8192, 2, 128]` BF16.
    pub(super) k_cache: Span,
    pub(super) v_cache: Span,
}

impl LayerSpans {
    /// Contiguous `[128, 16384, 2]` BF16 subspan for global K chunk `c` (`0..64`).
    pub(super) fn k_chunk(&self, c: usize) -> Result<Span> {
        let chunk_bytes = bf16_bytes(u64::from(N_KV_HEADS) * u64::from(KV_CHUNK) * u64::from(HEAD_DIM));
        Ok(self.k_cache.subspan(c as u64 * chunk_bytes, chunk_bytes)?)
    }

    /// Contiguous `[128, 8192, 2]` BF16 subspan for global V half-chunk `vc` (`0..128`).
    pub(super) fn v_half_chunk(&self, vc: usize) -> Result<Span> {
        let chunk_bytes = bf16_bytes(u64::from(N_KV_HEADS) * u64::from(PV_CHUNK) * u64::from(HEAD_DIM));
        Ok(self.v_cache.subspan(vc as u64 * chunk_bytes, chunk_bytes)?)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ScratchSpans {
    pub(super) tok_id: Span,      // [1] I32
    pub(super) cursor: Span,      // [1] I32
    pub(super) res_a: Span,       // [6656] BF16
    pub(super) res_b: Span,       // [6656] BF16
    pub(super) res_c: Span,       // [6656] BF16
    pub(super) nrm_a: Span,       // [6656] BF16
    pub(super) nrm_b: Span,       // [6656] BF16
    pub(super) q_buf: Span,       // [4096] BF16
    pub(super) kv_buf: Span,      // [512] BF16
    pub(super) gate_buf: Span,    // [4096] BF16
    pub(super) q_grouped: Span,   // [128, DECODE_Q_ROWS, 2] BF16 (rows 0..16 active, 16..512 zero)
    pub(super) ao_flat: Span,     // [4096] BF16
    pub(super) o_buf: Span,       // [6656] BF16
    pub(super) mlp_gate: Span,    // [19968] BF16
    pub(super) mlp_up: Span,      // [19968] BF16
    pub(super) mlp_act: Span,     // [19968] BF16
    pub(super) mlp_down: Span,    // [6656] BF16
    pub(super) logits_raw: Span,  // [202240] BF16
    pub(super) logits_out: Span,  // [202240] BF16
    pub(super) kept: Option<Kept>,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(super) struct BlockScratch {
    pub(super) tok_ids: Span,     // [ROWS] I32
    pub(super) cursor: Span,      // [1] I32
    pub(super) res_a: Span,       // [HIDDEN, ROWS] BF16
    pub(super) res_b: Span,
    pub(super) res_c: Span,
    pub(super) nrm_a: Span,       // [HIDDEN, ROWS] BF16
    pub(super) nrm_b: Span,
    pub(super) q_buf: Span,       // [Q_DIM, ROWS] BF16
    pub(super) kv_buf: Span,      // [512, ROWS] BF16
    pub(super) gate_buf: Span,    // [Q_DIM, ROWS] BF16
    pub(super) q_grouped: Span,   // [128, DECODE_Q_ROWS, 2] BF16 (rows 0..256 active, 256..512 zero)
    pub(super) ao_flat: Span,     // [Q_DIM, ROWS] BF16
    pub(super) o_buf: Span,       // [HIDDEN, ROWS] BF16
    pub(super) mlp_gate: Span,    // [INTER, ROWS] BF16
    pub(super) mlp_up: Span,
    pub(super) mlp_act: Span,
    pub(super) mlp_down: Span,    // [HIDDEN, ROWS] BF16
    pub(super) logits_raw: Span,  // [VOCAB_PAD, ROWS] BF16
    pub(super) logits_out: Span,
    pub(super) taps_cat: Span,
    pub(super) argmax_out: Span,
    pub(super) kept: Option<Kept>,
}

/// What a tapped layout asks for beyond the rotating scratch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Retain {
    /// The full-attention layer whose query block a reader takes.
    pub(super) query: Option<usize>,
}

/// Planes of one step program that stay intact from the node that writes
/// them until the next step: every layer's output rows, and the query block
/// of one full-attention layer. The rotating planes are recycled two layers
/// later, so a reader of the taps is given these instead.
#[derive(Clone, Copy, Debug)]
pub(super) struct Kept {
    outputs: [Span; N_LAYERS],
    query: Option<(usize, Span)>,
}

impl Kept {
    // TODO(rusty-bends-overhaul): residual index 2l+2 is layer l's output and
    // layer l+1's input, and no other index maps to a kept plane.
    fn residual(kept: &Option<Self>, idx: usize, rotating: [Span; 3]) -> Span {
        match kept {
            Some(k) if idx >= 2 && idx % 2 == 0 && (idx - 2) / 2 < N_LAYERS => {
                k.outputs[(idx - 2) / 2]
            }
            _ => rotating[idx % 3],
        }
    }

    /// Output rows of `layer`.
    pub(super) fn output(&self, layer: usize) -> Option<Span> {
        self.outputs.get(layer).copied()
    }

    /// The kept query block, if it is `layer`'s.
    pub(super) fn query(&self, layer: usize) -> Option<Span> {
        self.query.filter(|&(l, _)| l == layer).map(|(_, s)| s)
    }
}

impl BlockScratch {
    pub(super) fn residual(&self, idx: usize) -> Span {
        Kept::residual(&self.kept, idx, [self.res_a, self.res_b, self.res_c])
    }

    /// Where `layer` writes its grouped queries: its own kept block, or the
    /// scratch every other full-attention layer shares.
    #[cfg(test)]
    pub(super) fn query(&self, layer: usize) -> Span {
        self.kept.and_then(|k| k.query(layer)).unwrap_or(self.q_grouped)
    }

    pub(super) fn layer_io(&self, layer: usize) -> (Span, Span, Span) {
        (
            self.residual(2 * layer),
            self.residual(2 * layer + 1),
            self.residual(2 * layer + 2),
        )
    }

    pub(super) fn final_residual(&self) -> Span {
        self.residual(2 * (N_LAYERS - 1) + 2)
    }
}


/// Scratch buffers for high-M (`PREFILL_ROWS = 256`) chunked prefill.
#[derive(Clone, Copy, Debug)]
pub(super) struct PrefillScratch {
    pub(super) tok_ids: Span,
    pub(super) cursors: [Span; PF_SUBS],
    pub(super) res_a: Span,
    pub(super) res_b: Span,
    pub(super) res_c: Span,
    pub(super) nrm_a: Span,
    pub(super) nrm_b: Span,
    pub(super) q_buf: Span,
    pub(super) kv_buf: Span,
    pub(super) gate_buf: Span,
    pub(super) q_grouped: Span,
    pub(super) ao_flat_swa: [Span; 3],
    pub(super) ao_flat: Span,
    pub(super) o_buf: Span,
    pub(super) mlp_gate: Span,
    pub(super) mlp_up: Span,
    pub(super) mlp_act: Span,
    pub(super) mlp_down: Span,
    pub(super) taps_cat: Span,
}

impl PrefillScratch {
    pub(super) fn residual(&self, idx: usize) -> Span {
        [self.res_a, self.res_b, self.res_c][idx % 3]
    }
    pub(super) fn layer_io(&self, layer: usize) -> (Span, Span, Span) {
        (
            self.residual(2 * layer),
            self.residual(2 * layer + 1),
            self.residual(2 * layer + 2),
        )
    }
    pub(super) fn final_residual(&self) -> Span {
        self.residual(2 * (N_LAYERS - 1) + 2)
    }
    pub(super) fn q_sub(&self, s: usize) -> Result<Span> {
        let bytes = bf16_bytes(u64::from(N_KV_HEADS) * u64::from(PF_M_ATTN) * u64::from(HEAD_DIM));
        Ok(self.q_grouped.subspan(s as u64 * bytes, bytes)?)
    }
    pub(super) fn gate_sub(&self, s: usize) -> Result<Span> {
        let bytes = bf16_bytes(u64::from(Q_DIM) * u64::from(PF_SUB));
        Ok(self.gate_buf.subspan(s as u64 * bytes, bytes)?)
    }
    pub(super) fn ao_sub(&self, s: usize) -> Result<Span> {
        let bytes = bf16_bytes(u64::from(Q_DIM) * u64::from(PF_SUB));
        Ok(self.ao_flat.subspan(s as u64 * bytes, bytes)?)
    }
    pub(super) fn ao_swa_sub_slot(&self, slot: usize, s: usize) -> Result<Span> {
        let bytes = bf16_bytes(u64::from(Q_DIM) * u64::from(PF_SWA_SUB));
        Ok(self.ao_flat_swa[slot].subspan(s as u64 * bytes, bytes)?)
    }
}

/// Keys of one page of full-attention prompt attention.
pub(super) const PF_PAGE: u32 = 4096;
/// Pages of one staged cache chunk.
pub(super) const PF_PAGES: usize = (KV_CHUNK / PF_PAGE) as usize;
/// Attention units of one tile against one block of keys: a sub-block of rows for each KV head.
pub(super) const PF_UNITS: u32 = PF_SUBS as u32 * N_KV_HEADS;
/// Score slots a program's units take in turn.
pub(super) const PF_SLOTS: usize = 2;
/// SWA layers fused into one prompt program.
pub(super) const PF_SWA_FUSED: usize = 3;

/// Scratch of prompt attention with the keys as rows (`engine::direct_pages`).
// TODO(rusty-bends-overhaul): every span below is exactly the extent its accessor's
// dimensions name, 128-byte aligned, and disjoint from every other span of the layout.
#[derive(Clone, Copy, Debug)]
pub(super) struct PagesScratch {
    /// `[HEAD_DIM x HEAD_DIM]` bf16 identity (uploaded once).
    pub(super) identity: Span,
    /// Staged chunk of a full layer: `[128, KV_CHUNK, 2]` bf16, keys in the value cache's row order.
    pub(super) stage_k: Span,
    /// `[2 heads][PF_PAGES][HEAD_DIM x PF_PAGE]` bf16: `V^T` of each page.
    stage_vt: Span,
    /// `[64] i32` copy of the staged chunk's first position.
    pub(super) stage_org: Span,
    /// `[1024, PAGE_CHANNELS, PF_UNITS, PF_PAGES]` f32 partials of one page program: a unit's
    /// value product, then its rows of weight sums.
    pub(super) partials: Span,
    /// `[1024, PAGE_CHANNELS, PF_UNITS]` f32 running sums of a full layer.
    pub(super) sums: Span,
    /// `[128, 1024, PF_UNITS]` f32 normalised output of a full layer (the F32 gate's input).
    pub(super) out: Span,
    /// Per fused SWA layer: the ring's keys in the value cache's row order.
    pub(super) swa_k: [Span; PF_SWA_FUSED],
    /// Per fused SWA layer: `[2 heads][HEAD_DIM x SWA_RING]` bf16.
    swa_vt: [Span; PF_SWA_FUSED],
    pub(super) swa_org: [Span; PF_SWA_FUSED],
    /// Per fused SWA layer: `[1024, RING_CHANNELS, PF_UNITS]` f32 (one key block, so already the sums).
    pub(super) swa_sums: [Span; PF_SWA_FUSED],
    pub(super) swa_out: [Span; PF_SWA_FUSED],
    /// Score slots of a unit pipeline, `[PF_PAGE x 1024]` bf16 each: the matrix engines fill
    /// one while the vector cores weigh the other. A product of more than 2,048 rows takes
    /// HBM operands only, so the slots are not in device SRAM.
    pub(super) slots: [Span; PF_SLOTS],
}

impl PagesScratch {
    pub(super) const VT_PAGE_BYTES: u64 = HEAD_DIM as u64 * PF_PAGE as u64 * 2;
    pub(super) const VT_RING_BYTES: u64 = HEAD_DIM as u64 * SWA_RING as u64 * 2;
    /// Rows of a page unit's partial: the head's channels, then one row of weight sums a box.
    pub(super) const PAGE_CHANNELS: u32 = program::partial_rows(HEAD_DIM, PF_PAGE);
    /// Rows of a ring unit's partial.
    pub(super) const RING_CHANNELS: u32 = program::partial_rows(HEAD_DIM, SWA_RING);
    /// `[PAGE_CHANNELS x PF_M_ATTN]` f32: one page unit's partial.
    pub(super) const PARTIAL_BYTES: u64 = Self::PAGE_CHANNELS as u64 * PF_M_ATTN as u64 * 4;
    /// `[RING_CHANNELS x PF_M_ATTN]` f32: one ring unit's partial.
    pub(super) const RING_PARTIAL_BYTES: u64 = Self::RING_CHANNELS as u64 * PF_M_ATTN as u64 * 4;
    pub(super) const PAGE_SLOT_BYTES: u64 = PF_PAGE as u64 * PF_M_ATTN as u64 * 2;

    /// `V^T` operand of staged page `page` of KV head `head`.
    pub(super) fn stage_vt(&self, head: usize, page: usize) -> Result<Span> {
        if head >= N_KV_HEADS as usize || page >= PF_PAGES {
            return Err("staged value page out of range".into());
        }
        Ok(self.stage_vt.subspan((head * PF_PAGES + page) as u64 * Self::VT_PAGE_BYTES, Self::VT_PAGE_BYTES)?)
    }
    /// `V^T` operand of fused SWA layer `idx`, KV head `head`.
    pub(super) fn swa_vt(&self, idx: usize, head: usize) -> Result<Span> {
        if head >= N_KV_HEADS as usize {
            return Err("ring value head out of range".into());
        }
        Ok(self.swa_vt[idx].subspan(head as u64 * Self::VT_RING_BYTES, Self::VT_RING_BYTES)?)
    }
    /// Every `V^T` operand: `(span, keys)`.
    #[cfg(test)]
    pub(super) fn value_operands(&self) -> Result<Vec<(Span, u32)>> {
        let mut v = Vec::new();
        for head in 0..N_KV_HEADS as usize {
            for page in 0..PF_PAGES {
                v.push((self.stage_vt(head, page)?, PF_PAGE));
            }
            for idx in 0..PF_SWA_FUSED {
                v.push((self.swa_vt(idx, head)?, SWA_RING));
            }
        }
        Ok(v)
    }
    /// The partial of unit `unit` of page `page` in a page program.
    pub(super) fn partial(&self, page: usize, unit: u32) -> Result<Span> {
        Ok(self.partials.subspan((page as u64 * u64::from(PF_UNITS) + u64::from(unit)) * Self::PARTIAL_BYTES, Self::PARTIAL_BYTES)?)
    }
    /// The F32 gate input of sub-block `s` in a normalised output.
    pub(super) fn gate_in(out: Span, s: usize) -> Result<Span> {
        let bytes = u64::from(N_KV_HEADS) * u64::from(PF_M_ATTN) * u64::from(HEAD_DIM) * 4;
        Ok(out.subspan(s as u64 * bytes, bytes)?)
    }
    /// Byte layout inside `partials` (38 MiB, prefill-sized) during decode:
    /// - `[0 .. 8 MiB)`: up to 16 contiguous decode pages (`4 chunks * 4 pages * 2 heads`, at most
    ///   `4.98 MiB` for `BLOCK_LIVE_ROWS = 256` and `2.49 MiB` for `T1_LIVE_ROWS = 128`).
    /// - `[8 MiB .. 24 MiB + 256 B)`: secondary staged-chunk buffer (`stage_k`, `stage_vt`,
    ///   `stage_org`) used for zero-extra-HBM double-buffering inside pipelined multi-chunk DAGs.
    // TODO(rusty-bends-overhaul): prove decode partials [0..8 MiB) and secondary stage buffers
    // [8 MiB..24 MiB + 256) are 128-byte aligned, disjoint, and fit inside `partials`.
    const DECODE_STAGE2_BASE: u64 = 8 << 20;
    const STAGE_K_BYTES: u64 = N_KV_HEADS as u64 * KV_CHUNK as u64 * HEAD_DIM as u64 * 2;
    const STAGE_VT_BYTES: u64 = N_KV_HEADS as u64 * PF_PAGES as u64 * Self::VT_PAGE_BYTES;

    /// Partial `[PAGE_CHANNELS x rows]` f32 of decode page `page` (`0..16`), KV head `head`.
    pub(super) fn decode_partial(&self, rows: u32, page: usize, head: usize) -> Result<Span> {
        let unit_bytes = u64::from(Self::PAGE_CHANNELS) * u64::from(rows) * 4;
        let idx = page as u64 * u64::from(N_KV_HEADS) + head as u64;
        let end = (idx + 1) * unit_bytes;
        if end > Self::DECODE_STAGE2_BASE {
            return Err("decode partial exceeds scratch budget before secondary stage buffer".into());
        }
        Ok(self.partials.subspan(idx * unit_bytes, unit_bytes)?)
    }
    /// All partials `[rows, PAGE_CHANNELS, N_KV_HEADS, pages]` f32 of a decode page program (`1..=16` pages).
    pub(super) fn decode_parts(&self, rows: u32, pages: usize) -> Result<Span> {
        let bytes = pages as u64 * u64::from(N_KV_HEADS) * u64::from(Self::PAGE_CHANNELS) * u64::from(rows) * 4;
        if bytes > Self::DECODE_STAGE2_BASE {
            return Err("decode partials exceed scratch budget before secondary stage buffer".into());
        }
        Ok(self.partials.subspan(0, bytes)?)
    }
    /// Staged key chunk `[128, KV_CHUNK, 2]` bf16 for decode stage slot `slot` (0 = `stage_k`, 1 = inside `partials`).
    pub(super) fn decode_stage_k(&self, slot: usize) -> Result<Span> {
        match slot {
            0 => Ok(self.stage_k),
            1 => Ok(self.partials.subspan(Self::DECODE_STAGE2_BASE, Self::STAGE_K_BYTES)?),
            _ => Err("decode stage slot out of range".into()),
        }
    }
    /// Whole staged `V^T` buffer (`2 * PF_PAGES * VT_PAGE_BYTES`) for decode stage slot `slot`.
    pub(super) fn decode_stage_vt_all(&self, slot: usize) -> Result<Span> {
        match slot {
            0 => Ok(self.stage_vt),
            1 => Ok(self.partials.subspan(Self::DECODE_STAGE2_BASE + Self::STAGE_K_BYTES, Self::STAGE_VT_BYTES)?),
            _ => Err("decode stage slot out of range".into()),
        }
    }
    /// Staged `V^T` operand of page `page`, KV head `head` for decode stage slot `slot`.
    pub(super) fn decode_stage_vt(&self, slot: usize, head: usize, page: usize) -> Result<Span> {
        if head >= N_KV_HEADS as usize || page >= PF_PAGES {
            return Err("staged value page out of range".into());
        }
        let all = self.decode_stage_vt_all(slot)?;
        Ok(all.subspan((head * PF_PAGES + page) as u64 * Self::VT_PAGE_BYTES, Self::VT_PAGE_BYTES)?)
    }
    /// Staged origin `[64] i32` for decode stage slot `slot`.
    pub(super) fn decode_stage_org(&self, slot: usize) -> Result<Span> {
        match slot {
            0 => Ok(self.stage_org),
            1 => Ok(self.partials.subspan(Self::DECODE_STAGE2_BASE + Self::STAGE_K_BYTES + Self::STAGE_VT_BYTES, 256)?),
            _ => Err("decode stage slot out of range".into()),
        }
    }
    /// Running sums `[rows, PAGE_CHANNELS, N_KV_HEADS]` f32 of a decode full layer (inside `sums`).
    pub(super) fn decode_sums(&self, rows: u32) -> Result<Span> {
        let bytes = u64::from(N_KV_HEADS) * u64::from(Self::PAGE_CHANNELS) * u64::from(rows) * 4;
        Ok(self.sums.subspan(0, bytes)?)
    }
    /// Normalised F32 output `[HEAD_DIM, rows, N_KV_HEADS]` of a decode full layer (inside `out`).
    pub(super) fn decode_out(&self, rows: u32) -> Result<Span> {
        let bytes = u64::from(N_KV_HEADS) * u64::from(rows) * u64::from(HEAD_DIM) * 4;
        Ok(self.out.subspan(0, bytes)?)
    }
    /// Partial `[RING_CHANNELS x rows]` f32 of fused SWA layer `idx`, KV head `head`.
    pub(super) fn decode_swa_partial(&self, idx: usize, rows: u32, head: usize) -> Result<Span> {
        let unit_bytes = u64::from(Self::RING_CHANNELS) * u64::from(rows) * 4;
        Ok(self.swa_sums[idx].subspan(head as u64 * unit_bytes, unit_bytes)?)
    }
    /// Sums `[rows, RING_CHANNELS, N_KV_HEADS]` f32 of fused SWA layer `idx`.
    pub(super) fn decode_swa_sums(&self, idx: usize, rows: u32) -> Result<Span> {
        let bytes = u64::from(N_KV_HEADS) * u64::from(Self::RING_CHANNELS) * u64::from(rows) * 4;
        Ok(self.swa_sums[idx].subspan(0, bytes)?)
    }
    /// Normalised F32 output `[HEAD_DIM, rows, N_KV_HEADS]` of fused SWA layer `idx`.
    pub(super) fn decode_swa_out(&self, idx: usize, rows: u32) -> Result<Span> {
        let bytes = u64::from(N_KV_HEADS) * u64::from(rows) * u64::from(HEAD_DIM) * 4;
        Ok(self.swa_out[idx].subspan(0, bytes)?)
    }
}

/// FP8-143 A operands of the FP8 dense projections for one tile height `T`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Fp8Acts {
    pub(super) nrm_a: Span, // [HIDDEN, T] FP8: attention-input norm output (q/kv/gate input)
    pub(super) nrm_b: Span, // [HIDDEN, T] FP8: pre-feed-forward norm output (mlp gate/up input)
    pub(super) ao: Span,    // [Q_DIM, T] FP8: gated attention output (o_proj input)
    pub(super) act: Span,   // [INTER, T] FP8: SwiGLU output (down_proj input)
}

/// FP8 activation buffers (`--precision fp8` only).
#[derive(Clone, Copy, Debug)]
pub(super) struct Fp8Layout {
    pub(super) t1: Fp8Acts,
    pub(super) block: Fp8Acts,
    pub(super) prefill: Fp8Acts,
    /// Three `[Q_DIM, PREFILL_ROWS]` FP8 gated-output slots of the grouped SWA prefill (slot 0 = `prefill.ao`).
    pub(super) pf_ao_swa: [Span; 3],
}

impl Fp8Layout {
    /// FP8 gated-output rows of full-attention prefill sub-block `s` (`PF_SUB` rows).
    pub(super) fn pf_ao_sub(&self, s: usize) -> Result<Span> {
        let bytes = u64::from(Q_DIM) * u64::from(PF_SUB);
        Ok(self.prefill.ao.subspan(s as u64 * bytes, bytes)?)
    }
    /// FP8 gated-output rows of SWA prefill sub-block `s` in group slot `slot`.
    pub(super) fn pf_ao_swa_sub_slot(&self, slot: usize, s: usize) -> Result<Span> {
        let bytes = u64::from(Q_DIM) * u64::from(PF_SWA_SUB);
        Ok(self.pf_ao_swa[slot].subspan(s as u64 * bytes, bytes)?)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DraftLayerSpans {
    pub(super) in_norm: Span,
    pub(super) post_attn_norm: Span,
    pub(super) q_proj: Span,
    pub(super) k_proj: Span,
    pub(super) v_proj: Span,
    pub(super) o_proj: Span,
    pub(super) q_norm: Span,
    pub(super) k_norm: Span,
    pub(super) mlp_gate: Span,
    pub(super) mlp_up: Span,
    pub(super) mlp_down: Span,
    pub(super) attn_conv_base_in: Span,
    pub(super) attn_conv_base_out: Span,
    pub(super) mlp_conv_base_in: Span,
    pub(super) mlp_conv_base_out: Span,
    pub(super) attn_conv_proj: Span,
    pub(super) mlp_conv_proj: Span,
    pub(super) k_cache: Span,
    pub(super) v_cache: Span,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(super) struct DraftLayout {
    pub(super) present: bool,
    pub(super) fc: Span,
    pub(super) hidden_norm: Span,
    pub(super) final_norm: Span,
    pub(super) layers: Vec<DraftLayerSpans>,
    pub(super) ids: Span,
    pub(super) cursor: Span,
    pub(super) str_a: Span,
    pub(super) str_b: Span,
    pub(super) aux_a: Span,
    pub(super) aux_b: Span,
    pub(super) aux_c: Span,
    pub(super) aux_d: Span,
    pub(super) nrm: Span,
    pub(super) nrm2: Span,
    pub(super) coef_bf: Span,
    pub(super) coef_f32: Span,
    pub(super) coef_m_bf: Span,
    pub(super) coef_m_f32: Span,
    pub(super) q_buf: Span,
    pub(super) kv_k: Span,
    pub(super) kv_v: Span,
    pub(super) q_grouped: Span,
    pub(super) scores: Span,
    pub(super) probs: Span,
    pub(super) ao_grouped: Span,
    pub(super) scores_all: Vec<Span>,
    pub(super) ao_grouped_all: Vec<Span>,
    pub(super) ao_flat: Span,
    pub(super) o_buf: Span,
    pub(super) mlp_gate: Span,
    pub(super) mlp_up: Span,
    pub(super) mlp_act: Span,
    pub(super) mlp_down: Span,
    pub(super) final_hidden: Span,
    pub(super) ctx_fc: Span,
    pub(super) ctx_p1: Span,
    pub(super) ctx_p2: Span,
    pub(super) ctx_p3: Span,
    pub(super) ctx_p4: Span,
    pub(super) ctx_p5: Span,
    pub(super) ctx_s1: Span,
    pub(super) ctx_s2: Span,
    pub(super) ctx_s3: Span,
    pub(super) ctx_nrm: Span,
    pub(super) ctx_k: Span,
    pub(super) ctx_v: Span,
    pub(super) pf_ctx_fc: Span,
    pub(super) pf_ctx_p1: Span,
    pub(super) pf_ctx_p2: Span,
    pub(super) pf_ctx_p3: Span,
    pub(super) pf_ctx_p4: Span,
    pub(super) pf_ctx_p5: Span,
    pub(super) pf_ctx_s1: Span,
    pub(super) pf_ctx_s2: Span,
    pub(super) pf_ctx_s3: Span,
    pub(super) pf_ctx_nrm: Span,
    pub(super) pf_ctx_k: Span,
    pub(super) pf_ctx_v: Span,
    /// On-card DFlash2 candidate-selector weights and scratch (`engine::direct_select`).
    pub(super) select_w: SelectWeights,
    pub(super) select_sc: SelectScratch,
}

impl ScratchSpans {
    pub(super) fn residual(&self, idx: usize) -> Span {
        Kept::residual(&self.kept, idx, [self.res_a, self.res_b, self.res_c])
    }

    pub(super) fn layer_io(&self, layer: usize) -> (Span, Span, Span) {
        (
            self.residual(2 * layer),
            self.residual(2 * layer + 1),
            self.residual(2 * layer + 2),
        )
    }

    pub(super) fn final_residual(&self) -> Span {
        self.residual(2 * (N_LAYERS - 1) + 2)
    }
}

#[derive(Clone, Debug)]
pub(super) struct ModelLayout {
    pub(super) base: u64,
    pub(super) total_bytes: u64,
    pub(super) weight_bytes: u64,
    pub(super) kv_bytes: u64,
    pub(super) scratch_bytes: u64,
    pub(super) embed_tokens: Span,
    pub(super) lm_head: Span,
    pub(super) final_norm: Span,
    pub(super) rope_cos: Span,
    pub(super) rope_sin: Span,
    /// Pre-uploaded `[64] i32` constants `c * KV_CHUNK` for `c in 0..MAX_CHUNKS`.
    pub(super) chunk_starts: Vec<Span>,
    pub(super) layers: Vec<LayerSpans>,
    pub(super) scratch: ScratchSpans,
    pub(super) block: BlockScratch,
    pub(super) prefill: PrefillScratch,
    pub(super) pages: PagesScratch,
    pub(super) draft: DraftLayout,
    /// FP8 activation buffers; `Some` exactly when the dense weights are FP8.
    pub(super) fp8: Option<Fp8Layout>,
    pub(super) block_bytes: u64,
    pub(super) prefill_bytes: u64,
    pub(super) draft_bytes: u64,
    /// Bytes of the planes kept for the taps (zero without them).
    pub(super) kept_bytes: u64,
}

fn bf16_bytes(elems: u64) -> u64 {
    elems * 2
}

struct Allocator {
    ar: Arena,
    base: u64,
    used: u64,
}

impl Allocator {
    fn alloc(&mut self, bytes: u64) -> Result<Span> {
        let sp = self.ar.persistent(bytes, CACHE_LINE)?;
        self.used = self.used.max((sp.address() - self.base) + sp.bytes());
        Ok(sp)
    }

    fn sync_used(&mut self, spans: &[Span]) {
        for sp in spans {
            self.used = self.used.max((sp.address() - self.base) + sp.bytes());
        }
    }
}

impl ModelLayout {
    #[cfg(test)]
    pub(super) fn required_hbm_bytes() -> u64 {
        Self::required_hbm_bytes_draft(false)
    }

    #[cfg(test)]
    pub(super) fn required_hbm_bytes_draft(draft: bool) -> u64 {
        Self::required_hbm_bytes_mode(draft, false)
    }

    pub(super) fn required_hbm_bytes_mode(draft: bool, fp8: bool) -> u64 {
        Self::required_hbm_bytes_with(draft, fp8, None)
    }

    pub(super) fn required_hbm_bytes_with(draft: bool, fp8: bool, retain: Option<Retain>) -> u64 {
        let dummy = Self::build_with(0x1001_6000_8000_0000, 256 << 30, draft, fp8, retain).expect("dummy layout");
        dummy.total_bytes.next_multiple_of(4096)
    }

    #[cfg(test)]
    pub(super) fn build(base: u64, capacity: u64) -> Result<Self> {
        Self::build_draft(base, capacity, false)
    }

    #[cfg(test)]
    pub(super) fn build_draft(base: u64, capacity: u64, draft: bool) -> Result<Self> {
        Self::build_mode(base, capacity, draft, false)
    }

    #[cfg(test)]
    pub(super) fn build_mode(base: u64, capacity: u64, draft: bool, fp8: bool) -> Result<Self> {
        Self::build_with(base, capacity, draft, fp8, None)
    }

    /// `fp8`: the seven dense projections of every layer are FP8-143 (1 byte per weight) with a
    /// per-layer scale table, and the FP8 activation buffers are allocated.
    /// `retain`: also lay out the planes the taps read, after everything
    /// else, so every other span is where an untapped layout has it.
    pub(super) fn build_with(
        base: u64,
        capacity: u64,
        draft: bool,
        fp8: bool,
        retain: Option<Retain>,
    ) -> Result<Self> {
        let mut a = Allocator {
            ar: Arena::hbm(base, capacity)?,
            base,
            used: 0,
        };

        let h = u64::from(HIDDEN);
        let q = u64::from(Q_DIM);
        let kv = u64::from(KV_DIM);
        let inter = u64::from(INTER);
        let vpad = u64::from(VOCAB_PAD);
        let ctx = u64::from(MAX_CTX);
        let dh = u64::from(HEAD_DIM);
        let nkv = u64::from(N_KV_HEADS);

        // 1. Weights + RoPE tables + chunk_start constants
        let w_start = a.used;
        let embed_tokens = a.alloc(bf16_bytes(vpad * h))?;
        let lm_head = a.alloc(bf16_bytes(vpad * h))?;
        let final_norm = a.alloc(bf16_bytes(h))?;
        let rope_cos = a.alloc(bf16_bytes(ctx * dh))?;
        let rope_sin = a.alloc(bf16_bytes(ctx * dh))?;
        let mut chunk_starts = Vec::with_capacity(MAX_CHUNKS as usize);
        for _ in 0..MAX_CHUNKS {
            chunk_starts.push(a.alloc(256)?);
        }

        // TODO(rusty-bends-overhaul): dense weight span bytes = elems * (1 if fp8 else 2), and every
        // FP8 span is what Fp8Matrix(pitch = K bytes) reads for an [N, K] projection.
        let dense = |elems: u64| if fp8 { elems } else { bf16_bytes(elems) };
        let mut layer_w = Vec::with_capacity(N_LAYERS);
        for _ in 0..N_LAYERS {
            layer_w.push((
                a.alloc(bf16_bytes(h))?,
                a.alloc(bf16_bytes(h))?,
                a.alloc(bf16_bytes(h))?,
                a.alloc(bf16_bytes(h))?,
                a.alloc(dense(q * h))?,
                a.alloc(dense(2 * kv * h))?,
                a.alloc(dense(q * h))?,
                a.alloc(dense(h * q))?,
                a.alloc(dense(inter * h))?,
                a.alloc(dense(inter * h))?,
                a.alloc(dense(h * inter))?,
                if fp8 { Some(a.alloc(256)?) } else { None },
            ));
        }
        let weight_bytes = a.used - w_start;

        // 2. KV caches (39 sliding layers on SWA_RING=2560 + 13 full layers at MAX_CTX=1,048,576)
        let ring = u64::from(SWA_RING);
        let kv_start = a.used;
        let mut layers = Vec::with_capacity(N_LAYERS);
        // BF16 weights carry no scale table; the span then aliases the layer's input norm (never read).
        for (l, (
            in_norm,
            post_attn_norm,
            pre_ff_norm,
            post_ff_norm,
            q_proj,
            kv_proj,
            gate_proj,
            o_proj,
            mlp_gate,
            mlp_up,
            mlp_down,
            scale,
        )) in layer_w.into_iter().enumerate()
        {
            let kv_len = if is_full_layer(l) { ctx } else { ring };
            let k_cache = a.alloc(bf16_bytes(nkv * kv_len * dh))?;
            let v_cache = a.alloc(bf16_bytes(nkv * kv_len * dh))?;
            layers.push(LayerSpans {
                in_norm,
                post_attn_norm,
                pre_ff_norm,
                post_ff_norm,
                q_proj,
                kv_proj,
                gate_proj,
                o_proj,
                mlp_gate,
                mlp_up,
                mlp_down,
                scale: scale.unwrap_or(in_norm),
                k_cache,
                v_cache,
            });
        }
        let kv_bytes = a.used - kv_start;

        // 3. Single-token decode scratch
        let sc_start = a.used;
        let tok_id = a.alloc(4)?;
        let cursor = a.alloc(4)?;
        let res_a = a.alloc(bf16_bytes(h))?;
        let res_b = a.alloc(bf16_bytes(h))?;
        let res_c = a.alloc(bf16_bytes(h))?;
        let nrm_a = a.alloc(bf16_bytes(h))?;
        let nrm_b = a.alloc(bf16_bytes(h))?;
        let q_buf = a.alloc(bf16_bytes(q))?;
        let kv_buf = a.alloc(bf16_bytes(2 * kv))?;
        let gate_buf = a.alloc(bf16_bytes(q))?;
        let q_grouped = a.alloc(bf16_bytes(nkv * u64::from(DECODE_Q_ROWS) * dh))?;
        let ao_flat = a.alloc(bf16_bytes(q))?;
        let o_buf = a.alloc(bf16_bytes(h))?;
        let mlp_gate = a.alloc(bf16_bytes(inter))?;
        let mlp_up = a.alloc(bf16_bytes(inter))?;
        let mlp_act = a.alloc(bf16_bytes(inter))?;
        let mlp_down = a.alloc(bf16_bytes(h))?;
        let logits_raw = a.alloc(bf16_bytes(vpad))?;
        let logits_out = a.alloc(bf16_bytes(vpad))?;
        let scratch_bytes = a.used - sc_start;

        // 4. 16-row block scratch
        let r = u64::from(ROWS);
        let m256 = 16 * r;
        let b_tok_ids = a.alloc(4 * r)?;
        let b_cursor = a.alloc(4)?;
        let b_res_a = a.alloc(bf16_bytes(h * r))?;
        let b_res_b = a.alloc(bf16_bytes(h * r))?;
        let b_res_c = a.alloc(bf16_bytes(h * r))?;
        let b_nrm_a = a.alloc(bf16_bytes(h * r))?;
        let b_nrm_b = a.alloc(bf16_bytes(h * r))?;
        let b_q_buf = a.alloc(bf16_bytes(q * r))?;
        let b_kv_buf = a.alloc(bf16_bytes(2 * kv * r))?;
        let b_gate_buf = a.alloc(bf16_bytes(q * r))?;
        let b_q_grouped = a.alloc(bf16_bytes(nkv * u64::from(DECODE_Q_ROWS) * dh))?;
        let b_ao_flat = a.alloc(bf16_bytes(q * r))?;
        let b_o_buf = a.alloc(bf16_bytes(h * r))?;
        let b_mlp_gate = a.alloc(bf16_bytes(inter * r))?;
        let b_mlp_up = a.alloc(bf16_bytes(inter * r))?;
        let b_mlp_act = a.alloc(bf16_bytes(inter * r))?;
        let b_mlp_down = a.alloc(bf16_bytes(h * r))?;
        let b_logits_raw = a.alloc(bf16_bytes(vpad * r))?;
        let b_logits_out = a.alloc(bf16_bytes(vpad * r))?;
        let b_taps_cat = a.alloc(bf16_bytes(u64::from(DG_FC_IN) * r))?;
        let b_argmax_out = a.alloc(4 * r)?;

        // 5. DFlash2 drafter
        let dg = u64::from(super::DG_KV_HEADS);
        let dqd = u64::from(DG_Q_DIM);
        let dkvd = u64::from(DG_KV_DIM);
        let kp = u64::from(DG_KP);
        let m64 = 4 * r;
        let block_bytes = a.used - sc_start - scratch_bytes;

        // 4b. High-M (256-row) prefill scratch
        let pf_start = a.used;
        let pr = u64::from(PREFILL_ROWS);
        let pm = u64::from(PF_M_ATTN);
        let pf_tok_ids = a.alloc(4 * pr)?;
        let mut pf_cursors_v = Vec::with_capacity(PF_SUBS);
        for _ in 0..PF_SUBS {
            pf_cursors_v.push(a.alloc(4)?);
        }
        let pf_cursors: [Span; PF_SUBS] = pf_cursors_v.try_into().unwrap();
        let pf_res_a = a.alloc(bf16_bytes(h * pr))?;
        let pf_res_b = a.alloc(bf16_bytes(h * pr))?;
        let pf_res_c = a.alloc(bf16_bytes(h * pr))?;
        let pf_nrm_a = a.alloc(bf16_bytes(h * pr))?;
        let pf_nrm_b = a.alloc(bf16_bytes(h * pr))?;
        let pf_q_buf = a.alloc(bf16_bytes(q * pr))?;
        let pf_kv_buf = a.alloc(bf16_bytes(2 * kv * pr))?;
        let pf_gate_buf = a.alloc(bf16_bytes(q * pr))?;
        let pf_q_grouped = a.alloc(bf16_bytes(nkv * pm * dh * PF_SUBS as u64))?;
        let pf_ao_flat = a.alloc(bf16_bytes(q * pr))?;
        let pf_ao_flat_swa = [pf_ao_flat, a.alloc(bf16_bytes(q * pr))?, a.alloc(bf16_bytes(q * pr))?];
        let pages = {
            let units = u64::from(PF_UNITS);
            let sums_bytes = units * PagesScratch::PARTIAL_BYTES;
            let out_bytes = units * pm * dh * 4;
            let partials = a.alloc(PF_PAGES as u64 * sums_bytes)?;
            let mut three = |bytes: u64| -> Result<[Span; PF_SWA_FUSED]> { Ok([a.alloc(bytes)?, a.alloc(bytes)?, a.alloc(bytes)?]) };
            let swa_k = three(bf16_bytes(nkv * ring * dh))?;
            let swa_vt = three(nkv * PagesScratch::VT_RING_BYTES)?;
            let swa_org = three(256)?;
            let swa_sums = three(units * PagesScratch::RING_PARTIAL_BYTES)?;
            let swa_out = three(out_bytes)?;
            PagesScratch {
                identity: a.alloc(bf16_bytes(dh * dh))?,
                stage_k: a.alloc(bf16_bytes(nkv * u64::from(KV_CHUNK) * dh))?,
                stage_vt: a.alloc(nkv * PF_PAGES as u64 * PagesScratch::VT_PAGE_BYTES)?,
                stage_org: a.alloc(256)?,
                partials,
                sums: a.alloc(sums_bytes)?,
                out: a.alloc(out_bytes)?,
                swa_k,
                swa_vt,
                swa_org,
                swa_sums,
                swa_out,
                slots: [a.alloc(PagesScratch::PAGE_SLOT_BYTES)?, a.alloc(PagesScratch::PAGE_SLOT_BYTES)?],
            }
        };
        let pf_o_buf = a.alloc(bf16_bytes(h * pr))?;
        let pf_mlp_gate = a.alloc(bf16_bytes(inter * pr))?;
        let pf_mlp_up = a.alloc(bf16_bytes(inter * pr))?;
        let pf_mlp_act = a.alloc(bf16_bytes(inter * pr))?;
        let pf_mlp_down = a.alloc(bf16_bytes(h * pr))?;
        let pf_taps_cat = a.alloc(bf16_bytes(u64::from(DG_FC_IN) * pr))?;
        let fp8_layout = if fp8 {
            let mut acts = |t: u64| -> Result<Fp8Acts> {
                Ok(Fp8Acts {
                    nrm_a: a.alloc(h * t)?,
                    nrm_b: a.alloc(h * t)?,
                    ao: a.alloc(q * t)?,
                    act: a.alloc(inter * t)?,
                })
            };
            let t1 = acts(1)?;
            let block = acts(r)?;
            let prefill = acts(pr)?;
            let pf_ao_swa = [prefill.ao, a.alloc(q * pr)?, a.alloc(q * pr)?];
            Some(Fp8Layout { t1, block, prefill, pf_ao_swa })
        } else {
            None
        };
        let prefill_bytes = a.used - pf_start;

        let (draft_layout, draft_bytes) = if draft {
            let d_start = a.used;
            let d_fc = a.alloc(bf16_bytes(h * u64::from(DG_FC_IN)))?;
            let d_hidden_norm = a.alloc(bf16_bytes(h))?;
            let d_final_norm = a.alloc(bf16_bytes(h))?;
            let mut d_layers = Vec::with_capacity(DG_LAYERS);
            for _ in 0..DG_LAYERS {
                d_layers.push(DraftLayerSpans {
                    in_norm: a.alloc(bf16_bytes(h))?,
                    post_attn_norm: a.alloc(bf16_bytes(h))?,
                    q_proj: a.alloc(bf16_bytes(dqd * h))?,
                    k_proj: a.alloc(bf16_bytes(dkvd * h))?,
                    v_proj: a.alloc(bf16_bytes(dkvd * h))?,
                    o_proj: a.alloc(bf16_bytes(h * dqd))?,
                    q_norm: a.alloc(bf16_bytes(dh))?,
                    k_norm: a.alloc(bf16_bytes(dh))?,
                    mlp_gate: a.alloc(bf16_bytes(inter * h))?,
                    mlp_up: a.alloc(bf16_bytes(inter * h))?,
                    mlp_down: a.alloc(bf16_bytes(h * inter))?,
                    attn_conv_base_in: a.alloc(h * 2 * 4)?,
                    attn_conv_base_out: a.alloc(h * 2 * 4)?,
                    mlp_conv_base_in: a.alloc(h * 2 * 4)?,
                    mlp_conv_base_out: a.alloc(h * 2 * 4)?,
                    attn_conv_proj: a.alloc(bf16_bytes(kp * h))?,
                    mlp_conv_proj: a.alloc(bf16_bytes(kp * h))?,
                    k_cache: a.alloc(bf16_bytes(dg * ring * dh))?,
                    v_cache: a.alloc(bf16_bytes(dg * ring * dh))?,
                });
            }
            let dl = DraftLayout {
                present: true,
                fc: d_fc,
                hidden_norm: d_hidden_norm,
                final_norm: d_final_norm,
                layers: d_layers,
                ids: a.alloc(4 * r)?,
                cursor: a.alloc(4)?,
                str_a: a.alloc(bf16_bytes(h * r))?,
                str_b: a.alloc(bf16_bytes(h * r))?,
                aux_a: a.alloc(bf16_bytes(h * r))?,
                aux_b: a.alloc(bf16_bytes(h * r))?,
                aux_c: a.alloc(bf16_bytes(h * r))?,
                aux_d: a.alloc(bf16_bytes(h * r))?,
                nrm: a.alloc(bf16_bytes(h * r))?,
                nrm2: a.alloc(bf16_bytes(h * r))?,
                coef_bf: a.alloc(bf16_bytes(kp * r))?,
                coef_f32: a.alloc(kp * r * 4)?,
                coef_m_bf: a.alloc(bf16_bytes(kp * r))?,
                coef_m_f32: a.alloc(kp * r * 4)?,
                q_buf: a.alloc(bf16_bytes(dqd * r))?,
                kv_k: a.alloc(bf16_bytes(dkvd * r))?,
                kv_v: a.alloc(bf16_bytes(dkvd * r))?,
                q_grouped: a.alloc(bf16_bytes(dg * m64 * dh))?,
                scores: a.alloc(dg * m64 * ring * 4)?,
                probs: a.alloc(bf16_bytes(dg * m64 * ring))?,
                ao_grouped: a.alloc(bf16_bytes(dg * m64 * dh))?,
                scores_all: (0..DG_LAYERS).map(|_| a.alloc(dg * m64 * ring * 4)).collect::<Result<Vec<_>>>()?,
                ao_grouped_all: (0..DG_LAYERS).map(|_| a.alloc(bf16_bytes(dg * m64 * dh))).collect::<Result<Vec<_>>>()?,
                ao_flat: a.alloc(bf16_bytes(dqd * r))?,
                o_buf: a.alloc(bf16_bytes(h * r))?,
                mlp_gate: a.alloc(bf16_bytes(inter * r))?,
                mlp_up: a.alloc(bf16_bytes(inter * r))?,
                mlp_act: a.alloc(bf16_bytes(inter * r))?,
                mlp_down: a.alloc(bf16_bytes(h * r))?,
                final_hidden: a.alloc(bf16_bytes(h * r))?,
                ctx_fc: a.alloc(bf16_bytes(h * r))?,
                ctx_p1: a.alloc(bf16_bytes(h * r))?,
                ctx_p2: a.alloc(bf16_bytes(h * r))?,
                ctx_p3: a.alloc(bf16_bytes(h * r))?,
                ctx_p4: a.alloc(bf16_bytes(h * r))?,
                ctx_p5: a.alloc(bf16_bytes(h * r))?,
                ctx_s1: a.alloc(bf16_bytes(h * r))?,
                ctx_s2: a.alloc(bf16_bytes(h * r))?,
                ctx_s3: a.alloc(bf16_bytes(h * r))?,
                ctx_nrm: a.alloc(bf16_bytes(h * r))?,
                ctx_k: a.alloc(bf16_bytes(dkvd * r))?,
                ctx_v: a.alloc(bf16_bytes(dkvd * r))?,
                pf_ctx_fc: a.alloc(bf16_bytes(h * pr))?,
                pf_ctx_p1: a.alloc(bf16_bytes(h * pr))?,
                pf_ctx_p2: a.alloc(bf16_bytes(h * pr))?,
                pf_ctx_p3: a.alloc(bf16_bytes(h * pr))?,
                pf_ctx_p4: a.alloc(bf16_bytes(h * pr))?,
                pf_ctx_p5: a.alloc(bf16_bytes(h * pr))?,
                pf_ctx_s1: a.alloc(bf16_bytes(h * pr))?,
                pf_ctx_s2: a.alloc(bf16_bytes(h * pr))?,
                pf_ctx_s3: a.alloc(bf16_bytes(h * pr))?,
                pf_ctx_nrm: a.alloc(bf16_bytes(h * pr))?,
                pf_ctx_k: a.alloc(bf16_bytes(dkvd * pr))?,
                pf_ctx_v: a.alloc(bf16_bytes(dkvd * pr))?,
                select_w: {
                    let w = SelectWeights::alloc(&mut a.ar, DRAFT_SELECT_GEOM)?;
                    a.sync_used(&[w.hidden_proj_t, w.pred, w.succ]);
                    w
                },
                select_sc: {
                    let sc = SelectScratch::alloc(&mut a.ar, DRAFT_SELECT_GEOM)?;
                    a.sync_used(&sc.spans());
                    sc
                },
            };
            let used = a.used - d_start;
            (dl, used)
        } else {
            let zero = tok_id;
            let dl = DraftLayout {
                present: false,
                fc: zero,
                hidden_norm: zero,
                final_norm: zero,
                layers: Vec::new(),
                ids: zero,
                cursor: zero,
                str_a: zero,
                str_b: zero,
                aux_a: zero,
                aux_b: zero,
                aux_c: zero,
                aux_d: zero,
                nrm: zero,
                nrm2: zero,
                coef_bf: zero,
                coef_f32: zero,
                coef_m_bf: zero,
                coef_m_f32: zero,
                q_buf: zero,
                kv_k: zero,
                kv_v: zero,
                q_grouped: zero,
                scores: zero,
                probs: zero,
                ao_grouped: zero,
                scores_all: Vec::new(),
                ao_grouped_all: Vec::new(),
                ao_flat: zero,
                o_buf: zero,
                mlp_gate: zero,
                mlp_up: zero,
                mlp_act: zero,
                mlp_down: zero,
                final_hidden: zero,
                ctx_fc: zero,
                ctx_p1: zero,
                ctx_p2: zero,
                ctx_p3: zero,
                ctx_p4: zero,
                ctx_p5: zero,
                ctx_s1: zero,
                ctx_s2: zero,
                ctx_s3: zero,
                ctx_nrm: zero,
                ctx_k: zero,
                ctx_v: zero,
                pf_ctx_fc: zero,
                pf_ctx_p1: zero,
                pf_ctx_p2: zero,
                pf_ctx_p3: zero,
                pf_ctx_p4: zero,
                pf_ctx_p5: zero,
                pf_ctx_s1: zero,
                pf_ctx_s2: zero,
                pf_ctx_s3: zero,
                pf_ctx_nrm: zero,
                pf_ctx_k: zero,
                pf_ctx_v: zero,
                select_w: SelectWeights { hidden_proj_t: zero, pred: zero, succ: zero },
                select_sc: SelectScratch {
                    pv: zero,
                    pi: zero,
                    cand: zero,
                    unary: zero,
                    hproj: zero,
                    scores: zero,
                    drafts: zero,
                    alts: zero,
                    alts2: zero,
                },
            };
            (dl, 0)
        };

        // 6. Planes kept for the taps. A one-row step writes row 0 of the
        // block program's plane: the two programs never run together, and
        // each writes a row before any node reads it.
        // TODO(rusty-bends-overhaul): kept planes are disjoint from every
        // other span, and a query block is kept only for a full-attention layer.
        let kept_start = a.used;
        let (kept_t1, kept_block) = match retain {
            None => (None, None),
            Some(retain) => {
                if retain.query.is_some_and(|l| l >= N_LAYERS || !is_full_layer(l)) {
                    return Err("a query block is kept only for a full-attention layer".into());
                }
                let mut rows = [res_a; N_LAYERS];
                let mut row0 = [res_a; N_LAYERS];
                for (plane, first) in rows.iter_mut().zip(&mut row0) {
                    *plane = a.alloc(bf16_bytes(h * r))?;
                    *first = plane.subspan(0, bf16_bytes(h))?;
                }
                let query = retain
                    .query
                    .map(|l| -> Result<_> {
                        Ok((
                            (l, a.alloc(bf16_bytes(nkv * 16 * dh))?),
                            (l, a.alloc(bf16_bytes(nkv * m256 * dh))?),
                        ))
                    })
                    .transpose()?;
                (
                    Some(Kept { outputs: row0, query: query.map(|q| q.0) }),
                    Some(Kept { outputs: rows, query: query.map(|q| q.1) }),
                )
            }
        };
        let kept_bytes = a.used - kept_start;

        let total_bytes = a.used.next_multiple_of(4096);
        Ok(Self {
            base,
            total_bytes,
            weight_bytes,
            kv_bytes,
            scratch_bytes,
            embed_tokens,
            lm_head,
            final_norm,
            rope_cos,
            rope_sin,
            chunk_starts,
            layers,
            scratch: ScratchSpans {
                tok_id,
                cursor,
                res_a,
                res_b,
                res_c,
                nrm_a,
                nrm_b,
                q_buf,
                kv_buf,
                gate_buf,
                q_grouped,
                ao_flat,
                o_buf,
                mlp_gate,
                mlp_up,
                mlp_act,
                mlp_down,
                logits_raw,
                logits_out,
                kept: kept_t1,
            },
            block: BlockScratch {
                tok_ids: b_tok_ids,
                cursor: b_cursor,
                res_a: b_res_a,
                res_b: b_res_b,
                res_c: b_res_c,
                nrm_a: b_nrm_a,
                nrm_b: b_nrm_b,
                q_buf: b_q_buf,
                kv_buf: b_kv_buf,
                gate_buf: b_gate_buf,
                q_grouped: b_q_grouped,
                ao_flat: b_ao_flat,
                o_buf: b_o_buf,
                mlp_gate: b_mlp_gate,
                mlp_up: b_mlp_up,
                mlp_act: b_mlp_act,
                mlp_down: b_mlp_down,
                logits_raw: b_logits_raw,
                logits_out: b_logits_out,
                taps_cat: b_taps_cat,
                argmax_out: b_argmax_out,
                kept: kept_block,
            },
            prefill: PrefillScratch {
                tok_ids: pf_tok_ids,
                cursors: pf_cursors,
                res_a: pf_res_a,
                res_b: pf_res_b,
                res_c: pf_res_c,
                nrm_a: pf_nrm_a,
                nrm_b: pf_nrm_b,
                q_buf: pf_q_buf,
                kv_buf: pf_kv_buf,
                gate_buf: pf_gate_buf,
                q_grouped: pf_q_grouped,
                ao_flat_swa: pf_ao_flat_swa,
                ao_flat: pf_ao_flat,
                o_buf: pf_o_buf,
                mlp_gate: pf_mlp_gate,
                mlp_up: pf_mlp_up,
                mlp_act: pf_mlp_act,
                mlp_down: pf_mlp_down,
                taps_cat: pf_taps_cat,
            },
            pages,
            draft: draft_layout,
            fp8: fp8_layout,
            block_bytes,
            prefill_bytes,
            draft_bytes,
            kept_bytes,
        })
    }

    pub(super) fn offset(&self, span: Span) -> u64 {
        span.address() - self.base
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_52_layer_layout_fits_comfortably_in_96gb_hbm() {
        let bytes = ModelLayout::required_hbm_bytes();
        let l = ModelLayout::build(0x1001_6000_8000_0000, bytes).unwrap();
        assert_eq!(l.layers.len(), 52);
        assert!(l.total_bytes < 72 * (1u64 << 30), "got {}", l.total_bytes);
        assert!(l.weight_bytes > 50 * (1u64 << 30));
        assert!(
            l.kv_bytes > 13 * (1u64 << 30) && l.kv_bytes < 14 * (1u64 << 30),
            "got {}",
            l.kv_bytes
        );
        assert!(!l.draft.present && l.draft_bytes == 0);
    }

    #[test]
    fn fp8_layout_halves_the_dense_projections_and_adds_fp8_operands() {
        let base = 0x1001_6000_8000_0000;
        let bf = ModelLayout::build(base, ModelLayout::required_hbm_bytes()).unwrap();
        let bytes = ModelLayout::required_hbm_bytes_mode(false, true);
        let l = ModelLayout::build_mode(base, bytes, false, true).unwrap();
        let f = l.fp8.expect("fp8 buffers");
        assert!(bf.fp8.is_none());
        let (h, q, kv, i) = (u64::from(HIDDEN), u64::from(Q_DIM), u64::from(KV_DIM), u64::from(INTER));
        let dense = 2 * q * h + 2 * kv * h + h * q + 3 * i * h;
        for (lb, lf) in bf.layers.iter().zip(&l.layers) {
            assert_eq!(lf.q_proj.bytes(), q * h);
            assert_eq!(lf.kv_proj.bytes(), 2 * kv * h);
            assert_eq!(lf.mlp_down.bytes(), h * i);
            assert_eq!(lb.mlp_down.bytes(), 2 * h * i);
            assert_eq!(lf.scale.bytes(), 256);
            assert_eq!(lf.k_cache.bytes(), lb.k_cache.bytes());
        }
        // every layer's dense projections shrink by exactly half
        assert_eq!(bf.weight_bytes - l.weight_bytes, N_LAYERS as u64 * dense - N_LAYERS as u64 * 256);
        assert!(l.weight_bytes < 31 * (1u64 << 30), "got {}", l.weight_bytes);
        assert_eq!(l.kv_bytes, bf.kv_bytes);
        assert_eq!(f.t1.act.bytes(), i);
        assert_eq!(f.block.nrm_a.bytes(), h * u64::from(ROWS));
        assert_eq!(f.prefill.ao.bytes(), q * u64::from(PREFILL_ROWS));
        assert_eq!(f.pf_ao_swa[0], f.prefill.ao);
        assert_eq!(f.pf_ao_sub(PF_SUBS - 1).unwrap().bytes(), q * u64::from(PF_SUB));
        assert!(f.pf_ao_swa_sub_slot(2, 7).is_ok());
        assert!(l.total_bytes + (23u64 << 30) < bf.total_bytes);
    }

    #[test]
    fn draft_layout_adds_drafter_weights_kv_and_scratch() {
        let bytes = ModelLayout::required_hbm_bytes_draft(true);
        let l = ModelLayout::build_draft(0x1001_6000_8000_0000, bytes, true).unwrap();
        assert!(l.draft.present);
        assert_eq!(l.draft.layers.len(), DG_LAYERS);
        assert!(l.draft_bytes > 4 * (1u64 << 30), "got {}", l.draft_bytes);
        assert!(l.total_bytes < 78 * (1u64 << 30), "got {}", l.total_bytes);
    }

    #[test]
    fn decode_quad_partials_and_secondary_stage_are_aligned_and_disjoint() {
        let bytes = ModelLayout::required_hbm_bytes();
        let l = ModelLayout::build(0x1001_6000_8000_0000, bytes).unwrap();
        let pg = &l.pages;
        for rows in [T1_LIVE_ROWS, BLOCK_LIVE_ROWS] {
            let parts16 = pg.decode_parts(rows, 16).unwrap();
            let k1 = pg.decode_stage_k(1).unwrap();
            let vt1 = pg.decode_stage_vt_all(1).unwrap();
            let org1 = pg.decode_stage_org(1).unwrap();
            let spans = [parts16, k1, vt1, org1];
            for s in spans {
                assert_eq!(s.address() % 128, 0, "unaligned span {:?}", s);
                assert!(pg.partials.contains(s), "span {:?} outside partials", s);
            }
            for i in 0..spans.len() {
                for j in (i + 1)..spans.len() {
                    assert!(!spans[i].overlaps(spans[j]), "overlapping quad decode spans {i} and {j}");
                }
            }
            assert!(!pg.decode_stage_k(0).unwrap().overlaps(k1));
            assert!(!pg.decode_stage_vt_all(0).unwrap().overlaps(vt1));
            assert!(!pg.decode_stage_org(0).unwrap().overlaps(org1));
            let last = pg.decode_partial(rows, 15, N_KV_HEADS as usize - 1).unwrap();
            assert!(parts16.contains(last));
            assert_eq!(last.address() + last.bytes(), parts16.address() + parts16.bytes());
        }
    }
}
