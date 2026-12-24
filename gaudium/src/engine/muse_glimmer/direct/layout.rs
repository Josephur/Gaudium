//! Deterministic HBM layout for Muse Glimmer 1.5 30B Direct-SCAL (BF16 or FP8 dense weights, 1 lane,
//! up to 1,048,576 context).
use super::{
    is_full_layer, Result, DG_FC_IN, DG_KP, DG_KV_DIM, DG_LAYERS, DG_Q_DIM, HEAD_DIM, HIDDEN,
    INTER, KV_CHUNK, KV_DIM, MAX_CHUNKS, MAX_CTX, N_KV_HEADS, N_LAYERS, PF_M_ATTN, PF_SUB,
    PF_SUBS, PF_SWA_SUB, PREFILL_ROWS, Q_DIM, ROWS,
    SWA_RING, VOCAB, VOCAB_PAD,
};
use crate::engine::direct_select::{SelectGeometry, SelectScratch, SelectWeights, DEFAULT_CHUNKS};
use crate::engine::insight::direct::Blocks;
use g2cf_exec::arena::{Arena, Span, CACHE_LINE};

/// Active query rows per KV head for queries-as-rows paged decode (zero dead padding):
/// 16 for `T = 1` (16 GQA query heads per KV head), 256 for `T = 16` (`16 * 16` query rows).
pub(super) const T1_Q_ROWS: u32 = 16;
pub(super) const BLOCK_Q_ROWS: u32 = 16 * ROWS;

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
    /// SWA layers: `k_cache` = `[128, SWA_RING, 2]` BF16, `v_cache` = `[256, SWA_RING]` paired-KV.
    /// Full layers: `k_cache` = `[128, 16384, 2, kv_chunks]` BF16, `v_cache` = `[256, 4096, kv_chunks * 4]` paired-KV.
    /// The values are BF16, or FP8 with [`ModelLayout::values8`].
    pub(super) k_cache: Span,
    pub(super) v_cache: Span,
}

/// How the keys of a full layer lie in every run of positions, and the queries of a step: each head has
/// a block of its own ([`LayerSpans::k_page`]).
pub(super) const ATTENTION_BLOCKS: [Blocks; 2] = {
    let row = HEAD_DIM as u64 * 2;
    [Blocks { count: N_KV_HEADS as u64, row }, Blocks { count: Q_DIM as u64 / HEAD_DIM as u64, row }]
};

impl LayerSpans {
    /// Bytes of the V of as many tokens as have `k` bytes of K (BF16 values take as many, FP8 values half).
    // TODO(rusty-bends-overhaul): K and V hold the same number of elements, so the ratio is exact.
    fn v_bytes(&self, k: u64) -> u64 {
        k * self.v_cache.bytes() / self.k_cache.bytes()
    }

    /// Contiguous `[128, 16384, 2]` BF16 subspan for global K chunk `c` (`0..kv_chunks`).
    pub(super) fn k_chunk(&self, c: usize) -> Result<Span> {
        let chunk_bytes = bf16_bytes(u64::from(N_KV_HEADS) * u64::from(KV_CHUNK) * u64::from(HEAD_DIM));
        Ok(self.k_cache.subspan(c as u64 * chunk_bytes, chunk_bytes)?)
    }

    /// Contiguous `[128, 4096]` BF16 subspan for global K page `(c, head, page)`.
    pub(super) fn k_page(&self, c: usize, head: usize, page: usize) -> Result<Span> {
        let head_bytes = bf16_bytes(u64::from(KV_CHUNK) * u64::from(HEAD_DIM));
        let page_bytes = bf16_bytes(u64::from(PF_PAGE) * u64::from(HEAD_DIM));
        Ok(self.k_chunk(c)?.subspan(head as u64 * head_bytes + page as u64 * page_bytes, page_bytes)?)
    }

    /// Contiguous `[128, SWA_RING]` BF16 subspan for SWA K head `head` (`0..2`).
    pub(super) fn k_swa_head(&self, head: usize) -> Result<Span> {
        let head_bytes = bf16_bytes(u64::from(SWA_RING) * u64::from(HEAD_DIM));
        Ok(self.k_cache.subspan(head as u64 * head_bytes, head_bytes)?)
    }

    /// Contiguous `[256, 4096, 4]` subspan for global paired-KV V chunk `c` (`0..kv_chunks`).
    pub(super) fn v_chunk(&self, c: usize) -> Result<Span> {
        let chunk_bytes = self.v_bytes(bf16_bytes(u64::from(N_KV_HEADS) * u64::from(KV_CHUNK) * u64::from(HEAD_DIM)));
        Ok(self.v_cache.subspan(c as u64 * chunk_bytes, chunk_bytes)?)
    }

    /// Contiguous `[256, 4096]` subspan for global paired-KV V page `(c, page)`.
    pub(super) fn v_page(&self, c: usize, page: usize) -> Result<Span> {
        let page_bytes = self.v_bytes(bf16_bytes(u64::from(PF_PAGE) * u64::from(2 * HEAD_DIM)));
        Ok(self.v_chunk(c)?.subspan(page as u64 * page_bytes, page_bytes)?)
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
    pub(super) q_grouped: Span,   // [128, 16, 2] BF16 (zero padding)
    pub(super) ao_flat: Span,     // [4096] BF16
    pub(super) o_buf: Span,       // [6656] BF16
    pub(super) mlp_gate: Span,    // [19968] BF16
    pub(super) mlp_up: Span,      // [19968] BF16
    pub(super) mlp_act: Span,     // [19968] BF16
    pub(super) mlp_down: Span,    // [6656] BF16
    pub(super) logits_raw: Span,  // [202240] BF16
    pub(super) logits_out: Span,  // [202240] BF16
    pub(super) kept: Option<Kept>,
    /// Optional `(trigger_layer, raw_out, steer_out)` for `--steer`.
    pub(super) steer: Option<(usize, Span, Span)>,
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
    pub(super) q_grouped: Span,   // [128, 256, 2] BF16 (zero padding)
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
    /// Optional `(trigger_layer, raw_out, steer_out)` for `--steer`.
    pub(super) steer: Option<(usize, Span, Span)>,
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
    /// The planes `retain` asks for, each of the bytes `take` is given: the output rows of a layer take
    /// `rows`, its query block `queries`.
    // TODO(rusty-bends-overhaul): kept planes are disjoint from every other span, and a query block is
    // kept only for a full-attention layer.
    pub(super) fn take(retain: Retain, [rows, queries]: [u64; 2], mut take: impl FnMut(u64) -> Result<Span>) -> Result<Self> {
        if retain.query.is_some_and(|l| l >= N_LAYERS || !is_full_layer(l)) {
            return Err("a query block is kept only for a full-attention layer".into());
        }
        let mut outputs = [take(rows)?; N_LAYERS];
        for plane in &mut outputs[1..] {
            *plane = take(rows)?;
        }
        let query = retain.query.map(|l| Ok::<_, Box<dyn std::error::Error>>((l, take(queries)?))).transpose()?;
        Ok(Self { outputs, query })
    }

    // TODO(rusty-bends-overhaul): residual index 2l+2 is layer l's output and
    // layer l+1's input, and no other index maps to a kept plane.
    pub(super) fn residual(kept: &Option<Self>, idx: usize, rotating: [Span; 3]) -> Span {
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
        let inp = match self.steer {
            Some((sl, _, out)) if sl + 1 == layer => out,
            _ => self.residual(2 * layer),
        };
        let out = match self.steer {
            Some((sl, raw, _)) if sl == layer => raw,
            _ => self.residual(2 * layer + 2),
        };
        (inp, self.residual(2 * layer + 1), out)
    }

    pub(super) fn final_residual(&self) -> Span {
        match self.steer {
            Some((sl, _, out)) if sl + 1 == N_LAYERS => out,
            _ => self.residual(2 * (N_LAYERS - 1) + 2),
        }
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
    /// Optional `(trigger_layer, steer_out)` for `--steer`.
    pub(super) steer: Option<(usize, Span)>,
}

impl PrefillScratch {
    pub(super) fn residual(&self, idx: usize) -> Span {
        [self.res_a, self.res_b, self.res_c][idx % 3]
    }
    pub(super) fn layer_io(&self, layer: usize) -> (Span, Span, Span) {
        let inp = match self.steer {
            Some((sl, out)) if sl + 1 == layer => out,
            _ => self.residual(2 * layer),
        };
        (inp, self.residual(2 * layer + 1), self.residual(2 * layer + 2))
    }
    pub(super) fn final_residual(&self) -> Span {
        match self.steer {
            Some((sl, out)) if sl + 1 == N_LAYERS => out,
            _ => self.residual(2 * (N_LAYERS - 1) + 2),
        }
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

/// Chunks fused into one pipelined decode quad DAG (`decode_ao_part` / `decode_stats` slots).
pub(super) const DECODE_QUAD_SLOTS: usize = 4;

/// Scratch of queries-as-rows paged attention (`engine::direct_pages::row_pipe`) for both
/// decode (`T=1`, `T=16`) and 512-row prefill. Ping-pong score/prob/decode-partial slots are
/// allocated in HBM by default and repointed into device SRAM at session open.
// TODO(rusty-bends-overhaul): every span below is exactly the extent its accessor's
// dimensions name, 128-byte aligned, and disjoint from every other span of the layout.
#[derive(Clone, Copy, Debug)]
pub(super) struct PagesScratch {
    /// Device-written group cursor lines `[32, MAX_CHUNKS]` I32 (`cur - c * KV_CHUNK` at word 0).
    pub(super) group_cursors: Span,
    /// Single 128-byte staged cursor line for eDMA-staged fallback (`c >= INPLACE_CHUNKS` or partial prefill tail).
    pub(super) stage_cursor: Span,
    /// Staged chunk K `[128, KV_CHUNK, 2]` BF16 for eDMA-staged fallback.
    pub(super) stage_k: Span,
    /// Staged chunk paired V `[256, PF_PAGE, PF_PAGES]` BF16 for eDMA-staged fallback.
    pub(super) stage_v: Span,
    /// Decode ping-pong BF16 scores `[256 x 4096]` each (SRAM `[0..4 MiB)`).
    pub(super) decode_scores: [Span; PF_SLOTS],
    /// Decode ping-pong BF16 probabilities `[256 x 4096]` each (SRAM `[4..8 MiB)`).
    pub(super) decode_probs: [Span; PF_SLOTS],
    /// Decode single-assignment chunk PV256 partials `[256, 256, 8]` F32 x 4 (SRAM `[8..16 MiB)`).
    pub(super) decode_ao_part: [Span; DECODE_QUAD_SLOTS],
    /// Decode single-assignment chunk softmax stats `[64, 2, 256, 8]` F32 x 4 (SRAM `[16..20 MiB)`).
    pub(super) decode_stats: [Span; DECODE_QUAD_SLOTS],
    /// Decode single-assignment fused SWA PV256 partials `[256, 256, 2]` F32 x 3 (SRAM `[20..21.5 MiB)`).
    pub(super) decode_swa_part: [Span; PF_SWA_FUSED],
    /// Decode single-assignment fused SWA softmax stats `[64, 2, 256, 2]` F32 x 3 (SRAM `[21.5..22.25 MiB)`).
    pub(super) decode_swa_stats: [Span; PF_SWA_FUSED],
    /// Decode full-layer running unnormalised accumulator `[128, 256, 2]` F32 (HBM).
    pub(super) decode_ao_acc: Span,
    /// Decode full-layer running stats accumulator `[64, 2, 256, 2]` F32 (HBM).
    pub(super) decode_stats_acc: Span,
    /// Decode full-layer normalised output `[128, 256, 2]` F32 (HBM).
    pub(super) decode_out: Span,
    /// Decode fused SWA normalised outputs `[128, 256, 2]` F32 each (HBM).
    pub(super) decode_swa_out: [Span; PF_SWA_FUSED],
    /// Prefill full-layer ping-pong BF16 scores `[1024 x 4096]` each (SRAM `[0..16 MiB)`).
    pub(super) pf_scores: [Span; PF_SLOTS],
    /// Prefill full-layer ping-pong BF16 probabilities `[1024 x 4096]` each (SRAM `[16..32 MiB)`).
    pub(super) pf_probs: [Span; PF_SLOTS],
    /// Prefill SWA ping-pong BF16 scores `[1024 x 2560]` each (SRAM `[22.25..32.25 MiB)` in FP8, HBM in BF16).
    pub(super) pf_swa_scores: [Span; PF_SLOTS],
    /// Prefill SWA ping-pong BF16 probabilities `[1024 x 2560]` each (SRAM `[32.25..42.25 MiB)` in FP8, HBM in BF16).
    pub(super) pf_swa_probs: [Span; PF_SLOTS],
    /// Prefill full-layer chunk PV256 partials `[256, 1024, 16 * 4]` F32 (64 MiB HBM).
    pub(super) pf_ao_part: Span,
    /// Prefill full-layer chunk softmax stats `[64, 2, 1024, 16 * 4]` F32 (32 MiB HBM).
    pub(super) pf_stats: Span,
    /// Prefill full-layer running unnormalised accumulator `[128, 1024, 16]` F32 (8 MiB HBM).
    pub(super) pf_ao_acc: Span,
    /// Prefill full-layer running stats accumulator `[64, 2, 1024, 16]` F32 (8 MiB HBM).
    pub(super) pf_stats_acc: Span,
    /// Prefill full-layer normalised output `[128, 1024, 16]` F32 (8 MiB HBM).
    pub(super) pf_out: Span,
    /// Prefill single-assignment fused SWA PV256 partials `[256, 1024, 16]` F32 x 3 (48 MiB HBM).
    pub(super) pf_swa_part: [Span; PF_SWA_FUSED],
    /// Prefill single-assignment fused SWA softmax stats `[64, 2, 1024, 16]` F32 x 3 (24 MiB HBM).
    pub(super) pf_swa_stats: [Span; PF_SWA_FUSED],
    /// Prefill fused SWA normalised outputs `[128, 1024, 16]` F32 each (HBM).
    pub(super) pf_swa_out: [Span; PF_SWA_FUSED],
    /// Paired-prefill Tile B SWA partials/stats/output (one layer per paired program).
    pub(super) pf_swa_part_b: Span,
    pub(super) pf_swa_stats_b: Span,
    pub(super) pf_swa_out_b: Span,
}

impl PagesScratch {
    pub(super) const DECODE_SLOT_BYTES: u64 = BLOCK_Q_ROWS as u64 * PF_PAGE as u64 * 2;
    pub(super) const PF_SLOT_BYTES: u64 = PF_M_ATTN as u64 * PF_PAGE as u64 * 2;
    pub(super) const PF_SWA_SLOT_BYTES: u64 = PF_M_ATTN as u64 * SWA_RING as u64 * 2;

    /// View of the leading `kv_chunks` cursor cache lines (`[32, kv_chunks]` I32).
    pub(super) fn group_cursors_view(&self, kv_chunks: u32) -> Result<Span> {
        Ok(self.group_cursors.subspan(0, u64::from(kv_chunks) * CACHE_LINE)?)
    }

    /// 128-byte cache line for chunk `c` (`0..MAX_CHUNKS`).
    pub(super) fn group_cursor_line(&self, c: usize) -> Result<Span> {
        Ok(self.group_cursors.subspan(c as u64 * CACHE_LINE, CACHE_LINE)?)
    }

    /// Scalar `[1]` I32 view of chunk `c`'s relative cursor (`cur - c * KV_CHUNK`).
    pub(super) fn group_cursor(&self, c: usize) -> Result<Span> {
        Ok(self.group_cursors.subspan(c as u64 * CACHE_LINE, 4)?)
    }

    /// Scalar `[1]` I32 view of the staged cursor line.
    pub(super) fn stage_cursor_scalar(&self) -> Result<Span> {
        Ok(self.stage_cursor.subspan(0, 4)?)
    }

    /// Staged K page `[128, 4096]` BF16 for `(head, page)`.
    pub(super) fn stage_k_page(&self, head: usize, page: usize) -> Result<Span> {
        let head_bytes = bf16_bytes(u64::from(KV_CHUNK) * u64::from(HEAD_DIM));
        let page_bytes = bf16_bytes(u64::from(PF_PAGE) * u64::from(HEAD_DIM));
        Ok(self.stage_k.subspan(head as u64 * head_bytes + page as u64 * page_bytes, page_bytes)?)
    }

    /// Staged paired-V page `[256, 4096]` for `page`.
    pub(super) fn stage_v_page(&self, page: usize) -> Result<Span> {
        let page_bytes = self.stage_v.bytes() / u64::from(KV_CHUNK / PF_PAGE);
        Ok(self.stage_v.subspan(page as u64 * page_bytes, page_bytes)?)
    }

    /// Decode PV256 partial `[256, rows]` F32 for `(slot, page, head)`.
    pub(super) fn decode_part_unit(&self, slot: usize, rows: u32, page: usize, head: usize) -> Result<Span> {
        let unit_bytes = u64::from(rows) * 256 * 4;
        let idx = page as u64 * u64::from(N_KV_HEADS) + head as u64;
        Ok(self.decode_ao_part[slot].subspan(idx * unit_bytes, unit_bytes)?)
    }

    /// Decode PV256 partials `[256, rows, pages * 2]` F32 for `combine_vp_acc`.
    pub(super) fn decode_part_view(&self, slot: usize, rows: u32, pages: usize) -> Result<Span> {
        let bytes = pages as u64 * u64::from(N_KV_HEADS) * u64::from(rows) * 256 * 4;
        Ok(self.decode_ao_part[slot].subspan(0, bytes)?)
    }

    /// Decode softmax stats `[64, 2, rows]` F32 for `(slot, page, head)`.
    pub(super) fn decode_stats_unit(&self, slot: usize, rows: u32, page: usize, head: usize) -> Result<Span> {
        let unit_bytes = u64::from(rows) * 128 * 4;
        let idx = page as u64 * u64::from(N_KV_HEADS) + head as u64;
        Ok(self.decode_stats[slot].subspan(idx * unit_bytes, unit_bytes)?)
    }

    /// Decode softmax stats `[64, 2, rows, pages * 2]` F32 for `combine_vp_acc`.
    pub(super) fn decode_stats_view(&self, slot: usize, rows: u32, pages: usize) -> Result<Span> {
        let bytes = pages as u64 * u64::from(N_KV_HEADS) * u64::from(rows) * 128 * 4;
        Ok(self.decode_stats[slot].subspan(0, bytes)?)
    }

    /// Decode SWA PV256 partial `[256, rows]` F32 for fused layer `idx`, KV head `head`.
    pub(super) fn decode_swa_part_unit(&self, idx: usize, rows: u32, head: usize) -> Result<Span> {
        let unit_bytes = u64::from(rows) * 256 * 4;
        Ok(self.decode_swa_part[idx].subspan(head as u64 * unit_bytes, unit_bytes)?)
    }

    /// Decode SWA PV256 partials `[256, rows, 2]` F32 for fused layer `idx` `combine_vp`.
    pub(super) fn decode_swa_part_view(&self, idx: usize, rows: u32) -> Result<Span> {
        Ok(self.decode_swa_part[idx].subspan(0, u64::from(N_KV_HEADS) * u64::from(rows) * 256 * 4)?)
    }

    /// Decode SWA softmax stats `[64, 2, rows]` F32 for fused layer `idx`, KV head `head`.
    pub(super) fn decode_swa_stats_unit(&self, idx: usize, rows: u32, head: usize) -> Result<Span> {
        let unit_bytes = u64::from(rows) * 128 * 4;
        Ok(self.decode_swa_stats[idx].subspan(head as u64 * unit_bytes, unit_bytes)?)
    }

    /// Decode SWA softmax stats `[64, 2, rows, 2]` F32 for fused layer `idx` `combine_vp`.
    pub(super) fn decode_swa_stats_view(&self, idx: usize, rows: u32) -> Result<Span> {
        Ok(self.decode_swa_stats[idx].subspan(0, u64::from(N_KV_HEADS) * u64::from(rows) * 128 * 4)?)
    }

    /// Running accumulator `[128, rows, 2]` F32 for decode full attention.
    pub(super) fn decode_ao_acc_view(&self, rows: u32) -> Result<Span> {
        Ok(self.decode_ao_acc.subspan(0, u64::from(N_KV_HEADS) * u64::from(rows) * u64::from(HEAD_DIM) * 4)?)
    }

    /// Running stats accumulator `[64, 2, rows, 2]` F32 for decode full attention.
    pub(super) fn decode_stats_acc_view(&self, rows: u32) -> Result<Span> {
        Ok(self.decode_stats_acc.subspan(0, u64::from(N_KV_HEADS) * u64::from(rows) * 128 * 4)?)
    }

    /// Normalised F32 output `[128, rows, 2]` of decode full attention.
    pub(super) fn decode_out_view(&self, rows: u32) -> Result<Span> {
        Ok(self.decode_out.subspan(0, u64::from(N_KV_HEADS) * u64::from(rows) * u64::from(HEAD_DIM) * 4)?)
    }

    /// Normalised F32 output `[128, rows, 2]` of fused decode SWA layer `idx`.
    pub(super) fn decode_swa_out_view(&self, idx: usize, rows: u32) -> Result<Span> {
        Ok(self.decode_swa_out[idx].subspan(0, u64::from(N_KV_HEADS) * u64::from(rows) * u64::from(HEAD_DIM) * 4)?)
    }

    /// Prefill PV256 partial `[256, 1024]` F32 for `(page, unit)`.
    pub(super) fn pf_part_unit(&self, page: usize, unit: u32) -> Result<Span> {
        let unit_bytes = u64::from(PF_M_ATTN) * 256 * 4;
        let idx = page as u64 * u64::from(PF_UNITS) + u64::from(unit);
        Ok(self.pf_ao_part.subspan(idx * unit_bytes, unit_bytes)?)
    }

    /// Prefill PV256 partials `[256, 1024, 16 * pages]` F32 for `combine_vp_acc`.
    pub(super) fn pf_part_view(&self, pages: usize) -> Result<Span> {
        Ok(self.pf_ao_part.subspan(0, pages as u64 * u64::from(PF_UNITS) * u64::from(PF_M_ATTN) * 256 * 4)?)
    }

    /// Prefill softmax stats `[64, 2, 1024]` F32 for `(page, unit)`.
    pub(super) fn pf_stats_unit(&self, page: usize, unit: u32) -> Result<Span> {
        let unit_bytes = u64::from(PF_M_ATTN) * 128 * 4;
        let idx = page as u64 * u64::from(PF_UNITS) + u64::from(unit);
        Ok(self.pf_stats.subspan(idx * unit_bytes, unit_bytes)?)
    }

    /// Prefill softmax stats `[64, 2, 1024, 16 * pages]` F32 for `combine_vp_acc`.
    pub(super) fn pf_stats_view(&self, pages: usize) -> Result<Span> {
        Ok(self.pf_stats.subspan(0, pages as u64 * u64::from(PF_UNITS) * u64::from(PF_M_ATTN) * 128 * 4)?)
    }

    /// The F32 gate input `[128, 1024, 2]` of sub-block `s` in a normalised prefill output.
    pub(super) fn gate_in(out: Span, s: usize) -> Result<Span> {
        let bytes = u64::from(N_KV_HEADS) * u64::from(PF_M_ATTN) * u64::from(HEAD_DIM) * 4;
        Ok(out.subspan(s as u64 * bytes, bytes)?)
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
    /// Tile B's FP8 prefill A-operands in HBM for two-tile paired prefill.
    pub(super) prefill_b: Fp8Acts,
    /// Three `[Q_DIM, PREFILL_ROWS]` FP8 gated-output slots of the grouped SWA prefill (slot 0 = `prefill.ao`).
    pub(super) pf_ao_swa: [Span; 3],
}

impl Fp8Layout {
    /// FP8 gated-output rows of full-attention prefill sub-block `s` (`PF_SUB` rows).
    pub(super) fn pf_ao_sub(&self, s: usize) -> Result<Span> {
        Self::ao_sub(self.prefill.ao, s)
    }
    /// FP8 gated-output rows of sub-block `s` (`PF_SUB` rows) inside any `[Q_DIM, PREFILL_ROWS]` FP8 span.
    pub(super) fn ao_sub(ao: Span, s: usize) -> Result<Span> {
        let bytes = u64::from(Q_DIM) * u64::from(PF_SUB);
        Ok(ao.subspan(s as u64 * bytes, bytes)?)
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
    /// Per-layer `[64] f32` FP8 scale table (`sidx::MLP_GATE`, `sidx::ACT`) when `draft.fp8` is set.
    pub(super) scale: Span,
}

/// The DFlash2 drafter a layout holds, and the format of its large matrices (`o_proj`, the MLP and
/// the drafter's own output head). The drafter's format cannot change a token: only the target
/// commits them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Drafter {
    Absent,
    Bf16,
    Fp8,
}

impl Drafter {
    /// `asked`: the explicit choice (`--draft-fp8`); the target's format without one.
    // TODO(rusty-bends-overhaul): an explicit choice is never replaced by the target's format.
    pub(crate) fn resolve(present: bool, target_fp8: bool, asked: Option<bool>) -> Self {
        match (present, asked.unwrap_or(target_fp8)) {
            (false, _) => Self::Absent,
            (true, false) => Self::Bf16,
            (true, true) => Self::Fp8,
        }
    }

    pub(super) fn present(self) -> bool {
        self != Self::Absent
    }

    pub(super) fn fp8(self) -> bool {
        self == Self::Fp8
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(super) struct DraftLayout {
    pub(super) present: bool,
    /// Drafter layers (`o_proj`, MLP) and drafter-only `lm_head` use single-scale FP8-143.
    pub(super) fp8: bool,
    pub(super) fc: Span,
    pub(super) hidden_norm: Span,
    pub(super) final_norm: Span,
    /// Drafter-only FP8 copy of `lm_head` (`[VOCAB_PAD, HIDDEN]` FP8 when `present && fp8`).
    pub(super) lm_head_fp8: Span,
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
    pub(super) aux_d_fp8: Span,
    pub(super) ao_flat_fp8: Span,
    pub(super) mlp_act_fp8: Span,
    pub(super) final_hidden_fp8: Span,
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
        let inp = match self.steer {
            Some((sl, _, out)) if sl + 1 == layer => out,
            _ => self.residual(2 * layer),
        };
        let out = match self.steer {
            Some((sl, raw, _)) if sl == layer => raw,
            _ => self.residual(2 * layer + 2),
        };
        (inp, self.residual(2 * layer + 1), out)
    }

    pub(super) fn final_residual(&self) -> Span {
        match self.steer {
            Some((sl, _, out)) if sl + 1 == N_LAYERS => out,
            _ => self.residual(2 * (N_LAYERS - 1) + 2),
        }
    }
}

/// Steering buffers allocated inside a Muse Glimmer Direct layout when `--steer` is configured.
#[derive(Clone, Copy, Debug)]
pub(super) struct MgSteerLayout {
    pub(super) layer: usize,
    pub(super) spans: crate::engine::direct_steer::SteerSpans,
    pub(super) t1_raw: Span,
    pub(super) t1_out: Span,
    pub(super) block_raw: Span,
    pub(super) block_out: Span,
}

#[derive(Clone, Debug)]
pub(super) struct ModelLayout {
    pub(super) base: u64,
    pub(super) total_bytes: u64,
    pub(super) weight_bytes: u64,
    pub(super) kv_bytes: u64,
    /// The values are stored as FP8, times a power of two per layer (`fp8_onescale::store_values`), in the row order of the FP8 attention weights they meet.
    pub(super) values8: bool,
    /// The blocks that hold every sliding-window cache: the target's, and the drafter's.
    pub(super) rings: Vec<Span>,
    pub(super) scratch_bytes: u64,
    /// Number of 16,384-key full-attention KV chunks allocated (`1..=MAX_CHUNKS`).
    pub(super) kv_chunks: u32,
    /// The configured context, at most the allocated keys: what a request may use.
    context: u32,
    pub(super) embed_tokens: Span,
    pub(super) lm_head: Span,
    pub(super) final_norm: Span,
    pub(super) rope_cos: Span,
    pub(super) rope_sin: Span,
    pub(super) layers: Vec<LayerSpans>,
    pub(super) scratch: ScratchSpans,
    pub(super) block: BlockScratch,
    pub(super) prefill: PrefillScratch,
    /// Second 512-row tile's scratch for two-tile paired prefill.
    pub(super) prefill_b: PrefillScratch,
    pub(super) pages: PagesScratch,
    pub(super) draft: DraftLayout,
    /// FP8 activation buffers; `Some` exactly when the dense weights are FP8.
    pub(super) fp8: Option<Fp8Layout>,
    pub(super) block_bytes: u64,
    pub(super) prefill_bytes: u64,
    pub(super) draft_bytes: u64,
    /// Bytes of the planes kept for the taps (zero without them).
    pub(super) kept_bytes: u64,
    /// Optional steering direction & dose cell (`--steer`).
    pub(super) steer: Option<MgSteerLayout>,
    pub(super) steer_weight_bytes: u64,
    pub(super) steer_scratch_bytes: u64,
}

/// Whether a load attends with FP8 probabilities and values: one with FP8 weights
/// (GAUDIUM_DIRECT_FP8_VALUES=0 opts out). BF16 loads keep the arithmetic of their weights.
pub(super) fn values8(fp8: bool) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    fp8 && crate::engine::direct_pages::grid::opt_out(&ON, "GAUDIUM_DIRECT_FP8_VALUES")
}

fn bf16_bytes(elems: u64) -> u64 {
    elems * 2
}

/// `block` as consecutive parts of `bytes`.
fn parts(block: Span, bytes: u64) -> impl Iterator<Item = Result<Span>> {
    (0..block.bytes() / bytes).map(move |i| Ok(block.subspan(i * bytes, bytes)?))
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

    #[cfg(test)]
    pub(super) fn required_hbm_bytes_mode(draft: bool, fp8: bool) -> u64 {
        Self::required_hbm_bytes_for_ctx(Drafter::resolve(draft, fp8, None), fp8, None, MAX_CTX)
    }

    pub(super) fn max_kv_tokens(&self) -> u32 {
        self.kv_chunks * KV_CHUNK
    }

    /// Tokens a request may use: the configured context (`--max-ctx`), which the allocated
    /// 16,384-key chunks may exceed.
    pub(super) fn context_tokens(&self) -> u32 {
        self.context
    }

    pub(super) fn required_hbm_bytes_for_ctx(
        draft: Drafter,
        fp8: bool,
        retain: Option<Retain>,
        max_ctx: u32,
    ) -> u64 {
        Self::required_hbm_bytes_for_ctx_steer(draft, fp8, retain, max_ctx, None)
    }

    pub(super) fn required_hbm_bytes_for_ctx_steer(
        draft: Drafter,
        fp8: bool,
        retain: Option<Retain>,
        max_ctx: u32,
        steer_layer: Option<usize>,
    ) -> u64 {
        let dummy = Self::build_for_ctx_steer(0x1001_6000_8000_0000, 256 << 30, draft, fp8, retain, max_ctx, steer_layer)
            .expect("dummy layout");
        dummy.total_bytes.next_multiple_of(4096)
    }

    #[cfg(test)]
    pub(super) fn required_hbm_bytes_with(draft: bool, fp8: bool, retain: Option<Retain>) -> u64 {
        Self::required_hbm_bytes_for_ctx(Drafter::resolve(draft, fp8, None), fp8, retain, MAX_CTX)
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

    #[cfg(test)]
    pub(super) fn build_with(
        base: u64,
        capacity: u64,
        draft: bool,
        fp8: bool,
        retain: Option<Retain>,
    ) -> Result<Self> {
        Self::build_for_ctx(base, capacity, Drafter::resolve(draft, fp8, None), fp8, retain, MAX_CTX)
    }

    /// `fp8`: the seven dense projections of every layer are FP8-143 (1 byte per weight) with a
    /// per-layer scale table, and the FP8 activation buffers are allocated.
    /// `retain`: also lay out the planes the taps read, after everything
    /// else, so every other span is where an untapped layout has it.
    /// `max_ctx`: sizes full-attention KV caches to `ceil(max_ctx / KV_CHUNK)` chunks (1..=64).
    // TODO(rusty-bends-overhaul): prove kv_chunks = ceil(min(max_ctx, MAX_CTX) / KV_CHUNK).clamp(1, MAX_CHUNKS)
    // covers every admitted token in 0..max_ctx without exceeding MAX_CTX.
    #[cfg(test)]
    pub(super) fn build_for_ctx(
        base: u64,
        capacity: u64,
        draft: Drafter,
        fp8: bool,
        retain: Option<Retain>,
        max_ctx: u32,
    ) -> Result<Self> {
        Self::build_for_ctx_steer(base, capacity, draft, fp8, retain, max_ctx, None)
    }

    pub(super) fn build_for_ctx_steer(
        base: u64,
        capacity: u64,
        draft: Drafter,
        fp8: bool,
        retain: Option<Retain>,
        max_ctx: u32,
        steer_layer: Option<usize>,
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
        let kv_chunks = max_ctx.min(MAX_CTX).div_ceil(KV_CHUNK).clamp(1, MAX_CHUNKS);
        // TODO(rusty-bends-overhaul): context = min(max_ctx, MAX_CTX, kv_chunks * KV_CHUNK), so a
        // request is admitted against the configured context, never the rounded-up allocation.
        let context = max_ctx.min(MAX_CTX).min(kv_chunks * KV_CHUNK);
        let full_kv_len = u64::from(kv_chunks) * u64::from(KV_CHUNK);
        let dh = u64::from(HEAD_DIM);
        let nkv = u64::from(N_KV_HEADS);

        // 1. Weights + RoPE tables
        let w_start = a.used;
        let embed_tokens = a.alloc(bf16_bytes(vpad * h))?;
        let lm_head = a.alloc(bf16_bytes(vpad * h))?;
        let final_norm = a.alloc(bf16_bytes(h))?;
        let rope_cos = a.alloc(bf16_bytes(ctx * dh))?;
        let rope_sin = a.alloc(bf16_bytes(ctx * dh))?;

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

        // 2. KV caches (39 sliding layers on SWA_RING=2560 + 13 full layers at MAX_CTX=1,048,576).
        // The rings are one block: it is what later rows overwrite, so what prompt reuse copies.
        let ring = u64::from(SWA_RING);
        let kv_start = a.used;
        let ring_bytes = bf16_bytes(nkv * ring * dh);
        let sliding = (0..N_LAYERS).filter(|&l| !is_full_layer(l)).count() as u64;
        // TODO(rusty-bends-overhaul): FP8 values take one byte an element, BF16 values two; every
        // V span of the layout (rings, chunks, staging) has the format `values8` names.
        let values8 = values8(fp8);
        let v_of = |k: u64| if values8 { k / 2 } else { k };
        let mut rings = vec![a.alloc(sliding * (ring_bytes + v_of(ring_bytes)))?];
        let mut ring_at = 0;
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
            let mut cache = |bytes: u64| -> Result<Span> {
                if is_full_layer(l) {
                    return a.alloc(bytes);
                }
                let part = rings[0].subspan(ring_at, bytes)?;
                ring_at += bytes;
                Ok(part)
            };
            let k_bytes = if is_full_layer(l) { bf16_bytes(nkv * full_kv_len * dh) } else { ring_bytes };
            let (k_cache, v_cache) = (cache(k_bytes)?, cache(v_of(k_bytes))?);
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
        let q_grouped = a.alloc(bf16_bytes(nkv * u64::from(T1_Q_ROWS) * dh))?;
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
        let b_q_grouped = a.alloc(bf16_bytes(nkv * u64::from(BLOCK_Q_ROWS) * dh))?;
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
            let b_rows = u64::from(BLOCK_Q_ROWS);
            let dec_part_bytes = PF_PAGES as u64 * nkv * b_rows * 256 * 4;
            let dec_stats_bytes = PF_PAGES as u64 * nkv * b_rows * 128 * 4;
            let dec_acc_bytes = nkv * b_rows * dh * 4;
            let pf_out_bytes = units * pm * dh * 4;
            PagesScratch {
                group_cursors: a.alloc(u64::from(MAX_CHUNKS) * CACHE_LINE)?,
                stage_cursor: a.alloc(CACHE_LINE)?,
                stage_k: a.alloc(bf16_bytes(nkv * u64::from(KV_CHUNK) * dh))?,
                stage_v: a.alloc(v_of(bf16_bytes(nkv * u64::from(KV_CHUNK) * dh)))?,
                decode_scores: [
                    a.alloc(PagesScratch::DECODE_SLOT_BYTES)?,
                    a.alloc(PagesScratch::DECODE_SLOT_BYTES)?,
                ],
                decode_probs: [
                    a.alloc(PagesScratch::DECODE_SLOT_BYTES)?,
                    a.alloc(PagesScratch::DECODE_SLOT_BYTES)?,
                ],
                decode_ao_part: [
                    a.alloc(dec_part_bytes)?,
                    a.alloc(dec_part_bytes)?,
                    a.alloc(dec_part_bytes)?,
                    a.alloc(dec_part_bytes)?,
                ],
                decode_stats: [
                    a.alloc(dec_stats_bytes)?,
                    a.alloc(dec_stats_bytes)?,
                    a.alloc(dec_stats_bytes)?,
                    a.alloc(dec_stats_bytes)?,
                ],
                decode_swa_part: [
                    a.alloc(nkv * b_rows * 256 * 4)?,
                    a.alloc(nkv * b_rows * 256 * 4)?,
                    a.alloc(nkv * b_rows * 256 * 4)?,
                ],
                decode_swa_stats: [
                    a.alloc(nkv * b_rows * 128 * 4)?,
                    a.alloc(nkv * b_rows * 128 * 4)?,
                    a.alloc(nkv * b_rows * 128 * 4)?,
                ],
                decode_ao_acc: a.alloc(dec_acc_bytes)?,
                decode_stats_acc: a.alloc(dec_acc_bytes)?,
                decode_out: a.alloc(dec_acc_bytes)?,
                decode_swa_out: [
                    a.alloc(dec_acc_bytes)?,
                    a.alloc(dec_acc_bytes)?,
                    a.alloc(dec_acc_bytes)?,
                ],
                pf_scores: [
                    a.alloc(PagesScratch::PF_SLOT_BYTES)?,
                    a.alloc(PagesScratch::PF_SLOT_BYTES)?,
                ],
                pf_probs: [
                    a.alloc(PagesScratch::PF_SLOT_BYTES)?,
                    a.alloc(PagesScratch::PF_SLOT_BYTES)?,
                ],
                pf_swa_scores: [
                    a.alloc(PagesScratch::PF_SWA_SLOT_BYTES)?,
                    a.alloc(PagesScratch::PF_SWA_SLOT_BYTES)?,
                ],
                pf_swa_probs: [
                    a.alloc(PagesScratch::PF_SWA_SLOT_BYTES)?,
                    a.alloc(PagesScratch::PF_SWA_SLOT_BYTES)?,
                ],
                pf_ao_part: a.alloc(PF_PAGES as u64 * units * pm * 256 * 4)?,
                pf_stats: a.alloc(PF_PAGES as u64 * units * pm * 128 * 4)?,
                pf_ao_acc: a.alloc(pf_out_bytes)?,
                pf_stats_acc: a.alloc(pf_out_bytes)?,
                pf_out: a.alloc(pf_out_bytes)?,
                pf_swa_part: [
                    a.alloc(units * pm * 256 * 4)?,
                    a.alloc(units * pm * 256 * 4)?,
                    a.alloc(units * pm * 256 * 4)?,
                ],
                pf_swa_stats: [
                    a.alloc(units * pm * 128 * 4)?,
                    a.alloc(units * pm * 128 * 4)?,
                    a.alloc(units * pm * 128 * 4)?,
                ],
                pf_swa_out: [
                    a.alloc(pf_out_bytes)?,
                    a.alloc(pf_out_bytes)?,
                    a.alloc(pf_out_bytes)?,
                ],
                pf_swa_part_b: a.alloc(units * pm * 256 * 4)?,
                pf_swa_stats_b: a.alloc(units * pm * 128 * 4)?,
                pf_swa_out_b: a.alloc(pf_out_bytes)?,
            }
        };
        let pf_o_buf = a.alloc(bf16_bytes(h * pr))?;
        let pf_mlp_gate = a.alloc(bf16_bytes(inter * pr))?;
        let pf_mlp_up = a.alloc(bf16_bytes(inter * pr))?;
        let pf_mlp_act = a.alloc(bf16_bytes(inter * pr))?;
        let pf_mlp_down = a.alloc(bf16_bytes(h * pr))?;
        let pf_taps_cat = a.alloc(bf16_bytes(u64::from(DG_FC_IN) * pr))?;
        // Tile B scratch for two-tile paired prefill (single SWA layer per paired program).
        let pfb_tok_ids = a.alloc(4 * pr)?;
        let pfb_cursor = a.alloc(4)?;
        let pfb_ao_flat = a.alloc(bf16_bytes(q * pr))?;
        let prefill_b = PrefillScratch {
            tok_ids: pfb_tok_ids,
            cursors: [pfb_cursor; PF_SUBS],
            res_a: a.alloc(bf16_bytes(h * pr))?,
            res_b: a.alloc(bf16_bytes(h * pr))?,
            res_c: a.alloc(bf16_bytes(h * pr))?,
            nrm_a: a.alloc(bf16_bytes(h * pr))?,
            nrm_b: a.alloc(bf16_bytes(h * pr))?,
            q_buf: a.alloc(bf16_bytes(q * pr))?,
            kv_buf: a.alloc(bf16_bytes(2 * kv * pr))?,
            gate_buf: a.alloc(bf16_bytes(q * pr))?,
            q_grouped: a.alloc(bf16_bytes(nkv * pm * dh * PF_SUBS as u64))?,
            ao_flat_swa: [pfb_ao_flat; 3],
            ao_flat: pfb_ao_flat,
            o_buf: a.alloc(bf16_bytes(h * pr))?,
            mlp_gate: a.alloc(bf16_bytes(inter * pr))?,
            mlp_up: a.alloc(bf16_bytes(inter * pr))?,
            mlp_act: a.alloc(bf16_bytes(inter * pr))?,
            mlp_down: a.alloc(bf16_bytes(h * pr))?,
            taps_cat: a.alloc(bf16_bytes(u64::from(DG_FC_IN) * pr))?,
            steer: None,
        };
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
            let prefill_b = acts(pr)?;
            let pf_ao_swa = [prefill.ao, a.alloc(q * pr)?, a.alloc(q * pr)?];
            Some(Fp8Layout { t1, block, prefill, prefill_b, pf_ao_swa })
        } else {
            None
        };
        let prefill_bytes = a.used - pf_start;

        let (draft_layout, draft_bytes) = if draft.present() {
            let d_start = a.used;
            let d_fp8 = draft.fp8();
            let d_wb = |elems: u64| if d_fp8 { elems } else { bf16_bytes(elems) };
            let d_fc = a.alloc(bf16_bytes(h * u64::from(DG_FC_IN)))?;
            let d_hidden_norm = a.alloc(bf16_bytes(h))?;
            let d_final_norm = a.alloc(bf16_bytes(h))?;
            let d_lm_head_fp8 = if d_fp8 { a.alloc(vpad * h)? } else { tok_id };
            let d_ring = bf16_bytes(dg * ring * dh);
            rings.push(a.alloc(2 * DG_LAYERS as u64 * d_ring)?);
            let mut d_rings = parts(rings[1], d_ring);
            let mut d_cache = || d_rings.next().ok_or("ring block is too small")?;
            let mut d_layers = Vec::with_capacity(DG_LAYERS);
            for _ in 0..DG_LAYERS {
                d_layers.push(DraftLayerSpans {
                    in_norm: a.alloc(bf16_bytes(h))?,
                    post_attn_norm: a.alloc(bf16_bytes(h))?,
                    q_proj: a.alloc(bf16_bytes(dqd * h))?,
                    k_proj: a.alloc(bf16_bytes(dkvd * h))?,
                    v_proj: a.alloc(bf16_bytes(dkvd * h))?,
                    o_proj: a.alloc(d_wb(h * dqd))?,
                    q_norm: a.alloc(bf16_bytes(dh))?,
                    k_norm: a.alloc(bf16_bytes(dh))?,
                    mlp_gate: a.alloc(d_wb(inter * h))?,
                    mlp_up: a.alloc(d_wb(inter * h))?,
                    mlp_down: a.alloc(d_wb(h * inter))?,
                    attn_conv_base_in: a.alloc(h * 2 * 4)?,
                    attn_conv_base_out: a.alloc(h * 2 * 4)?,
                    mlp_conv_base_in: a.alloc(h * 2 * 4)?,
                    mlp_conv_base_out: a.alloc(h * 2 * 4)?,
                    attn_conv_proj: a.alloc(bf16_bytes(kp * h))?,
                    mlp_conv_proj: a.alloc(bf16_bytes(kp * h))?,
                    k_cache: d_cache()?,
                    v_cache: d_cache()?,
                    scale: if d_fp8 { a.alloc(64 * 4)? } else { tok_id },
                });
            }
            let dl = DraftLayout {
                present: true,
                fp8: d_fp8,
                fc: d_fc,
                hidden_norm: d_hidden_norm,
                final_norm: d_final_norm,
                lm_head_fp8: d_lm_head_fp8,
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
                aux_d_fp8: if d_fp8 { a.alloc(h * r)? } else { tok_id },
                ao_flat_fp8: if d_fp8 { a.alloc(dqd * r)? } else { tok_id },
                mlp_act_fp8: if d_fp8 { a.alloc(inter * r)? } else { tok_id },
                final_hidden_fp8: if d_fp8 { a.alloc(h * r)? } else { tok_id },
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
                fp8: false,
                fc: zero,
                hidden_norm: zero,
                final_norm: zero,
                lm_head_fp8: zero,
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
                aux_d_fp8: zero,
                ao_flat_fp8: zero,
                mlp_act_fp8: zero,
                final_hidden_fp8: zero,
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
        let kept_start = a.used;
        let (kept_t1, kept_block) = match retain {
            None => (None, None),
            Some(retain) => {
                let block = Kept::take(retain, [bf16_bytes(h * r), bf16_bytes(nkv * m256 * dh)], |bytes| a.alloc(bytes))?;
                let mut first = block;
                for plane in &mut first.outputs {
                    *plane = plane.subspan(0, bf16_bytes(h))?;
                }
                if let Some((_, q)) = &mut first.query {
                    *q = a.alloc(bf16_bytes(nkv * 16 * dh))?;
                }
                (Some(first), Some(block))
            }
        };
        let kept_bytes = a.used - kept_start;

        // 7. Optional activation steering buffers (`--steer`), laid out after everything else
        //    so unsteered layouts are byte-for-byte identical.
        let mut steer_weight_bytes = 0u64;
        let mut steer_scratch_bytes = 0u64;
        let (steer_layout, t1_steer, block_steer, pf_steer, pf_b_steer) = match steer_layer {
            None => (None, None, None, None, None),
            Some(sl) => {
                if sl >= N_LAYERS {
                    return Err(format!("steering layer {sl} >= {N_LAYERS}").into());
                }
                let sw0 = a.used;
                let r_span = a.alloc((h * 4).next_multiple_of(CACHE_LINE))?;
                steer_weight_bytes = a.used - sw0;
                let ss0 = a.used;
                let doses = a.alloc(crate::engine::direct_steer::DOSE_CELL_BYTES)?;
                let t1_raw = a.alloc(bf16_bytes(h))?;
                let t1_out = a.alloc(bf16_bytes(h))?;
                let block_raw = a.alloc(bf16_bytes(h * r))?;
                let block_out = a.alloc(bf16_bytes(h * r))?;
                let pf_out = a.alloc(bf16_bytes(h * pr))?;
                let pf_b_out = a.alloc(bf16_bytes(h * pr))?;
                steer_scratch_bytes = a.used - ss0;
                (
                    Some(MgSteerLayout {
                        layer: sl,
                        spans: crate::engine::direct_steer::SteerSpans { r: r_span, doses, out: None, prefill_dose: None, lanes: 1 },
                        t1_raw,
                        t1_out,
                        block_raw,
                        block_out,
                    }),
                    Some((sl, t1_raw, t1_out)),
                    Some((sl, block_raw, block_out)),
                    Some((sl, pf_out)),
                    Some((sl, pf_b_out)),
                )
            }
        };
        let mut prefill_b = prefill_b;
        prefill_b.steer = pf_b_steer;

        let total_bytes = a.used.next_multiple_of(4096);
        Ok(Self {
            base,
            total_bytes,
            weight_bytes,
            kv_bytes,
            values8,
            rings,
            scratch_bytes,
            kv_chunks,
            context,
            embed_tokens,
            lm_head,
            final_norm,
            rope_cos,
            rope_sin,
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
                steer: t1_steer,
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
                steer: block_steer,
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
                steer: pf_steer,
            },
            prefill_b,
            pages,
            draft: draft_layout,
            fp8: fp8_layout,
            block_bytes,
            prefill_bytes,
            draft_bytes,
            kept_bytes,
            steer: steer_layout,
            steer_weight_bytes,
            steer_scratch_bytes,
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
        assert_eq!(l.kv_bytes, bf.kv_bytes / 4 * 3, "FP8 values take half of the BF16 ones");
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
    fn context_sized_kv_with_fp8_values_takes_2_51_gib_at_262k() {
        let base = 0x1001_6000_8000_0000;
        let bytes = ModelLayout::required_hbm_bytes_for_ctx(Drafter::Absent, true, None, 262_144);
        let l = ModelLayout::build_for_ctx(base, bytes, Drafter::Absent, true, None, 262_144).unwrap();
        assert_eq!(l.kv_chunks, 16);
        assert_eq!(l.max_kv_tokens(), 262_144);
        assert_eq!(l.context_tokens(), 262_144);
        assert!(
            l.values8 && l.kv_bytes > 5 * (1u64 << 29) - (1 << 26) && l.kv_bytes < 2_800_000_000,
            "got {} bytes",
            l.kv_bytes
        );
        // Paired V pages and natural K pages fit inside the 16-chunk full-layer caches.
        let l3 = &l.layers[3];
        assert_eq!(l3.k_page(15, 1, 3).unwrap().bytes(), 1 << 20);
        assert_eq!(l3.v_page(15, 3).unwrap().bytes(), 1 << 20);
        assert_eq!(l.pages.stage_v_page(3).unwrap().bytes(), 1 << 20);
        assert!(l3.k_page(16, 0, 0).is_err());
        assert!(l3.v_page(16, 0).is_err());
    }

    #[test]
    fn row_pipe_scratch_views_are_aligned_and_disjoint() {
        let bytes = ModelLayout::required_hbm_bytes();
        let l = ModelLayout::build(0x1001_6000_8000_0000, bytes).unwrap();
        let pg = &l.pages;
        for rows in [T1_Q_ROWS, BLOCK_Q_ROWS] {
            for slot in 0..PF_SLOTS {
                let p_all = pg.decode_part_view(slot, rows, PF_PAGES).unwrap();
                let s_all = pg.decode_stats_view(slot, rows, PF_PAGES).unwrap();
                assert_eq!(p_all.address() % 128, 0);
                assert_eq!(s_all.address() % 128, 0);
                assert!(!p_all.overlaps(s_all));
                let last_p = pg.decode_part_unit(slot, rows, PF_PAGES - 1, N_KV_HEADS as usize - 1).unwrap();
                assert_eq!(last_p.address() + last_p.bytes(), p_all.address() + p_all.bytes());
                let last_s = pg.decode_stats_unit(slot, rows, PF_PAGES - 1, N_KV_HEADS as usize - 1).unwrap();
                assert_eq!(last_s.address() + last_s.bytes(), s_all.address() + s_all.bytes());
            }
            assert!(!pg.decode_ao_part[0].overlaps(pg.decode_ao_part[1]));
            assert!(!pg.decode_stats[0].overlaps(pg.decode_stats[1]));
            assert!(!pg.decode_scores[0].overlaps(pg.decode_scores[1]));
            assert!(!pg.decode_probs[0].overlaps(pg.decode_probs[1]));
            assert!(!pg.decode_ao_acc_view(rows).unwrap().overlaps(pg.decode_stats_acc_view(rows).unwrap()));
        }
        assert_eq!(pg.group_cursor(63).unwrap().bytes(), 4);
        assert_eq!(pg.group_cursor(63).unwrap().address() % 128, 0);
        assert_eq!(pg.stage_k_page(1, 3).unwrap().bytes(), 1 << 20);
        assert_eq!(pg.stage_v_page(3).unwrap().bytes(), 2 << 20);
    }
}
