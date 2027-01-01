//! What names a cached drafter program, its control words, and the kernels that only it uses.

use super::mtp_batch::{MtpBatchCtrlLayout, MtpBatchKey};
use super::mtp_prime::MtpPrimeCtrlLayout;
use super::stage_plan::JoinedNodeGroup;
use crate::engine::direct_row_list;
use crate::engine::direct_prefix::release;
use crate::engine::direct_abi::{pin, Pinned};
use crate::engine::draft_shortlist::{groups, DRAFT_SAMP_CTRL_BYTES};
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::stage_loader::MtpWeightsPlan;
use crate::engine::nemochonk::experts::direct_kernels::space_2d;
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::packets::PacketError;
use g2cf_exec::runtime::dag::{DagSession, PreparedDag};
use g2cf_exec::tpc::{Element, IndexSpace, KernelSpec, Operand, Tensor};

/// Maximum depth supported by [`MtpProgramKind::DraftChain`] and max rows of [`MtpProgramKind::Prime`].
pub(crate) const MTP_CACHE_MAX_DEPTH: u32 = 3;

const ROW_CAT_PIN: [u8; 48] = pin(
    "88236e33c403b01821e6a7f27d4443102be647a0c5d29a653108c7abaafe821a92bbbbc5b3228b1de0fd2f191b7bdc56",
);

fn validate_row_cat(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    if !scalars.is_empty() || t.len() != 3 || space.base != [0; 5] {
        return Err(PacketError::Job);
    }
    let [a, b, out] = t else {
        return Err(PacketError::Job);
    };
    let d = a.size[0];
    let rows = a.size[1];
    if d == 0
        || rows == 0
        || !d.is_multiple_of(128)
        || a.size[2..] != [1, 1, 1]
        || b.size != a.size
        || out.size != [d * 2, rows, 1, 1, 1]
        || space.grid != [(d * 2) / 128, rows, 1, 1, 1]
        || out.buffer.overlaps(a.buffer)
        || out.buffer.overlaps(b.buffer)
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

/// Constructs a verified [`Pinned`] launch descriptor for `direct_row_cat_gaudi2.o`.
pub(crate) fn pinned_row_cat(dim: u32, rows: u32) -> Result<Pinned, String> {
    if dim == 0 || rows == 0 || !dim.is_multiple_of(128) {
        return Err(format!("direct_row_cat invalid dim={dim} rows={rows}"));
    }
    Ok(Pinned {
        file: "direct_row_cat_gaudi2.o",
        spec: KernelSpec {
            text_sha384: ROW_CAT_PIN,
            operands: &[
                Operand::Input(Element::Bf16),
                Operand::Input(Element::Bf16),
                Operand::Output(Element::Bf16),
            ],
            scalar_words: 0,
            validate: validate_row_cat,
        },
        scalars: &[],
        space: space_2d((dim * 2) / 128, rows)?,
    })
}

/// LM-head precision and vocabulary slice used inside a cached MTP [`MtpProgramKind::DraftChain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum MtpDraftHeadMode {
    /// Untouched full-vocabulary BF16 target LM head (0 extra HBM).
    FullBf16,
    /// Resident FP8-143 shortlist prefix (`shortlist_vocab` tokens, e.g. 65,536..131,072).
    ShortlistFp8,
    /// Resident full-vocabulary FP8-143 head (0% OOV in any language, 2x faster than BF16).
    FullFp8,
    /// FP8 rows of the groups that can win (`draft_shortlist::groups`).
    Grouped,
}

fn validate_row_list_pinned(
    args: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    let [rows, out] = args else {
        return Err(PacketError::Job);
    };
    let (scores, count) = (rows.size[0], rows.size[1]);
    let lanes = direct_row_list::LANES as u32;
    let planes = (direct_row_list::LIST_BYTES / (2 * u64::from(lanes))) as u32;
    if !direct_row_list::lists(scores)
        || count == 0
        || scalars != [scores / lanes]
        || *space != direct_row_list::steps(count)
        || rows.size[2..] != [1, 1, 1]
        || out.size != [lanes, planes, count, 1, 1]
        || rows.buffer.overlaps(out.buffer)
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

/// Constructs a verified [`Pinned`] launch descriptor for Gaudium's shared `direct_row_list_gaudi2.o`
/// (`LIST_BYTES = 3,584 B` per row, enabling exact coupled Gumbel-max sampling via
/// `direct_row_list::pick` without downloading full 256 KiB BF16 logit rows).
pub(crate) fn pinned_row_list(scores: u32, rows: u32) -> Result<Pinned, String> {
    if !direct_row_list::lists(scores) || rows == 0 {
        return Err(format!("direct_row_list invalid scores={scores} rows={rows}"));
    }
    Ok(Pinned {
        file: direct_row_list::FILE,
        spec: KernelSpec {
            text_sha384: direct_row_list::ROW_LIST_PIN,
            operands: direct_row_list::OPS,
            scalar_words: 1,
            validate: validate_row_list_pinned,
        },
        scalars: &[],
        space: direct_row_list::steps(rows),
    })
}

impl MtpDraftHeadMode {
    /// The head that drafts unless a request's tokens speak against it: the configured one, else the model's own.
    pub(crate) fn of(plan: &MtpWeightsPlan, vocab: u64) -> Self {
        match (&plan.draft_groups, &plan.draft_shortlist) {
            (Some(_), _) => Self::Grouped,
            (None, Some((_, head))) if u64::from(head.shortlist_vocab) < vocab => Self::ShortlistFp8,
            (None, Some(_)) => Self::FullFp8,
            (None, None) => Self::FullBf16,
        }
    }
}

/// Kind of cached MTP program compiled on rank `N - 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum MtpProgramKind {
    /// Populates MTP's Sparse MQA KV/indexer cache for `rows` (`1..=3`) newly committed tokens
    /// using the shared [`MtpCtrlLayout`] slab so `Prime` + `DraftChain` run in one `run_sequence`.
    Prime { rows: u32 },
    /// Populates MTP's Sparse MQA KV/indexer cache for a wide host-uploaded batch (`rows >= 4`)
    /// in ONE fused single-layer DAG (`ctx_bucket = 0`, valid `0..1M`).
    PrimeBatch { rows: u32 },
    /// Zero-copy online prefill priming: reads normalized `h_in` directly from `s_hall` in HBM at
    /// `h_in_addr`, uploads ONLY `toks + cur_pos` (`~4.2 KiB` for 1,024 rows) into
    /// `work_base_addr`, and populates MTP KV/indexer cache in ONE fused DAG (`ctx_bucket = 0`).
    PrimeFromHbm {
        masked: bool,
        rows: u32,
        h_in_addr: u64,
        work_base_addr: u64,
    },
    /// Chains `depth` (`1..=3`) autoregressive draft steps completely on-card (serving BOTH greedy
    /// and coupled Gumbel-max sampling via the uploaded 128 B `s_draft_samp_ctrl` cache line, with
    /// zero host round-trips between depths!) in one `DagSession::run_sequence`.
    DraftChain {
        depth: u32,
        head_mode: MtpDraftHeadMode,
        searched: bool,
    },
    /// Chains `depth` (`1..=3`) autoregressive draft steps across `M >= 2` concurrent lanes (up to
    /// `MTP_BATCH_MAX_ROWS`) in ONE `PreparedDag`, amortizing fixed MTP + LM-head weights across
    /// all `M` packed rows.
    BatchDraftChain(MtpBatchKey),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct MtpProgramKey {
    pub lane: usize,
    pub ctx_bucket: u32,
    pub kind: MtpProgramKind,
}

impl MtpProgramKey {
    /// Three prime lengths, an online prompt prime and the two sampling modes of
    /// a steady draft. Packed chains share a slot across their member lanes.
    // TODO(proof #1217): entry capacity grants no pages, every DAG still requires owner admission.
    pub(crate) fn capacity_for_lanes(lanes: usize) -> usize {
        lanes.saturating_mul(MTP_CACHE_MAX_DEPTH as usize + 3).max(32)
    }

    /// Multi-card (`stages > 1`) pipelines hold per-lane primes, prompt primes, single-lane
    /// drafts, and batched cohort chains simultaneously on the last stage; give multi-card
    /// loads extra entry headroom while leaving single-card capacity unchanged.
    // TODO(proof #1217): entry capacity grants no pages, every DAG still requires owner admission;
    // single-card loads (`stages <= 1`) keep `capacity_for_lanes(lanes)` unchanged.
    pub(crate) fn capacity_for_lanes_and_stages(lanes: usize, stages: usize) -> usize {
        if stages > 1 {
            lanes.saturating_mul(MTP_CACHE_MAX_DEPTH as usize + 7).max(32)
        } else {
            Self::capacity_for_lanes(lanes)
        }
    }
}

#[test]
fn mtp_cache_capacity_leaves_single_card_unchanged_and_gives_multi_card_headroom() {
    assert_eq!(MtpProgramKey::capacity_for_lanes_and_stages(1, 1), 32);
    assert_eq!(MtpProgramKey::capacity_for_lanes_and_stages(4, 1), 32);
    assert_eq!(MtpProgramKey::capacity_for_lanes_and_stages(8, 1), 48);
    assert_eq!(MtpProgramKey::capacity_for_lanes_and_stages(4, 4), 40);
    assert_eq!(MtpProgramKey::capacity_for_lanes_and_stages(8, 4), 80);
}

/// Fixed HBM control & carry layout at the front of `arena.scratch` shared across `Prime` and
/// `DraftChain` so both can execute back-to-back in a single `DagSession::run_sequence`.
#[derive(Clone, Debug)]
pub(crate) struct MtpCtrlLayout {
    pub dim: u32,
    /// Contiguous prime upload slab: `[s_prime_toks | s_prime_cur_4 | s_prime_h_in]`.
    pub prime_slab: Span,
    pub prime_cur_off: usize,
    pub prime_h_off: usize,
    pub s_prime_toks: Span,
    pub s_prime_cur_4: Span,
    pub s_prime_h_in: Span,
    /// Contiguous draft upload slab: `[s_draft_tok0 | s_draft_cur_4[0..3] | s_draft_samp_ctrl | s_draft_h0 | s_draft_recent]`.
    pub draft_slab: Span,
    pub draft_cur_off: [usize; 3],
    pub draft_samp_ctrl_off: usize,
    pub draft_h0_off: usize,
    pub draft_recent_off: usize,
    pub s_draft_tok0: Span,
    pub s_draft_cur_4: [Span; 3],
    pub s_draft_samp_ctrl: Span,
    pub s_draft_h0: Span,
    /// Tiles of the rare tokens the text used last ([`groups::RecentTiles`]), read by the grouped head.
    pub s_draft_recent: Span,
    /// Contiguous 384-byte picked-token output slab (`s_draft_tok_out[d]` at offset `d * 128`).
    pub draft_tok_out_slab: Span,
    pub s_draft_tok_out: [Span; 3],
    /// Disjoint on-card carry buffers for normalized `s_out_h` across depths `0 -> 1 -> 2`.
    pub s_h_carry: [Span; 3],
    /// Disjoint transient work region starting after all fixed control/carry slabs.
    pub work_base: Span,
}

impl MtpCtrlLayout {
    pub(crate) fn allocate(scratch_base: Span, dim: u32) -> Result<Self, String> {
        let line = CACHE_LINE as usize;
        let mut sc = ScratchBump::new(scratch_base);

        let prime_cur_off = line;
        let prime_h_off = prime_cur_off + line;
        let prime_h_bytes = ((MTP_CACHE_MAX_DEPTH as usize) * (dim as usize) * 2).next_multiple_of(line);
        let prime_slab = sc.alloc((prime_h_off + prime_h_bytes) as u64)?;
        let s_prime_toks = prime_slab
            .subspan(0, u64::from(MTP_CACHE_MAX_DEPTH) * 4)
            .map_err(|e| format!("mtp s_prime_toks: {e}"))?;
        let s_prime_cur_4 = prime_slab
            .subspan(prime_cur_off as u64, 4)
            .map_err(|e| format!("mtp s_prime_cur_4: {e}"))?;
        let s_prime_h_in = prime_slab
            .subspan(prime_h_off as u64, u64::from(MTP_CACHE_MAX_DEPTH) * u64::from(dim) * 2)
            .map_err(|e| format!("mtp s_prime_h_in: {e}"))?;

        let draft_cur_off = [line, 2 * line, 3 * line];
        let draft_samp_ctrl_off = 4 * line;
        let draft_h0_off = draft_samp_ctrl_off + (DRAFT_SAMP_CTRL_BYTES as usize).next_multiple_of(line);
        let draft_h0_bytes = ((dim as usize) * 2).next_multiple_of(line);
        let draft_recent_off = draft_h0_off + draft_h0_bytes;
        let recent_bytes = groups::GroupShape::DEFAULT.recent / groups::TILE * 4;
        let draft_slab = sc.alloc((draft_recent_off + recent_bytes) as u64)?;
        let s_draft_tok0 = draft_slab
            .subspan(0, 4)
            .map_err(|e| format!("mtp s_draft_tok0: {e}"))?;
        let s_draft_cur_4 = [
            draft_slab.subspan(draft_cur_off[0] as u64, 4).map_err(|e| format!("mtp cur0: {e}"))?,
            draft_slab.subspan(draft_cur_off[1] as u64, 4).map_err(|e| format!("mtp cur1: {e}"))?,
            draft_slab.subspan(draft_cur_off[2] as u64, 4).map_err(|e| format!("mtp cur2: {e}"))?,
        ];
        let s_draft_samp_ctrl = draft_slab
            .subspan(draft_samp_ctrl_off as u64, DRAFT_SAMP_CTRL_BYTES)
            .map_err(|e| format!("mtp s_draft_samp_ctrl: {e}"))?;
        let s_draft_h0 = draft_slab
            .subspan(draft_h0_off as u64, u64::from(dim) * 2)
            .map_err(|e| format!("mtp s_draft_h0: {e}"))?;
        let s_draft_recent = draft_slab
            .subspan(draft_recent_off as u64, recent_bytes as u64)
            .map_err(|e| format!("mtp s_draft_recent: {e}"))?;

        let draft_tok_out_slab = sc.alloc((3 * line) as u64)?;
        let s_draft_tok_out = [
            draft_tok_out_slab.subspan(0, 4).map_err(|e| format!("mtp tok_out0: {e}"))?,
            draft_tok_out_slab.subspan(line as u64, 4).map_err(|e| format!("mtp tok_out1: {e}"))?,
            draft_tok_out_slab.subspan((2 * line) as u64, 4).map_err(|e| format!("mtp tok_out2: {e}"))?,
        ];

        let s_h_carry = [
            sc.take(dim, 1, 2)?,
            sc.take(dim, 1, 2)?,
            sc.take(dim, 1, 2)?,
        ];
        let work_base = sc.remaining_span()?;

        Ok(Self {
            dim,
            prime_slab,
            prime_cur_off,
            prime_h_off,
            s_prime_toks,
            s_prime_cur_4,
            s_prime_h_in,
            draft_slab,
            draft_cur_off,
            draft_samp_ctrl_off,
            draft_h0_off,
            draft_recent_off,
            s_draft_tok0,
            s_draft_cur_4,
            s_draft_samp_ctrl,
            s_draft_h0,
            s_draft_recent,
            draft_tok_out_slab,
            s_draft_tok_out,
            s_h_carry,
            work_base,
        })
    }

    /// Validates and packs `prime_tokens` (`1..=3`) + `prime_h` + `base_pos` into ONE host buffer.
    // TODO(proof #1217): prime upload enforces `base_pos + rows <= ctx_bucket <= max_ctx`
    // and every token ID in `0..vocab_size`.
    pub(crate) fn pack_prime(
        &self,
        base_pos: u64,
        max_ctx: u64,
        ctx_bucket: u32,
        vocab_size: u64,
        prime_tokens: &[i32],
        prime_h_bf16: &[u16],
    ) -> Result<Vec<u8>, String> {
        let rows = prime_tokens.len();
        if rows == 0 || rows > MTP_CACHE_MAX_DEPTH as usize {
            return Err(format!("MTP cached prime rows {rows} outside 1..={MTP_CACHE_MAX_DEPTH}"));
        }
        let end_pos = base_pos
            .checked_add(rows as u64)
            .ok_or("MTP prime pos overflow")?;
        if (ctx_bucket > 0 && end_pos > u64::from(ctx_bucket)) || end_pos > max_ctx {
            return Err(format!(
                "MTP prime end_pos {end_pos} exceeds ctx_bucket {ctx_bucket} / max_ctx {max_ctx}"
            ));
        }
        if prime_h_bf16.len() != rows * (self.dim as usize) {
            return Err(format!(
                "MTP prime_h len {} != {rows} * {}",
                prime_h_bf16.len(),
                self.dim
            ));
        }
        let mut buf = vec![0u8; self.prime_slab.bytes() as usize];
        for (i, &tok) in prime_tokens.iter().enumerate() {
            if tok < 0 || (tok as u64) >= vocab_size {
                return Err(format!("MTP prime token[{i}]={tok} out of 0..{vocab_size}"));
            }
            buf[i * 4..(i + 1) * 4].copy_from_slice(&tok.to_le_bytes());
        }
        buf[self.prime_cur_off..self.prime_cur_off + 4]
            .copy_from_slice(&(base_pos as u32).to_le_bytes());
        for (dst, &v) in buf[self.prime_h_off..self.prime_h_off + prime_h_bf16.len() * 2]
            .chunks_exact_mut(2)
            .zip(prime_h_bf16)
        {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        Ok(buf)
    }

    /// Validates and packs depth-0 `(anchor_token, anchor_h, anchor_pos - 1..+depth, sample_ctrl)`
    /// into ONE contiguous host buffer uploaded in a single PDMA transfer.
    // TODO(proof #1217): draft upload enforces `(anchor_pos - 1) + depth <= ctx_bucket <= max_ctx`
    // and `anchor_token in 0..vocab_size`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pack_draft(
        &self,
        anchor_pos: u64,
        depth: u32,
        max_ctx: u64,
        ctx_bucket: u32,
        vocab_size: u64,
        anchor_token: i32,
        anchor_h_bf16: &[u16],
        sample_ctrl: &[u8; 128],
        recent: &groups::RecentTiles,
    ) -> Result<Vec<u8>, String> {
        if anchor_pos == 0 || depth == 0 || depth > MTP_CACHE_MAX_DEPTH {
            return Err(format!(
                "MTP cached draft invalid anchor_pos={anchor_pos} depth={depth}"
            ));
        }
        let base_pos = anchor_pos - 1;
        let end_pos = base_pos
            .checked_add(u64::from(depth))
            .ok_or("MTP draft pos overflow")?;
        if end_pos > u64::from(ctx_bucket) || end_pos > max_ctx {
            return Err(format!(
                "MTP draft end_pos {end_pos} exceeds ctx_bucket {ctx_bucket} / max_ctx {max_ctx}"
            ));
        }
        if anchor_token < 0 || (anchor_token as u64) >= vocab_size {
            return Err(format!(
                "MTP draft anchor_token {anchor_token} out of 0..{vocab_size}"
            ));
        }
        if anchor_h_bf16.len() != self.dim as usize {
            return Err(format!(
                "MTP anchor_h len {} != {}",
                anchor_h_bf16.len(),
                self.dim
            ));
        }
        let mut buf = vec![0u8; self.draft_slab.bytes() as usize];
        buf[0..4].copy_from_slice(&anchor_token.to_le_bytes());
        for d in 0..(depth as usize) {
            let off = self.draft_cur_off[d];
            buf[off..off + 4].copy_from_slice(&((base_pos as u32) + (d as u32)).to_le_bytes());
        }
        buf[self.draft_samp_ctrl_off..self.draft_samp_ctrl_off + 128].copy_from_slice(sample_ctrl);
        for (dst, &v) in buf[self.draft_h0_off..self.draft_h0_off + anchor_h_bf16.len() * 2]
            .chunks_exact_mut(2)
            .zip(anchor_h_bf16)
        {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        for (to, tile) in buf[self.draft_recent_off..].chunks_exact_mut(4).zip(recent.words(groups::GroupShape::DEFAULT)) {
            to.copy_from_slice(&tile.to_le_bytes());
        }
        Ok(buf)
    }

    /// Extracts `depth` (`1..=3`) picked token IDs from the downloaded 384-byte `draft_tok_out_slab`.
    pub(crate) fn unpack_draft_tokens(raw: &[u8], depth: u32) -> Result<Vec<i32>, String> {
        let line = CACHE_LINE as usize;
        if raw.len() < (depth as usize) * line {
            return Err(format!(
                "MTP draft_tok_out_slab short download: {} < {}",
                raw.len(),
                (depth as usize) * line
            ));
        }
        let mut out = Vec::with_capacity(depth as usize);
        for d in 0..(depth as usize) {
            let off = d * line;
            out.push(i32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]));
        }
        Ok(out)
    }
}

/// Control-slab layout carried by a planned or compiled MTP program.
#[derive(Clone, Debug)]
pub(crate) enum MtpProgramCtrl {
    /// Shared `Prime(1..=3)` + `DraftChain(1..=3)` layout at front of `scratch_base`.
    Standard(MtpCtrlLayout),
    /// Dedicated wide `PrimeBatch` or zero-copy `PrimeFromHbm` layout.
    PrimeOnly(MtpPrimeCtrlLayout),
    /// `BatchDraftChain` over 2 to 4 lanes.
    Batch(MtpBatchCtrlLayout),
}

impl MtpProgramCtrl {
    pub(crate) fn standard(&self) -> Result<&MtpCtrlLayout, String> {
        match self {
            Self::Standard(c) => Ok(c),
            Self::PrimeOnly(_) => Err("expected Standard MtpCtrlLayout, found PrimeOnly".into()),
            Self::Batch(_) => Err("expected Standard MtpCtrlLayout, found Batch".into()),
        }
    }

    pub(crate) fn prime_only(&self) -> Result<&MtpPrimeCtrlLayout, String> {
        match self {
            Self::PrimeOnly(c) => Ok(c),
            Self::Standard(_) => Err("expected PrimeOnly MtpPrimeCtrlLayout, found Standard".into()),
            Self::Batch(_) => Err("expected PrimeOnly MtpPrimeCtrlLayout, found Batch".into()),
        }
    }

    pub(crate) fn batch(&self) -> Result<&MtpBatchCtrlLayout, String> {
        match self {
            Self::Batch(c) => Ok(c),
            _ => Err("expected MtpBatchCtrlLayout, found the layout of a single lane".into()),
        }
    }
}

/// Prepared reusable MTP program (`Prime`, `PrimeBatch`, `PrimeFromHbm`, unified `DraftChain`, or
/// `BatchDraftChain` over 2 to 4 lanes)
/// on rank `N - 1`.
pub(crate) struct CachedMtpProgram {
    pub ctrl: MtpProgramCtrl,
    pub dags: Vec<PreparedDag>,
}

impl CachedMtpProgram {
    pub(crate) fn release(self, session: &mut DagSession) -> Result<(), Box<dyn std::error::Error>> {
        release(session, self.dags)
    }
}

/// One sequential unit in a planned MTP program (`Plain` DAG or routed [`WideMtpSchedule`]).
pub(crate) enum MtpDecodeUnit {
    Plain(JoinedNodeGroup),
    WideMtp {
        layer_idx: usize,
        rows: u32,
        x_block_in: Span,
        x_post_attn: Span,
        x_out: Span,
        scratch: Span,
    },
}

/// Pure offline/live MTP program plan (`Plain` + optional `WideMtp` units per `Prime` or draft depth).
pub(crate) struct PlannedMtpProgram {
    pub ctrl: MtpProgramCtrl,
    pub units: Vec<MtpDecodeUnit>,
}
