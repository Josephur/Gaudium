//! Priming of the drafter's caches over many rows: control words, work memory and the one DAG.

use super::mtp_step::{emit_one_mtp_step_into, MtpStepOutput};
use super::stage_compile::ProbeLauncher;
use super::stage_plan::PinnedLauncher;
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::fp8_linear::{fanout_scratch_bytes, linear_scratch_bytes};
use crate::engine::nemochonk::cards::stage_loader::StageArenaPlan;
use crate::engine::nemochonk::sparse::{DsaGeometry, DSA_HEAD_DIM, DSA_IDX_HEAD_DIM};
use crate::engine::nemochonk::spec::NemoChonkSpec;
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::packets::dag::Node;
use g2cf_exec::tpc::KernelSpec;
use std::collections::BTreeSet;

/// Canonical power-of-two widths cached for wide host-uploaded [`super::mtp::MtpProgramKind::PrimeBatch`]
/// (fallback when `prime_tokens.len() > MTP_CACHE_MAX_DEPTH`, e.g. PromptLookup bursts or 1-card
/// last-tile tails). Descending order so callers pick the widest chunk fitting available scratch.
pub(crate) const MTP_PRIME_BATCH_WIDTHS: &[u32] = &[256, 128, 64, 16, 4];

/// Fixed HBM control layout for wide single-layer MTP priming:
/// - `PrimeBatch { rows }`: host uploads `[s_toks | s_cur_4 | s_h_in]` in one contiguous transfer.
/// - `PrimeFromHbm { rows, h_in_addr, work_base_addr }`: host uploads ONLY `[s_toks | s_cur_4]`
///   (`~4.2 KiB` for 1,024 rows); `s_h_in` reads normalized hidden states directly from `s_hall`
///   in HBM with zero D2H and zero H2D hidden-state traffic.
#[derive(Clone, Debug)]
pub(crate) struct MtpPrimeCtrlLayout {
    pub masked: bool,
    pub dim: u32,
    pub rows: u32,
    pub upload_slab: Span,
    pub cur_off: usize,
    pub h_off: Option<usize>,
    pub s_toks: Span,
    pub s_cur_4: Span,
    pub s_h_in: Span,
    pub work_base: Span,
}

impl MtpPrimeCtrlLayout {
    /// Allocates a host-uploaded batch prime layout (`[s_toks | s_cur_4 | s_h_in]`) at the front
    /// of `scratch_base`, returning disjoint `work_base` for intermediate prime tensors.
    // TODO(rusty-bends-overhaul): `upload_slab` and `work_base` partition `scratch_base` with
    // 128-byte alignment and zero overlap, and `rows * dim * 2` fits without overflow.
    pub(crate) fn allocate_batch(
        scratch_base: Span,
        dim: u32,
        rows: u32,
    ) -> Result<Self, String> {
        if rows == 0 || dim == 0 {
            return Err(format!("MTP PrimeBatch invalid dim={dim} rows={rows}"));
        }
        let line = CACHE_LINE as usize;
        let toks_raw = u64::from(rows)
            .checked_mul(4)
            .ok_or("MTP PrimeBatch toks byte overflow")?;
        let cur_off = (toks_raw as usize).next_multiple_of(line);
        let h_off = cur_off
            .checked_add(line)
            .ok_or("MTP PrimeBatch h_off overflow")?;
        let h_raw = u64::from(rows)
            .checked_mul(u64::from(dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or("MTP PrimeBatch h byte overflow")?;
        let h_aligned = (h_raw as usize).next_multiple_of(line);
        let slab_bytes = h_off
            .checked_add(h_aligned)
            .ok_or("MTP PrimeBatch slab overflow")? as u64;
        let mut sc = ScratchBump::new(scratch_base);
        let upload_slab = sc.alloc(slab_bytes)?;
        let s_toks = upload_slab
            .subspan(0, toks_raw)
            .map_err(|e| format!("mtp batch s_toks: {e}"))?;
        let s_cur_4 = upload_slab
            .subspan(cur_off as u64, 4)
            .map_err(|e| format!("mtp batch s_cur_4: {e}"))?;
        let s_h_in = upload_slab
            .subspan(h_off as u64, h_raw)
            .map_err(|e| format!("mtp batch s_h_in: {e}"))?;
        let work_base = sc.remaining_span()?;
        Ok(Self {
            masked: false,
            dim,
            rows,
            upload_slab,
            cur_off,
            h_off: Some(h_off),
            s_toks,
            s_cur_4,
            s_h_in,
            work_base,
        })
    }

    /// Allocates a zero-copy HBM prime layout reading `s_h_in` directly from `h_in_addr` inside
    /// `scratch_base` and carving `[s_toks | s_cur_4]` + transient work strictly inside the
    /// disjoint `[work_base_addr, scratch_end)` tail.
    // TODO(rusty-bends-overhaul): `s_h_in`, `upload_slab`, and `work_base` all lie within
    // `scratch_base`, are cache-line aligned, and are pairwise disjoint so priming never aliases
    // or overwrites the live `s_hall` hidden-state buffer.
    pub(crate) fn allocate_from_hbm(
        scratch_base: Span,
        dim: u32,
        rows: u32,
        h_in_addr: u64,
        work_base_addr: u64,
    ) -> Result<Self, String> {
        if rows == 0 || dim == 0 {
            return Err(format!("MTP PrimeFromHbm invalid dim={dim} rows={rows}"));
        }
        let h_bytes = u64::from(rows)
            .checked_mul(u64::from(dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or("MTP PrimeFromHbm h_bytes overflow")?;
        let sc_start = scratch_base.address();
        let sc_end = sc_start
            .checked_add(scratch_base.bytes())
            .ok_or("MTP PrimeFromHbm scratch end overflow")?;
        let h_end = h_in_addr
            .checked_add(h_bytes)
            .ok_or("MTP PrimeFromHbm h_in end overflow")?;
        if h_in_addr < sc_start || h_end > sc_end {
            return Err(format!(
                "MTP PrimeFromHbm h_in [{h_in_addr:#x}, {h_end:#x}) outside scratch [{sc_start:#x}, {sc_end:#x})"
            ));
        }
        if work_base_addr < sc_start || work_base_addr >= sc_end {
            return Err(format!(
                "MTP PrimeFromHbm work_base {work_base_addr:#x} outside scratch [{sc_start:#x}, {sc_end:#x})"
            ));
        }
        let s_h_in = scratch_base
            .subspan(h_in_addr - sc_start, h_bytes)
            .map_err(|e| format!("mtp hbm s_h_in: {e}"))?;
        let work_region = scratch_base
            .subspan(work_base_addr - sc_start, sc_end - work_base_addr)
            .map_err(|e| format!("mtp hbm work_region: {e}"))?;
        Self::allocate_from_spans(dim, rows, s_h_in, work_region)
    }

    /// Allocates a zero-copy HBM prime layout from explicit `s_h_in` and disjoint `work_region`
    /// spans (shared by cached `PrimeFromHbm` and one-shot arbitrary prompt-tail priming).
    // TODO(rusty-bends-overhaul): `s_h_in` covers at least `rows * dim * 2` bytes and is strictly
    // disjoint from `work_region`, so `upload_slab` and `work_base` cannot alias `s_h_in`.
    pub(crate) fn allocate_from_spans(
        dim: u32,
        rows: u32,
        s_h_in: Span,
        work_region: Span,
    ) -> Result<Self, String> {
        if rows == 0 || dim == 0 {
            return Err(format!("MTP PrimeFromHbm invalid dim={dim} rows={rows}"));
        }
        let h_bytes = u64::from(rows)
            .checked_mul(u64::from(dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or("MTP PrimeFromHbm h_bytes overflow")?;
        if s_h_in.bytes() < h_bytes {
            return Err(format!(
                "MTP PrimeFromHbm s_h_in bytes {} < required {h_bytes}",
                s_h_in.bytes()
            ));
        }
        let s_h_sub = s_h_in
            .subspan(0, h_bytes)
            .map_err(|e| format!("mtp hbm s_h_in subspan: {e}"))?;
        if s_h_sub.overlaps(work_region) {
            return Err(format!(
                "MTP PrimeFromHbm s_h_in ({:#x}+{}) overlaps work_region ({:#x}+{})",
                s_h_sub.address(),
                s_h_sub.bytes(),
                work_region.address(),
                work_region.bytes()
            ));
        }
        let line = CACHE_LINE as usize;
        let toks_raw = u64::from(rows)
            .checked_mul(4)
            .ok_or("MTP PrimeFromHbm toks byte overflow")?;
        let cur_off = (toks_raw as usize).next_multiple_of(line);
        let slab_bytes = cur_off
            .checked_add(line)
            .ok_or("MTP PrimeFromHbm slab overflow")? as u64;
        let mut sc = ScratchBump::new(work_region);
        let upload_slab = sc.alloc(slab_bytes)?;
        let s_toks = upload_slab
            .subspan(0, toks_raw)
            .map_err(|e| format!("mtp hbm s_toks: {e}"))?;
        let s_cur_4 = upload_slab
            .subspan(cur_off as u64, 4)
            .map_err(|e| format!("mtp hbm s_cur_4: {e}"))?;
        let work_base = sc.remaining_span()?;
        Ok(Self {
            masked: false,
            dim,
            rows,
            upload_slab,
            cur_off,
            h_off: None,
            s_toks,
            s_cur_4,
            s_h_in: s_h_sub,
            work_base,
        })
    }

    /// Validates and packs ONLY `(prime_tokens, base_pos)` for zero-copy `PrimeFromHbm`.
    // TODO(rusty-bends-overhaul): only a staged writer may accept a shorter non-empty prefix,
    // `base_pos + rows <= max_ctx`, `base_pos <= u32::MAX`, and every token in `0..vocab_size`.
    pub(crate) fn pack_tokens_only(
        &self,
        base_pos: u64,
        max_ctx: u64,
        vocab_size: u64,
        prime_tokens: &[i32],
    ) -> Result<Vec<u8>, String> {
        if self.h_off.is_some() {
            return Err("pack_tokens_only called on host-uploaded PrimeBatch layout".into());
        }
        if prime_tokens.is_empty() || prime_tokens.len() > self.rows as usize
            || (!self.masked && prime_tokens.len() != self.rows as usize)
        {
            return Err(format!(
                "MTP PrimeFromHbm tokens len {} != rows {}",
                prime_tokens.len(),
                self.rows
            ));
        }
        let end_pos = base_pos
            .checked_add(prime_tokens.len() as u64)
            .ok_or("MTP PrimeFromHbm pos overflow")?;
        if end_pos > max_ctx {
            return Err(format!(
                "MTP PrimeFromHbm end_pos {end_pos} exceeds max_ctx {max_ctx}"
            ));
        }
        if base_pos > u64::from(u32::MAX) {
            return Err(format!("MTP PrimeFromHbm base_pos {base_pos} overflows u32"));
        }
        let mut buf = vec![0u8; self.upload_slab.bytes() as usize];
        for (i, &tok) in prime_tokens.iter().enumerate() {
            if tok < 0 || (tok as u64) >= vocab_size {
                return Err(format!(
                    "MTP PrimeFromHbm token[{i}]={tok} out of 0..{vocab_size}"
                ));
            }
            buf[i * 4..(i + 1) * 4].copy_from_slice(&tok.to_le_bytes());
        }
        // The staged writer sees the leading zero as its cursor. Its commit reads all three words.
        let pos_off = self.cur_off + if self.masked { 4 } else { 0 };
        buf[pos_off..pos_off + 4].copy_from_slice(&(base_pos as u32).to_le_bytes());
        if self.masked {
            buf[pos_off + 4..pos_off + 8].copy_from_slice(&(prime_tokens.len() as u32).to_le_bytes());
        }
        Ok(buf)
    }

    /// Validates and packs `(prime_tokens, base_pos, prime_h_bf16)` for `PrimeBatch`.
    // TODO(rusty-bends-overhaul): enforces `prime_tokens.len() == self.rows`,
    // `prime_h_bf16.len() == self.rows * self.dim`, `base_pos + rows <= max_ctx`, and every token
    // in `0..vocab_size`.
    pub(crate) fn pack_batch(
        &self,
        base_pos: u64,
        max_ctx: u64,
        vocab_size: u64,
        prime_tokens: &[i32],
        prime_h_bf16: &[u16],
    ) -> Result<Vec<u8>, String> {
        let Some(h_off) = self.h_off else {
            return Err("pack_batch called on zero-copy PrimeFromHbm layout".into());
        };
        if prime_tokens.len() != self.rows as usize {
            return Err(format!(
                "MTP PrimeBatch tokens len {} != rows {}",
                prime_tokens.len(),
                self.rows
            ));
        }
        let expected_h = (self.rows as usize)
            .checked_mul(self.dim as usize)
            .ok_or("MTP PrimeBatch h len overflow")?;
        if prime_h_bf16.len() != expected_h {
            return Err(format!(
                "MTP PrimeBatch prime_h len {} != {}",
                prime_h_bf16.len(),
                expected_h
            ));
        }
        let end_pos = base_pos
            .checked_add(u64::from(self.rows))
            .ok_or("MTP PrimeBatch pos overflow")?;
        if end_pos > max_ctx {
            return Err(format!(
                "MTP PrimeBatch end_pos {end_pos} exceeds max_ctx {max_ctx}"
            ));
        }
        if base_pos > u64::from(u32::MAX) {
            return Err(format!("MTP PrimeBatch base_pos {base_pos} overflows u32"));
        }
        let mut buf = vec![0u8; self.upload_slab.bytes() as usize];
        for (i, &tok) in prime_tokens.iter().enumerate() {
            if tok < 0 || (tok as u64) >= vocab_size {
                return Err(format!(
                    "MTP PrimeBatch token[{i}]={tok} out of 0..{vocab_size}"
                ));
            }
            buf[i * 4..(i + 1) * 4].copy_from_slice(&tok.to_le_bytes());
        }
        buf[self.cur_off..self.cur_off + 4]
            .copy_from_slice(&(base_pos as u32).to_le_bytes());
        for (dst, &v) in buf[h_off..h_off + prime_h_bf16.len() * 2]
            .chunks_exact_mut(2)
            .zip(prime_h_bf16)
        {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        Ok(buf)
    }
}

/// Exact aligned HBM scratch bytes needed by one single-layer `PrimeOnly` step for `rows` rows,
/// including `MtpPrimeCtrlLayout::upload_slab` (`include_h_in_slab = true` for `PrimeBatch`,
/// `false` for zero-copy `PrimeFromHbm`).
// TODO(rusty-bends-overhaul): sum matches every `ScratchBump::alloc`/`take` executed by
// `MtpPrimeCtrlLayout` + `emit_one_mtp_step_into(..., MtpStepOutput::PrimeOnly)` for 1-layer MTP.
pub(crate) fn mtp_prime_only_bytes_needed(
    dim: u32,
    mtp_geom: DsaGeometry,
    weights_proj_pad_rows: u32,
    rows: u32,
    include_h_in_slab: bool,
    drafter_fp8: bool,
) -> Option<u64> {
    if rows == 0 || dim == 0 {
        return None;
    }
    let align = |n: u64| n.checked_add(CACHE_LINE - 1).map(|v| (v / CACHE_LINE) * CACHE_LINE);
    let take = |w: u32, r: u32, el: u64| -> Option<u64> {
        u64::from(w).checked_mul(u64::from(r))?.checked_mul(el).and_then(align)
    };
    let mut total = align(u64::from(rows).checked_mul(4)?)?.checked_add(CACHE_LINE)?;
    if include_h_in_slab {
        total = total.checked_add(take(dim, rows, 2)?)?;
    }
    // Embed + e_n + h_n + r0 + h_attn + qin (6 * d) + cat (2 * d) BF16 rows, aligned per span,
    // plus one extra cache line for alignment slack between `upload_slab` and `work_base`.
    for _ in 0..6 {
        total = total.checked_add(take(dim, rows, 2)?)?;
    }
    total = total.checked_add(take(dim.checked_mul(2)?, rows, 2)?)?;
    total = total.checked_add(CACHE_LINE)?;
    if drafter_fp8 {
        total = total.checked_add(linear_scratch_bytes(rows, dim.checked_mul(2)?, dim))?;
        total = total.checked_add(fanout_scratch_bytes(rows, dim, &[DSA_HEAD_DIM, DSA_HEAD_DIM]))?;
    }
    // Indexer prep + KV write temporaries.
    let h_idx = mtp_geom.idx_heads;
    let q_el = if mtp_geom.is_fp8_indexer() { 1u64 } else { 2u64 };
    total = total.checked_add(take(h_idx.checked_mul(DSA_IDX_HEAD_DIM)?, rows, 2)?)?;
    total = total.checked_add(take(DSA_IDX_HEAD_DIM, rows, 2)?)?;
    total = total.checked_add(take(weights_proj_pad_rows, rows, 2)?)?;
    total = total.checked_add(take(DSA_IDX_HEAD_DIM, h_idx.checked_mul(rows)?, q_el)?)?;
    total = total.checked_add(take(64, rows, 4)?)?;
    total = total.checked_add(take(DSA_HEAD_DIM, rows, 2)?)?;
    total = total.checked_add(take(DSA_HEAD_DIM, rows, 2)?)?;
    Some(total)
}

/// Largest chunk row count in `1..=max_rows` whose single-layer `PrimeOnly` scratch fits inside
/// `avail_bytes` (returns `0` if even 1 row cannot fit).
pub(crate) fn mtp_prime_max_rows_for_scratch(
    dim: u32,
    mtp_geom: DsaGeometry,
    weights_proj_pad_rows: u32,
    avail_bytes: u64,
    max_rows: u32,
    include_h_in_slab: bool,
    drafter_fp8: bool,
) -> u32 {
    if max_rows == 0 {
        return 0;
    }
    if mtp_prime_only_bytes_needed(
        dim,
        mtp_geom,
        weights_proj_pad_rows,
        max_rows,
        include_h_in_slab,
        drafter_fp8,
    )
    .is_some_and(|need| need <= avail_bytes)
    {
        return max_rows;
    }
    let mut lo = 0u32;
    let mut hi = max_rows;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if mtp_prime_only_bytes_needed(
            dim,
            mtp_geom,
            weights_proj_pad_rows,
            mid,
            include_h_in_slab,
            drafter_fp8,
        )
        .is_some_and(|need| need <= avail_bytes)
        {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Plans ONE single fused single-layer KV+indexer `PrimeOnly` DAG (`Embed + RMSNorm + row_cat +
/// mtp.linear + attention_norm + indexer prep + wk/wv + kv_write`) reading `s_h_in` directly from
/// HBM or a host-uploaded batch slab. Shared across cached `PrimeFromHbm`, cached `PrimeBatch`,
/// one-shot arbitrary prompt tails, and uncached `run_mtp_batch` (`!compute_logits`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_mtp_prime_only_dag(
    launcher: &dyn PinnedLauncher,
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    bound_lane: &BoundLaneState,
    mtp_geom: DsaGeometry,
    ctrl: &MtpPrimeCtrlLayout,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<(Vec<Node>, Vec<Span>), String> {
    let (_, mp) = arena
        .mtp
        .as_ref()
        .ok_or("plan_mtp_prime_only_dag requires MTP on stage")?;
    if mp.layers.len() != 1 {
        return Err(format!(
            "plan_mtp_prime_only_dag requires single-layer MTP, got {} layers",
            mp.layers.len()
        ));
    }
    let mut units = Vec::new();
    let mut nodes = Vec::new();
    let mut reuse = Vec::new();
    let mut seen = BTreeSet::new();
    let _ = emit_one_mtp_step_into(
        launcher,
        spec,
        arena,
        arena_base,
        None,
        &[],
        &[],
        bound_lane,
        mtp_geom,
        &[],
        ctrl.work_base,
        ctrl.rows,
        0,
        ctrl.s_toks,
        ctrl.s_h_in,
        ctrl.s_cur_4,
        None,
        None,
        MtpStepOutput::PrimeOnly,
        false,
        &mut units,
        &mut nodes,
        &mut reuse,
        &mut seen,
        on_pinned,
    )?;
    if !units.is_empty() {
        return Err("internal: PrimeOnly unexpectedly emitted non-Plain units".into());
    }
    Ok((nodes, reuse))
}

/// Discovers the pinned kernels and reused KV/indexer cache spans required by a one-shot
/// single-layer `PrimeOnly` DAG without touching the card.
pub(crate) fn probe_mtp_prime_only_dag(
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    bound_lane: &BoundLaneState,
    mtp_geom: DsaGeometry,
    ctrl: &MtpPrimeCtrlLayout,
) -> Result<(Vec<(&'static str, KernelSpec<'static>)>, Vec<Span>), String> {
    let probe = ProbeLauncher::new()?;
    let mut to_stage = Vec::new();
    let mut staged_seen = BTreeSet::new();
    let (_nodes, reuse) = plan_mtp_prime_only_dag(
        &probe,
        spec,
        arena,
        arena_base,
        bound_lane,
        mtp_geom,
        ctrl,
        &mut |pin| {
            if staged_seen.insert(pin.file) {
                to_stage.push((pin.file, pin.spec));
            }
            Ok(())
        },
    )?;
    Ok((to_stage, reuse))
}
