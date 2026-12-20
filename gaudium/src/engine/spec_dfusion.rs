//! The Wave DFlash2 proposal handoff. Only the original speculative
//! verifier commits tokens. All host corrections precede verification.
use super::{
    read_i32s, write_i32s, Instant, ModelFamily, Qwen3Engine, Qwen3GenParams, SpecMethod, KV_CHUNK,
};

/// Fixed block geometry for the single-lane dense Qwen3-family Wave DFlash2 DFusion handoff
/// (1 verified anchor + 7 draft tokens).
pub(super) const K: u64 = 7;
const BLOCK: usize = (K + 1) as usize;

pub(super) struct BlockTap<'a> {
    tap: &'a crate::dfusion::Tap,
    vocab: u32,
}

// TODO(rusty-bends-overhaul): a host rewrite requires the previous
// verify step to finish. Passive capture keeps the existing pipeline.
pub(super) fn queue_depth(host_rewrite: bool, needs_sync: bool) -> usize {
    if host_rewrite || needs_sync {
        1
    } else {
        2
    }
}

// TODO(rusty-bends-overhaul): prove that DFlash2 DFusion only activates on single-lane dense
// Qwen3-family fixed-K=7 runs without lookup rows, with exact 8-word sp_ids0/sp_ids1 buffers
// and a non-empty u32-representable vocabulary.
#[derive(Clone, Copy)]
struct Geometry<'a> {
    lanes: usize,
    family: ModelFamily,
    is_moe: bool,
    draft_k: &'a [u64],
    widths: &'a [u64],
    force_draft_k: Option<u64>,
    spec_k: Option<u64>,
    dflash2_block: Option<u64>,
    lookup_rows: u64,
    has_other_drafter: bool,
    sp_ids0_bytes: u64,
    sp_ids1_bytes: u64,
    stage_io_bytes: usize,
    vocab: u64,
    drafter_vocab: Option<u64>,
}

impl Geometry<'_> {
    fn validate(self) -> Result<u32, String> {
        let Self {
            lanes,
            family,
            is_moe,
            draft_k,
            widths,
            force_draft_k,
            spec_k,
            dflash2_block,
            lookup_rows,
            has_other_drafter,
            sp_ids0_bytes,
            sp_ids1_bytes,
            stage_io_bytes,
            vocab,
            drafter_vocab,
        } = self;
        if lanes != 1 {
            return Err(format!(
                "DFusion DFlash2 requires a single-lane engine (got {lanes} lanes)"
            ));
        }
        if !matches!(family, ModelFamily::Qwen3 | ModelFamily::Qwen35Dense) || is_moe {
            return Err("DFusion DFlash2 requires a dense Qwen3-family target".into());
        }
        if has_other_drafter {
            return Err("DFusion DFlash2 cannot combine with another speculative drafter".into());
        }
        if dflash2_block != Some(BLOCK as u64) {
            return Err(format!(
                "DFusion DFlash2 requires an {}-row DFlash2 block (got {dflash2_block:?})",
                BLOCK
            ));
        }
        if lookup_rows != 0 {
            return Err(format!(
                "DFusion DFlash2 does not allow prompt-lookup rows (got {lookup_rows})"
            ));
        }
        if draft_k != [K] || widths != [BLOCK as u64, 1] {
            return Err(format!(
                "DFusion DFlash2 requires fixed K={} (got draft_k={draft_k:?}, widths={widths:?})",
                K
            ));
        }
        if force_draft_k.is_some_and(|k| k != K) || spec_k.is_some_and(|k| k != K) {
            return Err(format!(
                "DFusion DFlash2 requires fixed K={} without a conflicting width override",
                K
            ));
        }
        let want_bytes = (BLOCK as u64) * 4;
        if sp_ids0_bytes != want_bytes || sp_ids1_bytes != want_bytes {
            return Err(format!(
            "DFusion DFlash2 sp_ids buffers must hold exactly {} bytes (got {sp_ids0_bytes}, {sp_ids1_bytes})",
            want_bytes
        ));
        }
        if stage_io_bytes < BLOCK * 4 {
            return Err(format!(
            "DFusion DFlash2 staging buffer ({stage_io_bytes} bytes) too small for an {}-row block",
            BLOCK
        ));
        }
        let vocab_u32 = u32::try_from(vocab)
            .map_err(|_| format!("DFusion DFlash2 vocabulary {vocab} exceeds u32"))?;
        if !(2..=i32::MAX as u32).contains(&vocab_u32) || drafter_vocab != Some(vocab) {
            return Err(
                "DFusion DFlash2 requires matching target and draft vocabularies that fit i32 IDs"
                    .into(),
            );
        }
        Ok(vocab_u32)
    }
}
impl<'a> BlockTap<'a> {
    /// Do all admission checks before the first verify launch.
    pub(super) fn attach(
        eng: &Qwen3Engine,
        params: &'a Qwen3GenParams,
        first: i32,
    ) -> Result<Option<Self>, String> {
        let Some(tap) = params.dfusion.as_ref() else {
            return Ok(None);
        };
        let rt = eng
            .specdec
            .as_ref()
            .ok_or("DFusion requires a speculative runtime")?;
        if !matches!(rt.cfg.method, SpecMethod::DFlash2 { .. }) {
            return Ok(None);
        }
        let vocab = Geometry {
            lanes: eng.lanes(),
            family: eng.spec.family,
            is_moe: eng.spec.is_moe(),
            draft_k: &rt.cfg.draft_k,
            widths: &rt.widths,
            force_draft_k: params.force_draft_k,
            spec_k: params.spec_k,
            dflash2_block: rt.dflash2.as_ref().map(|d| d.cfg.block),
            lookup_rows: rt.lookup_rows(),
            has_other_drafter: rt.drafter.is_some()
                || rt.mtp.is_some()
                || rt.tree.is_some()
                || rt.layer_skip.is_some(),
            sp_ids0_bytes: rt.act_specs.get("sp_ids0").copied().unwrap_or(0),
            sp_ids1_bytes: rt.act_specs.get("sp_ids1").copied().unwrap_or(0),
            stage_io_bytes: eng.stage_io.as_slice().len(),
            vocab: eng.spec.vocab,
            drafter_vocab: rt.dflash2.as_ref().map(|d| d.cfg.vocab),
        }
        .validate()?;
        check_tokens(&[first], vocab)?;
        Ok(Some(Self { tap, vocab }))
    }

    pub(super) fn active(&self) -> bool {
        self.tap.active
    }

    /// The initial proposal is still on the host. Record its anchor once
    /// and adjust it before the ordinary first H2D transfer.
    pub(super) fn first(
        &self,
        ids: &mut [i32],
        anchor: i32,
        width: Option<u64>,
    ) -> Result<(), String> {
        self.tap.block_committed(&[anchor], 0, 0);
        let Some(k) = width else { return Ok(()) };
        if let Some(len) = step_len(k, ids.len())? {
            if self.tap.due(0) {
                let began = Instant::now();
                propose_checked(
                    &mut ids[..len],
                    anchor,
                    self.vocab,
                    self.active(),
                    |block| self.tap.block_proposals(block, self.vocab, 0),
                )?;
                self.tap.charge(began.elapsed());
            }
        }
        Ok(())
    }

    pub(super) fn commit(&self, ids: &[i32], drafts: usize, accepted: usize) -> Result<(), String> {
        check_tokens(ids, self.vocab)?;
        self.tap.block_committed(ids, drafts, accepted);
        Ok(())
    }
}

fn token_in_range(id: i32, vocab: u32) -> bool {
    id >= 0 && (id as u32) < vocab
}

// TODO(rusty-bends-overhaul): every token crossing into DFusion (anchors, proposals, commits)
// must be nonnegative and strictly below the bound target vocabulary.
fn check_tokens(ids: &[i32], vocab: u32) -> Result<(), String> {
    if let Some((i, &id)) = ids
        .iter()
        .enumerate()
        .find(|(_, &id)| !token_in_range(id, vocab))
    {
        return Err(format!(
            "DFusion DFlash2: token id {id} at index {i} outside [0, {vocab})"
        ));
    }
    Ok(())
}

// TODO(rusty-bends-overhaul): every DFlash2 proposal block must have exact length 8
// (verified width + anchor), in-range nonnegative IDs, and anchor equal to the last emitted token.
fn check_block(ids: &[i32], expected_anchor: i32, vocab: u32) -> Result<(), String> {
    if ids.len() != BLOCK {
        return Err(format!(
            "DFusion DFlash2: expected {}-row block, got {}",
            BLOCK,
            ids.len()
        ));
    }
    if !token_in_range(expected_anchor, vocab) {
        return Err(format!(
            "DFusion DFlash2: last emitted anchor {expected_anchor} outside [0, {vocab})"
        ));
    }
    check_tokens(ids, vocab)?;
    if ids[0] != expected_anchor {
        return Err(format!(
            "DFusion DFlash2: block anchor {} lost alignment with last emitted token {expected_anchor}",
            ids[0]
        ));
    }
    Ok(())
}

// TODO(rusty-bends-overhaul): prove every DFusion DFlash2 sp_ids read/write is bounded by
// min(verified_k + 1, blk) and only invokes the 8-row proposal handoff when k == 7 and blk == 8.
fn step_len(verified_k: u64, blk: usize) -> Result<Option<usize>, String> {
    let rows = verified_k
        .checked_add(1)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("DFusion DFlash2: verified width overflow ({verified_k})"))?;
    if rows > blk {
        return Err(format!(
            "DFusion DFlash2: verified rows {rows} exceed block capacity {blk}"
        ));
    }
    if verified_k == 0 {
        // End-of-context 1-row fallback (anchor only): never read/write beyond verified width
        // plus anchor (1 row), and skip the 8-row block proposal hook.
        return Ok(None);
    }
    if verified_k != K || rows != BLOCK || blk != BLOCK {
        return Err(format!(
            "DFusion DFlash2: expected fixed K={} (rows={}, blk={}), got K={verified_k} (rows={rows}, blk={blk})",
            K, BLOCK, BLOCK
        ));
    }
    Ok(Some(rows))
}

// TODO(rusty-bends-overhaul): prove initial sp_ids writes never exceed verified_k + 1 or blk.
pub(super) fn write_len(verified_k: u64, blk: usize) -> Result<usize, String> {
    match step_len(verified_k, blk)? {
        Some(len) => Ok(len),
        None => Ok(1),
    }
}

// TODO(rusty-bends-overhaul): prove step 0's planned verify width matches the decode loop's
// fixed-K=7 room/area decision before writing sp_ids or calling block_proposals.
pub(super) fn first_step_k(
    budget_remaining: u64,
    cancelled: bool,
    max_ctx: u64,
    cursor: u64,
    max_chunks: u64,
    row_area: u64,
) -> Option<u64> {
    if cancelled || budget_remaining == 0 || max_chunks == 0 {
        return None;
    }
    let room = crate::verified::ds_step_room(max_ctx.saturating_sub(cursor), false);
    if room == 0 {
        return None;
    }
    let nch = cursor
        .saturating_add(BLOCK as u64)
        .div_ceil(KV_CHUNK)
        .clamp(1, max_chunks);
    let in_area = crate::verified::ds_step_in_area(BLOCK as u64, nch, row_area);
    Some(if K < room && in_area { K } else { 0 })
}

// TODO(rusty-bends-overhaul): prove that block_proposals preserves length 8, anchor alignment,
// nonnegative in-range IDs, leaves capture-only proposals bit-identical, and only requests H2D
// writeback for an active tap whose draft suffix actually changed.
fn propose_checked(
    ids: &mut [i32],
    expected_anchor: i32,
    vocab: u32,
    active: bool,
    propose: impl FnOnce(&mut [i32]) -> Result<bool, String>,
) -> Result<bool, String> {
    check_block(ids, expected_anchor, vocab)?;
    let mut candidate = [0i32; BLOCK];
    candidate.copy_from_slice(ids);
    // Stage mutations separately. Even a callback error after a partial
    // rewrite must leave the block owned by the verifier untouched.
    let reported_changed = propose(&mut candidate)?;
    check_block(&candidate, expected_anchor, vocab)?;
    let mutated = ids != &candidate[..];
    if !active && (reported_changed || mutated) {
        return Err("DFusion DFlash2: capture-only tap attempted to modify proposals".into());
    }
    if mutated && !reported_changed {
        return Err(
            "DFusion DFlash2: active tap modified proposals while reporting unchanged".into(),
        );
    }
    if mutated {
        ids.copy_from_slice(&candidate);
    }
    Ok(mutated)
}

// TODO(rusty-bends-overhaul): prove a pipelined DFlash2 next-block readback only occurs for a
// capture-only tap on the single immediate successor step and opposite parity buffer after its
// producer completed, before any step that overwrites that parity buffer is enqueued.
pub(super) fn check_pipelined_next(
    active: bool,
    remaining_flights: usize,
    prev_step: u64,
    prev_p: usize,
    next_step: u64,
    next_p: usize,
    next_pending: bool,
) -> Result<bool, String> {
    if active {
        return Err("DFusion DFlash2: active tap cannot overlap in-flight steps".into());
    }
    if remaining_flights != 1 {
        return Err(format!(
            "DFusion DFlash2: expected 1 remaining pipelined flight, found {remaining_flights}"
        ));
    }
    let expected_step = prev_step
        .checked_add(1)
        .ok_or_else(|| "DFusion DFlash2: step counter overflow".to_string())?;
    let expected_p = crate::verified::ln_lane_parity_next(prev_p as u64) as usize;
    if next_step != expected_step || next_p != expected_p {
        return Err(format!(
            "DFusion DFlash2: pipeline step/parity mismatch (prev step={prev_step} p={prev_p}, next step={next_step} p={next_p})"
        ));
    }
    Ok(next_pending)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn handoff(
    eng: &mut Qwen3Engine,
    df2_f: &BlockTap<'_>,
    ids_addr: u64,
    verified_k: u64,
    blk: usize,
    expected_anchor: i32,
    step: u64,
    allow_write: bool,
) -> Result<(), String> {
    let Some(len) = step_len(verified_k, blk)? else {
        return Ok(());
    };
    if !df2_f.tap.due(step) {
        return Ok(());
    }
    let began = Instant::now();
    let mut ids = read_i32s(eng, ids_addr, len)?;
    let write_back = propose_checked(
        &mut ids,
        expected_anchor,
        df2_f.vocab,
        df2_f.tap.active,
        |block| df2_f.tap.block_proposals(block, df2_f.vocab, step),
    )?;
    if write_back {
        if !allow_write {
            return Err("DFusion DFlash2: writeback requested on a read-only handoff".into());
        }
        write_i32s(eng, &[(ids_addr, &ids[..len])])?;
    }
    df2_f.tap.charge(began.elapsed());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geometry_rejects_conflicting_widths_and_unsafe_buffers() {
        let valid = Geometry {
            lanes: 1,
            family: ModelFamily::Qwen3,
            is_moe: false,
            draft_k: &[7],
            widths: &[8, 1],
            force_draft_k: None,
            spec_k: None,
            dflash2_block: Some(8),
            lookup_rows: 0,
            has_other_drafter: false,
            sp_ids0_bytes: 32,
            sp_ids1_bytes: 32,
            stage_io_bytes: 32,
            vocab: 151_936,
            drafter_vocab: Some(151_936),
        };
        for family in [ModelFamily::Qwen3, ModelFamily::Qwen35Dense] {
            for (force_draft_k, spec_k) in [
                (None, None),
                (Some(7), None),
                (None, Some(7)),
                (Some(7), Some(7)),
            ] {
                assert_eq!(
                    Geometry {
                        family,
                        force_draft_k,
                        spec_k,
                        ..valid
                    }
                    .validate(),
                    Ok(151_936)
                );
            }
        }
        for family in [
            ModelFamily::Qwen3Moe,
            ModelFamily::Qwen35Moe,
            ModelFamily::Qwen4Moe,
            ModelFamily::Gemma4,
            ModelFamily::Inkling2,
            ModelFamily::MuseGlimmer,
        ] {
            assert!(Geometry { family, ..valid }.validate().is_err());
        }
        for invalid in [
            Geometry { lanes: 0, ..valid },
            Geometry { lanes: 2, ..valid },
            Geometry {
                is_moe: true,
                ..valid
            },
            Geometry {
                has_other_drafter: true,
                ..valid
            },
            Geometry {
                dflash2_block: None,
                ..valid
            },
            Geometry {
                dflash2_block: Some(16),
                ..valid
            },
            Geometry {
                lookup_rows: 1,
                ..valid
            },
            Geometry {
                draft_k: &[3],
                ..valid
            },
            Geometry {
                draft_k: &[7, 3],
                ..valid
            },
            Geometry {
                widths: &[8, 4, 1],
                ..valid
            },
            Geometry {
                widths: &[8],
                ..valid
            },
            Geometry {
                force_draft_k: Some(3),
                ..valid
            },
            Geometry {
                spec_k: Some(3),
                ..valid
            },
            Geometry {
                sp_ids0_bytes: 28,
                ..valid
            },
            Geometry {
                sp_ids1_bytes: 64,
                ..valid
            },
            Geometry {
                stage_io_bytes: 31,
                ..valid
            },
            Geometry {
                vocab: 0,
                drafter_vocab: Some(0),
                ..valid
            },
            Geometry {
                vocab: u64::MAX,
                drafter_vocab: Some(u64::MAX),
                ..valid
            },
            Geometry {
                vocab: u32::MAX as u64,
                drafter_vocab: Some(u32::MAX as u64),
                ..valid
            },
            Geometry {
                drafter_vocab: Some(99),
                ..valid
            },
        ] {
            assert!(invalid.validate().is_err());
        }
    }

    #[test]
    fn capture_keeps_the_pipeline_and_rewriting_serializes_it() {
        assert_eq!(queue_depth(false, false), 2);
        assert_eq!(queue_depth(true, false), 1);
        assert_eq!(queue_depth(false, true), 1);
        assert_eq!(queue_depth(true, true), 1);
    }

    #[test]
    fn width_and_step0_bounds_never_exceed_verified_rows_plus_anchor() {
        assert_eq!(step_len(7, 8), Ok(Some(8)));
        assert_eq!(write_len(7, 8), Ok(8));
        // End-of-context 1-row fallback skips the 8-row block hook and writes at most 1 word.
        assert_eq!(step_len(0, 8), Ok(None));
        assert_eq!(write_len(0, 8), Ok(1));
        assert!(step_len(0, 0).is_err());
        assert!(write_len(0, 0).is_err());
        assert!(step_len(7, 7).is_err());
        assert!(step_len(3, 8).is_err());
        assert!(step_len(15, 16).is_err());
        assert!(step_len(u64::MAX, 8).is_err());

        let full_area = crate::verified::ds_verify_area(8, 1);
        assert_eq!(first_step_k(10, false, 4096, 16, 1, full_area), Some(7));
        assert_eq!(first_step_k(10, false, 4096, 4088, 1, full_area), Some(7));
        assert_eq!(first_step_k(10, false, 4096, 4089, 1, full_area), Some(0));
        assert_eq!(first_step_k(10, false, 4096, 4095, 1, full_area), Some(0));
        assert_eq!(first_step_k(10, false, 4096, 4096, 1, full_area), None);
        assert_eq!(first_step_k(0, false, 4096, 16, 1, full_area), None);
        assert_eq!(first_step_k(10, false, 4096, 16, 0, full_area), None);
        assert_eq!(
            first_step_k(10, false, u64::MAX, u64::MAX - 1, 1, full_area),
            Some(0)
        );
        assert_eq!(first_step_k(10, true, 4096, 16, 1, full_area), None);
        let narrow_area = crate::verified::ds_verify_area(4, 1);
        assert_eq!(first_step_k(10, false, 4096, 16, 1, narrow_area), Some(0));
    }

    #[test]
    fn proposal_checks_enforce_bounds_alignment_and_immutability() {
        assert!(check_tokens(&[0, 1, 99], 100).is_ok());
        assert!(check_tokens(&[-1], 100).is_err());
        assert!(check_tokens(&[i32::MIN], 100).is_err());
        assert!(check_tokens(&[100], 100).is_err());

        // Pre-validation rejects bad lengths, out-of-range IDs, and anchor mismatch before invoking callback.
        let mut short = [1, 2, 3, 4, 5, 6, 7];
        assert!(propose_checked(&mut short, 1, 100, false, |_| panic!("must not call")).is_err());
        let mut long = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        assert!(propose_checked(&mut long, 1, 100, false, |_| panic!("must not call")).is_err());
        let mut misaligned = [2, 3, 4, 5, 6, 7, 8, 9];
        assert!(
            propose_checked(&mut misaligned, 1, 100, false, |_| panic!("must not call")).is_err()
        );
        let mut bad_in = [1, 2, -1, 4, 5, 6, 7, 8];
        assert!(propose_checked(&mut bad_in, 1, 100, false, |_| panic!("must not call")).is_err());
        let mut oob_in = [1, 2, 100, 4, 5, 6, 7, 8];
        assert!(propose_checked(&mut oob_in, 1, 100, false, |_| panic!("must not call")).is_err());

        // Capture-only must preserve every proposal and never request writeback.
        let mut cap = [10, 11, 12, 13, 14, 15, 16, 17];
        assert_eq!(
            propose_checked(&mut cap, 10, 100, false, |_| Ok(false)),
            Ok(false)
        );
        assert_eq!(cap, [10, 11, 12, 13, 14, 15, 16, 17]);
        assert!(propose_checked(&mut cap, 10, 100, false, |_| Ok(true)).is_err());
        assert!(propose_checked(&mut cap, 10, 100, false, |ids| {
            ids[3] = 42;
            Ok(false)
        })
        .is_err());
        assert_eq!(cap, [10, 11, 12, 13, 14, 15, 16, 17]);

        // Active writes back only when draft suffix actually changed and stayed valid; anchor is immutable.
        let mut act = [10, 11, 12, 13, 14, 15, 16, 17];
        assert!(propose_checked(&mut act, 10, 100, true, |ids| {
            ids[1] = 90;
            Err("interrupted adjustment".into())
        })
        .is_err());
        assert_eq!(act, [10, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(
            propose_checked(&mut act, 10, 100, true, |_| Ok(false)),
            Ok(false)
        );
        assert_eq!(
            propose_checked(&mut act, 10, 100, true, |_| Ok(true)),
            Ok(false)
        );
        assert_eq!(
            propose_checked(&mut act, 10, 100, true, |ids| {
                ids[1] = 77;
                Ok(true)
            }),
            Ok(true)
        );
        assert_eq!(act, [10, 77, 12, 13, 14, 15, 16, 17]);
        assert!(propose_checked(&mut act, 10, 100, true, |ids| {
            ids[2] = 88;
            Ok(false)
        })
        .is_err());
        assert_eq!(act, [10, 77, 12, 13, 14, 15, 16, 17]);
        assert!(propose_checked(&mut act, 10, 100, true, |ids| {
            ids[0] = 99;
            Ok(true)
        })
        .is_err());
        assert_eq!(act, [10, 77, 12, 13, 14, 15, 16, 17]);
        assert!(propose_checked(&mut act, 10, 100, true, |ids| {
            ids[7] = 100;
            Ok(true)
        })
        .is_err());
        assert_eq!(act, [10, 77, 12, 13, 14, 15, 16, 17]);
        assert!(propose_checked(&mut act, 10, 100, true, |ids| {
            ids[4] = -5;
            Ok(true)
        })
        .is_err());
        assert_eq!(act, [10, 77, 12, 13, 14, 15, 16, 17]);
        assert!(propose_checked(&mut act, 10, 100, true, |_| Err("boom".into())).is_err());
    }

    #[test]
    fn pipelined_next_check_prevents_overlap_and_parity_races() {
        assert_eq!(check_pipelined_next(false, 1, 0, 0, 1, 1, true), Ok(true));
        assert_eq!(check_pipelined_next(false, 1, 1, 1, 2, 0, true), Ok(true));
        assert_eq!(check_pipelined_next(false, 1, 1, 1, 2, 0, false), Ok(false));
        // Active tap may never overlap steps.
        assert!(check_pipelined_next(true, 1, 0, 0, 1, 1, true).is_err());
        // Depth > 2 (more than 1 remaining flight) would allow a third launch to race sp_ids.
        assert!(check_pipelined_next(false, 2, 0, 0, 1, 1, true).is_err());
        assert!(check_pipelined_next(false, 0, 0, 0, 1, 1, true).is_err());
        // Parity and step must strictly advance by opposite parity and +1.
        assert!(check_pipelined_next(false, 1, 0, 0, 1, 0, true).is_err());
        assert!(check_pipelined_next(false, 1, 1, 1, 2, 1, true).is_err());
        assert!(check_pipelined_next(false, 1, 0, 0, 2, 1, true).is_err());
        assert!(check_pipelined_next(false, 1, u64::MAX, 0, 0, 1, true).is_err());
    }
}
