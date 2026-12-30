//! The rows of a block drafter's step: prompt lookup rows, valid rows, the accept cap and the verify area.
//!
//! Nothing here can change a token: a draft row counts only when the target's own token equals
//! it. What a wrong answer here can break is memory (a row or a width past the step, the block or
//! the context) and the image rule (an image position matched, or proposed as a token).

use crate::{align_up, ln_arena_unit};

/// May a step carry a block of `block` rows (the root and its drafts) and `lookup` prompt-lookup
/// rows, when the widest step has `max_rows` rows? (Written so no sum is built from the request.)
#[inline]
pub fn ds_step_rows_fit(block: u64, lookup: u64, max_rows: u64) -> bool {
    ((((2_u64) <= (block))) && (((((block) <= (max_rows))) && (((lookup) <= ((max_rows).saturating_sub(block)))))))
}

/// Ids a step hands to the next one: the block's (the root and its drafts), then the lookup rows.
/// The caller sizes the step's `next_ids` tensor and the id buffers of the step parities with
/// it.
#[inline]
pub fn ds_step_ids(block: u64, lookup: u64) -> u64 {
    (block).checked_add(lookup).expect("a number past 64 bits")
}

/// May a step of `t` rows be listed for a drafter whose step hands `block` block ids and `lookup`
/// lookup ids to the next one? (A step of `t` rows reads `t` ids. Written with a difference, so no
/// sum is built from the request.) The caller calls this where a load checks its widest step,
/// and where the server keeps the widths of a model that takes no lookup rows inside its block.
#[inline]
pub fn ds_width_in_step(t: u64, block: u64, lookup: u64) -> bool {
    (((t).saturating_sub(block)) <= (lookup))
}

/// Rows of a drafted block (the root and its drafts) in a step of `t` rows whose last `lookup` rows
/// are lookup rows. The caller calls this where it sizes a chain's drafts (a model's own MTP
/// head, which drafts the same number of tokens whatever rows a step verifies), and admits the
/// result with `ds_step_rows_fit` and `ds_width_in_step`.
#[inline]
pub fn ds_chain_block(t: u64, lookup: u64) -> u64 {
    (t).saturating_sub(lookup)
}

/// Drafts the step after a step of `k` drafts may verify, when a full step hands on `full` drafts.
/// `one_row_tail`: a step of one row (no draft) still runs the drafter and the lookup tail, so it
/// writes the ids and the token history like any other. A drafter whose one-row step writes only the
/// next token leaves nothing for the next step to verify, and the history it skipped has a gap no
/// later step fills. The caller calls this where a request launches a step that keeps a history.
#[inline]
pub fn ds_chain_left(k: u64, full: u64, one_row_tail: bool) -> u64 {
    match (k, one_row_tail) {
        (0_u64, true) => full,
        (0_u64, false) => 0_u64,
        (__rb_n0 @ 1_u64..=u64::MAX, tail) => { let kp = __rb_n0 - 1_u64; full },
    }
}

/// Rows a step may have at a cursor: `room` = the context's positions from the cursor on (the
/// context's positions minus the cursor), `history` = the step keeps the request's token history
/// (it has lookup rows). The history has one element per context position, and the step's tail
/// writes the tokens the step confirmed into it: the accepted drafts, then the target's own token
/// after the last accepted one, which lies at the cursor plus the step's rows when every draft is
/// accepted. So a step with a history leaves one position free. The caller calls this where a
/// request chooses the width of the step it launches.
#[inline]
pub fn ds_step_room(room: u64, history: bool) -> u64 {
    match history {
        true => (room).saturating_sub(1_u64),
        false => room,
    }
}

/// Where a step's lookup rows start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookupMode {
    LookTail,
    LookCut,
    LookRoot,
}

/// Does the walk trust its whole block? (`vw` = the rows it trusts, the root and the drafts above
/// its trust threshold; `k` = the block's drafts. The rows a step computes are a longer prefix:
/// `ds_lookup_valid`.)
#[inline]
pub fn ds_walk_whole(vw: u64, k: u64) -> bool {
    ((vw) > (k))
}

#[inline]
pub fn ds_lookup_root_if(k: u64, whole: bool) -> u64 {
    match whole {
        true => k,
        false => 0_u64,
    }
}

#[inline]
pub fn ds_lookup_cut(mode: LookupMode, k: u64, vw: u64) -> u64 {
    match mode {
        LookupMode::LookTail => k,
        LookupMode::LookCut => ((vw).saturating_sub(1_u64)).min(k),
        LookupMode::LookRoot => ds_lookup_root_if(k, ds_walk_whole(vw, k)),
    }
}

#[inline]
pub fn ds_lookup_may(mode: LookupMode, whole: bool) -> bool {
    match mode {
        LookupMode::LookTail => whole,
        LookupMode::LookCut => true,
        LookupMode::LookRoot => true,
    }
}

#[inline]
pub fn ds_lookup_need(whole: bool, nmin_t: u64, nmin_b: u64) -> u64 {
    match whole {
        true => nmin_t,
        false => nmin_b,
    }
}

/// Are the lookup rows laid out? `whole` = the walk kept its whole block, `n` = tokens of the
/// match (0 = none), `nmin_t` / `nmin_b` = the tokens a match needs after a whole block / at a cut
/// chain, `first_ok` = the first token that followed the match is a real token (not an image
/// position).
#[inline]
pub fn ds_lookup_used(mode: LookupMode, whole: bool, n: u64, nmin_t: u64, nmin_b: u64, first_ok: bool) -> bool {
    ((first_ok) && (((ds_lookup_may(mode, whole)) && (((((0_u64) < (n))) && (((ds_lookup_need(whole, nmin_t, nmin_b)) <= (n))))))))
}

/// Does a match grow by one more token? `key_masked` = the key's token there is an image position
/// (below 0 in the history), `same` = the earlier token equals the key's.
#[inline]
pub fn ds_lookup_extends(key_masked: bool, same: bool) -> bool {
    (((!(key_masked))) && (same))
}

/// Does the history the card searches hide this prompt token? Image and video positions do.
#[inline]
pub fn ds_lookup_masks(tok: u64, image_id: u64, video_id: u64) -> bool {
    ((((tok) == (image_id))) || (((tok) == (video_id))))
}

/// Rows of the next step that are computed and may be accepted, of its `w` rows. With the lookup
/// rows used: the root, the `c` drafts kept and the `g` lookup rows laid out. Else the walk's own
/// count `vw`, held between the root alone and the block (`k` drafts).
#[inline]
pub fn ds_lookup_valid(used: bool, c: u64, g: u64, vw: u64, k: u64, w: u64) -> u64 {
    match used {
        true => ((1_u64).checked_add((c).checked_add(g).expect("a number past 64 bits")).expect("a number past 64 bits")).min(w),
        false => ((1_u64).checked_add(((vw).saturating_sub(1_u64)).min(k)).expect("a number past 64 bits")).min(w),
    }
}

/// Most drafts a step of `t` rows may accept when `valid` of its rows were computed.
#[inline]
pub fn ds_accept_cap(valid: u64, t: u64) -> u64 {
    ((valid).saturating_sub(1_u64)).min((t).saturating_sub(1_u64))
}

/// The attention buffers of a step's verify rows grow with its rows times the KV chunks it reads
/// (rows x context positions per layer). The plan holds them for `area` rows x chunks, the area of
/// a step of `full_rows` rows over the whole context of `max_chunks` chunks.
#[inline]
pub fn ds_verify_area(full_rows: u64, max_chunks: u64) -> u64 {
    (max_chunks).checked_mul(full_rows).expect("a number past 64 bits")
}

/// Does a step of `t` rows over `nch` chunks stay inside the area? The caller calls this where
/// it lists the step recipes of a load, where a request chooses a step's width, and before a step
/// is compiled on first use. (Written with a division, so no product is built from a request.)
#[inline]
pub fn ds_step_in_area(t: u64, nch: u64, area: u64) -> bool {
    ((nch) <= ({ let __a = area; let __b = t; if __b == 0_u64 { 0_u64 } else { __a / __b } }))
}

/// The largest chunk count a step of `t` rows runs at, of a context of `max_chunks` chunks (0:
/// none). The plan sizes the step's buffers at this chunk count.
#[inline]
pub fn ds_area_chunks(t: u64, area: u64, max_chunks: u64) -> u64 {
    (max_chunks).min({ let __a = area; let __b = t; if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

/// Bytes of the scratch region the prefill tile recipes and the speculative steps share: `prefill`
/// = what the widest tile recipe lays out in it, `verify` = the step buffers placed in it (the
/// verify rows' attention scores and probabilities). The two never run at the same time and keep
/// nothing in it between launches, so the region holds the larger need, not the sum.
#[inline]
pub fn ds_shared_scratch(prefill: u64, verify: u64) -> u64 {
    (prefill).max(verify)
}

/// Layout of the step buffers inside the shared region, in the scheme of the engine's arenas: a
/// buffer starts at the previous buffer's end rounded up to the activation arena's allocation unit
/// (`ln_arena_unit`, the unit the region itself is allocated with), and takes at least one unit.
/// `ds_shared_at`: where the buffer after one that ended at `prev_end` starts (0 for the first).
/// `ds_shared_end`: where a buffer of `bytes` at `at` ends. The caller folds the two over the
/// shared buffers once (`SpecRuntime::shared_layout`): the plan's need and every buffer's address
/// come from that one fold; the need is the last end, rounded up.
#[inline]
pub fn ds_shared_at(prev_end: u64) -> u64 {
    align_up(prev_end, ln_arena_unit())
}

#[inline]
pub fn ds_shared_end(at: u64, bytes: u64) -> u64 {
    (at).checked_add((bytes).max(ln_arena_unit())).expect("a number past 64 bits")
}

/// May the shared buffers (`need` bytes, the fold above) be laid out in a region of `region` bytes?
#[inline]
pub fn ds_shared_fits(need: u64, region: u64) -> bool {
    ((need) <= (region))
}

/// May a load keep step buffers in the prefill scratch region? `streams` = the streams the load
/// serves from that region; `transient` = its steps are of a form whose shared buffers hold nothing
/// a later launch reads (today: the chain steps of a block drafter, whose verify rows write their
/// scores and probabilities before they read them). The caller asks before it moves a buffer
/// into the region.
#[inline]
pub fn ds_share_allowed(streams: u64, transient: bool) -> bool {
    ((transient) && (((streams) <= (1_u64))))
}
