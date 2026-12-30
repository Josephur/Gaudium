//! The rows of a block drafter's step: prompt lookup rows, valid rows, the accept cap and the verify area.
//!
//! Nothing here can change a token: a draft row counts only when the target's own token equals
//! it. What a wrong answer here can break is memory (a row or a width past the step, the block or
//! the context) and the image rule (an image position matched, or proposed as a token).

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

/// Does a match grow by one more token? `key_masked` = the key's token there is an image position
/// (below 0 in the history), `same` = the earlier token equals the key's.
#[inline]
pub fn ds_lookup_extends(key_masked: bool, same: bool) -> bool {
    (((!(key_masked))) && (same))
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
