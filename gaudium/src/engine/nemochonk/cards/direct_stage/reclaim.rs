//! The order in which idle programs give up their command pages.

use super::*;

/// The decode programs a running reply uses at every step: one token, and a draft of two or three
/// tokens with its check.
// TODO(rusty-bends-overhaul): a tier before `Incremental` never frees a program for which this holds.
pub(super) fn hot(key: &DecodeProgramKey) -> bool {
    key.expert_class == ExpertClass::Writing && matches!(key.sub_rows, 1 | 3 | 4)
}

/// Prompts of many lengths run in tiles of these widths, a load with two resident widths in both.
/// Any other width below the widest is the rest of one prompt length.
// TODO(rusty-bends-overhaul): every tile width a load can be given is shared, beside a wider one too.
fn shared_width(rows: u32) -> bool {
    SUPPORTED_PREFILL_TILE_ROWS.contains(&rows) || is_canonical_wide_prefill_rows(rows)
}

/// The longest context a load prepares its prompt programs for.
const PREPARED_LENGTH: u32 = 32_768;

/// Frees idle programs as far as `mode` goes. `room` tells whether a number of pages is free. The
/// result is whether that held at the end, for a mode with a goal.
///
/// Prompt tiles and their experts go first, by age, or all tiles before any expert with
/// `prompt_before_wide`. A long prompt builds them again once, a lost writing program stalls the
/// reply that needs it next.
// TODO(rusty-bends-overhaul): only idle, unpinned and unspared entries leave, exactly once each. A
// hot decode or draft program leaves only when no other entry is left that may go. A program that masks
// leaves by age only when no idle one for complete tiles alone is left: that one is never built again.
#[allow(clippy::too_many_arguments)]
pub(super) fn idle<S, W, P, D, M>(
    mode: ReclaimMode,
    flight: &SramFlightGuard,
    owner: &mut S,
    room: impl Fn(&S, usize) -> bool,
    prompt_before_wide: bool,
    wide: &mut PreparedProgramCache<WideMoeCacheKey, W>,
    prompt: &mut PreparedProgramCache<PrefillProgramKey, P>,
    decode: &mut PreparedProgramCache<DecodeProgramKey, D>,
    mtp: &mut PreparedProgramCache<MtpProgramKey, M>,
    spare_prompt: &[PrefillProgramKey],
    spare_mtp: &[MtpProgramKey],
    release_wide: impl FnMut(&mut S, W),
    mut release_prompt: impl FnMut(&mut S, P),
    mut release_decode: impl FnMut(&mut S, D),
    release_mtp: impl FnMut(&mut S, M),
) -> Result<bool, String> {
    let goal = match mode {
        ReclaimMode::Tails(goal) | ReclaimMode::Reading(goal) | ReclaimMode::Incremental(goal) => goal,
        _ => usize::MAX,
    };
    let room = |s: &S| room(s, goal);
    let common: Vec<_> = decode.iter().map(|(k, _)| *k).filter(hot).collect();
    if matches!(mode, ReclaimMode::Tails(_) | ReclaimMode::TailsAll) {
        let widest = prompt.iter().map(|(k, _)| k.sub_rows).chain(wide.iter().map(|(k, _)| k.sub_rows)).max();
        let running: Vec<_> = prompt.iter().filter(|(k, _)| prompt.is_pinned(k)).map(|(k, _)| k.sub_rows).collect();
        // TODO(rusty-bends-overhaul): neither a shared width nor the width of a running tile is a tail.
        let stays = |rows: u32| Some(rows) == widest || shared_width(rows) || running.contains(&rows);
        let keep_wide: Vec<_> = wide.iter().map(|(k, _)| *k).filter(|k| stays(k.sub_rows)).collect();
        let keep_prompt: Vec<_> = prompt.iter().map(|(k, _)| *k)
            .filter(|k| stays(k.sub_rows) || spare_prompt.contains(k)).collect();
        let one_off = |rows: u32| Some(rows) != widest && !shared_width(rows);
        // (masked, such a rest has a shared width, and needs as many pages)
        let long_rest = prompt.iter().any(|(k, _)| {
            prompt.is_pinned(k) && k.ctx_bucket > PREPARED_LENGTH && !SUPPORTED_PREFILL_TILE_ROWS.contains(&k.sub_rows)
        });
        let any = long_rest || wide.iter().any(|(k, _)| one_off(k.sub_rows)) || prompt.iter().any(|(k, _)| one_off(k.sub_rows));
        let done = wide.make_room_by_age_if_idle(
            prompt, flight, &keep_wide, &keep_prompt, owner, &room, release_wide, release_prompt,
        )?;
        if done || !any || matches!(mode, ReclaimMode::Tails(_)) {
            return Ok(done);
        }
        return decode.make_room_if_idle(flight, &common, owner, &room, release_decode);
    }
    let needed: Vec<_> = prompt.iter().map(|(k, _)| *k)
        .filter(|k| !k.full_only || spare_prompt.contains(k)).collect();
    let optional = prompt.make_room_if_idle(flight, &needed, owner, &room, &mut release_prompt)?;
    if optional || mode == ReclaimMode::Optional {
        return Ok(optional);
    }
    let reading = if prompt_before_wide {
        prompt.make_room_if_idle(flight, spare_prompt, owner, &room, release_prompt)?
            || wide.make_room_if_idle(flight, &[], owner, &room, release_wide)?
    } else {
        wide.make_room_by_age_if_idle(prompt, flight, &[], spare_prompt, owner, &room, release_wide, release_prompt)?
    };
    if reading || matches!(mode, ReclaimMode::Reading(_) | ReclaimMode::ReadingAll) {
        return Ok(reading);
    }
    let cold = decode.make_room_if_idle(flight, &common, owner, &room, &mut release_decode)?;
    if cold || mode == ReclaimMode::Cold {
        return Ok(cold);
    }
    mtp.make_room_by_age_if_idle(decode, flight, spare_mtp, &[], owner, &room, release_mtp, release_decode)
}

#[cfg(test)]
mod tests;
