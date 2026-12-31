//! The order in which idle programs give up their command pages.

use super::*;

/// The decode programs a running reply uses at every step: one token, and a draft of two or three
/// tokens with its check.
// TODO(proof #1217): a tier before `Incremental` never frees a program for which this holds.
pub(super) fn hot(key: &DecodeProgramKey) -> bool {
    key.expert_class == ExpertClass::Writing && matches!(key.sub_rows, 1 | 3 | 4)
}

/// Prompts of many lengths run in tiles of these widths, a load with two resident widths in both.
/// Any other width below the widest is the rest of one prompt length.
// TODO(proof #1217): every tile width a load can be given is shared, beside a wider one too.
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
// TODO(proof #1217): only idle, unpinned and unspared entries leave, exactly once each. A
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
        // TODO(proof #1217): neither a shared width nor the width of a running tile is a tail.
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

/// Frees idle, unpinned, unspared programs **that actually hold Compact MME run tables** across
/// tiers, leaving stock-only prompt, writing, and draft programs completely untouched.
// TODO(proof #1217): only idle, unpinned, unspared entries with `*_holds(v) == true` are evicted
// (never a zero-table entry and never a pinned in-flight entry), each released at most once.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk) fn idle_compact_tables<S, W, P, D, M>(
    mode: ReclaimMode,
    flight: &SramFlightGuard,
    owner: &mut S,
    room: impl Fn(&S) -> bool,
    wide: &mut PreparedProgramCache<WideMoeCacheKey, W>,
    prompt: &mut PreparedProgramCache<PrefillProgramKey, P>,
    decode: &mut PreparedProgramCache<DecodeProgramKey, D>,
    mtp: &mut PreparedProgramCache<MtpProgramKey, M>,
    spare_prompt: &[PrefillProgramKey],
    spare_mtp: &[MtpProgramKey],
    wide_holds: impl Fn(&W) -> bool,
    prompt_holds: impl Fn(&P) -> bool,
    decode_holds: impl Fn(&D) -> bool,
    mtp_holds: impl Fn(&M) -> bool,
    mut release_wide: impl FnMut(&mut S, W),
    mut release_prompt: impl FnMut(&mut S, P),
    mut release_decode: impl FnMut(&mut S, D),
    mut release_mtp: impl FnMut(&mut S, M),
) -> Result<bool, String> {
    let widest = prompt
        .iter()
        .map(|(k, _)| k.sub_rows)
        .chain(wide.iter().map(|(k, _)| k.sub_rows))
        .max();
    let running: Vec<_> = prompt
        .iter()
        .filter(|(k, _)| prompt.is_pinned(k))
        .map(|(k, _)| k.sub_rows)
        .collect();
    let stays = |rows: u32| Some(rows) == widest || shared_width(rows) || running.contains(&rows);
    let one_off = |rows: u32| Some(rows) != widest && !shared_width(rows);

    match mode {
        ReclaimMode::Tails(_) | ReclaimMode::TailsAll => {
            let all = matches!(mode, ReclaimMode::TailsAll);
            let step_room = |s: &S| !all && room(s);
            let any = wide.iter().any(|(k, v)| one_off(k.sub_rows) && wide_holds(v))
                || prompt.iter().any(|(k, v)| one_off(k.sub_rows) && prompt_holds(v));
            let _ = wide.make_room_matching_if_idle(
                flight,
                &[],
                |k, v| !stays(k.sub_rows) && wide_holds(v),
                owner,
                &step_room,
                &mut release_wide,
            )?;
            let _ = prompt.make_room_matching_if_idle(
                flight,
                spare_prompt,
                |k, v| !stays(k.sub_rows) && prompt_holds(v),
                owner,
                &step_room,
                &mut release_prompt,
            )?;
            if !all || !any || room(owner) {
                return Ok(room(owner));
            }
            let _ = decode.make_room_matching_if_idle(
                flight,
                &[],
                |k, v| !hot(k) && decode_holds(v),
                owner,
                |_| false,
                &mut release_decode,
            )?;
            Ok(room(owner))
        }
        ReclaimMode::Optional => {
            let is_other_width = |rows: u32| {
                if running.is_empty() {
                    Some(rows) != widest
                } else {
                    !running.contains(&rows)
                }
            };
            let _ = wide.make_room_matching_if_idle(
                flight,
                &[],
                |k, v| is_other_width(k.sub_rows) && wide_holds(v),
                owner,
                &room,
                &mut release_wide,
            )?;
            let _ = prompt.make_room_matching_if_idle(
                flight,
                spare_prompt,
                |k, v| is_other_width(k.sub_rows) && prompt_holds(v),
                owner,
                &room,
                &mut release_prompt,
            )?;
            Ok(room(owner))
        }
        ReclaimMode::Reading(_) | ReclaimMode::ReadingAll => {
            let all = matches!(mode, ReclaimMode::ReadingAll);
            let step_room = |s: &S| !all && room(s);
            let _ = wide.make_room_matching_if_idle(
                flight,
                &[],
                |_, v| wide_holds(v),
                owner,
                &step_room,
                &mut release_wide,
            )?;
            let _ = prompt.make_room_matching_if_idle(
                flight,
                spare_prompt,
                |_, v| prompt_holds(v),
                owner,
                &step_room,
                &mut release_prompt,
            )?;
            Ok(room(owner))
        }
        ReclaimMode::Cold => {
            let _ = wide.make_room_matching_if_idle(
                flight,
                &[],
                |_, v| wide_holds(v),
                owner,
                |_| false,
                &mut release_wide,
            )?;
            let _ = prompt.make_room_matching_if_idle(
                flight,
                spare_prompt,
                |_, v| prompt_holds(v),
                owner,
                |_| false,
                &mut release_prompt,
            )?;
            let _ = decode.make_room_matching_if_idle(
                flight,
                &[],
                |k, v| !hot(k) && decode_holds(v),
                owner,
                |_| false,
                &mut release_decode,
            )?;
            Ok(room(owner))
        }
        ReclaimMode::Incremental(_) | ReclaimMode::Full => {
            let all = matches!(mode, ReclaimMode::Full);
            let step_room = |s: &S| !all && room(s);
            let _ = wide.make_room_matching_if_idle(
                flight,
                &[],
                |_, v| wide_holds(v),
                owner,
                &step_room,
                &mut release_wide,
            )?;
            let _ = prompt.make_room_matching_if_idle(
                flight,
                spare_prompt,
                |_, v| prompt_holds(v),
                owner,
                &step_room,
                &mut release_prompt,
            )?;
            let _ = decode.make_room_matching_if_idle(
                flight,
                &[],
                |k, v| !hot(k) && decode_holds(v),
                owner,
                &step_room,
                &mut release_decode,
            )?;
            let _ = mtp.make_room_matching_if_idle(
                flight,
                spare_mtp,
                |_, v| mtp_holds(v),
                owner,
                &step_room,
                &mut release_mtp,
            )?;
            let _ = decode.make_room_matching_if_idle(
                flight,
                &[],
                |_, v| decode_holds(v),
                owner,
                &step_room,
                &mut release_decode,
            )?;
            Ok(room(owner))
        }
    }
}

#[cfg(test)]
mod tests;
