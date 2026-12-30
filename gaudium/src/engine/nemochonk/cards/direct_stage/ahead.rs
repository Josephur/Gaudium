//! Prepares the programs of a command that waits for the card before this one.
//!
//! When a prompt or a reply crosses into a longer context bucket, every stage needs new programs.
//! Prepared on first use they cost every stage's time in turn, since a stage only starts once its
//! input is there. The commands reach all stages together, so a later stage can prepare during its
//! wait and the crossing costs about one preparation instead of one per stage.

use super::*;
use crate::engine::multi_card::worker::WorkerCmd;

/// What a worker hears of a preparation ahead. The run of the same command prepares again whatever only failed
/// here, and reports it. A program that stayed on the card it never meets again.
// TODO(proof #1217): no command runs behind a release that failed in a preparation ahead.
pub(super) fn told(prepared: Result<(), String>) -> Result<(), String> {
    prepared.or_else(|e| if left_something(&e) { Err(e) } else { Ok(()) })
}

#[test]
fn only_a_failed_release_ends_a_preparation_ahead() {
    assert_eq!(told(Ok(())), Ok(()));
    assert_eq!(told(Err("no room".into())), Ok(()));
    let gone = Released::default();
    gone.note(Err("program 3 busy".into()));
    let left = gone.behind(Ok(())).unwrap_err();
    assert_eq!(told(Err(left.clone())), Err(left));
}

/// Controls [`CardStageBackend::prepare_ahead`]. Unset defaults to on for multi-card pipelines
/// (`world_size > 1`) and off on a single card; explicit `0`/`false` disables it.
const PREPARE_AHEAD_ENV: &str = "GAUDIUM_NEMO_PREPARE_AHEAD";

// TODO(proof #1217): multi-card pipelines prepare ahead by default, single-card stays off,
// and any explicit value outside 0/1/false/true is refused before opening cards.
fn parse_wanted(value: Option<&str>, world_size: usize) -> Result<bool, String> {
    match value {
        None => Ok(world_size > 1),
        Some("1") => Ok(true),
        Some(v) if v.eq_ignore_ascii_case("true") => Ok(true),
        Some("0") => Ok(false),
        Some(v) if v.eq_ignore_ascii_case("false") => Ok(false),
        Some(other) => Err(format!("{PREPARE_AHEAD_ENV} is 0 or 1, not {other:?}")),
    }
}

fn parse_env(result: Result<String, std::env::VarError>, world_size: usize) -> Result<bool, String> {
    match result {
        Ok(v) => parse_wanted(Some(v.as_str()), world_size),
        Err(std::env::VarError::NotPresent) => parse_wanted(None, world_size),
        Err(std::env::VarError::NotUnicode(raw)) => {
            Err(format!("{PREPARE_AHEAD_ENV} is 0 or 1, not {raw:?}"))
        }
    }
}

pub(in crate::engine::nemochonk) fn wanted_for_stages(world_size: usize) -> Result<bool, String> {
    parse_env(std::env::var(PREPARE_AHEAD_ENV), world_size)
}

#[test]
fn prepare_ahead_defaults_on_for_multi_stage_and_honors_explicit_switch() {
    assert_eq!(parse_wanted(None, 0), Ok(false));
    assert_eq!(parse_wanted(None, 1), Ok(false));
    assert_eq!(parse_wanted(None, 2), Ok(true));
    assert_eq!(parse_wanted(None, 4), Ok(true));
    #[cfg(unix)]
    let raw_bad = <std::ffi::OsString as std::os::unix::ffi::OsStringExt>::from_vec(vec![0xff]);
    #[cfg(not(unix))]
    let raw_bad = std::ffi::OsString::from("bad");
    for stages in [1, 2, 4] {
        assert_eq!(parse_wanted(Some("0"), stages), Ok(false));
        assert_eq!(parse_wanted(Some("false"), stages), Ok(false));
        assert_eq!(parse_wanted(Some("1"), stages), Ok(true));
        assert_eq!(parse_wanted(Some("true"), stages), Ok(true));
        let err = parse_wanted(Some("auto"), stages).unwrap_err();
        assert!(err.contains(PREPARE_AHEAD_ENV) && err.contains("0 or 1"), "{err}");
        let non_utf8 = parse_env(
            Err(std::env::VarError::NotUnicode(raw_bad.clone())),
            stages,
        )
        .unwrap_err();
        assert!(non_utf8.contains(PREPARE_AHEAD_ENV) && non_utf8.contains("0 or 1"), "{non_utf8}");
    }
}

impl DirectStageBackend {
    /// Fills the program caches with what `cmd` will look up there. It takes the keys from the
    /// functions the run takes them from, launches nothing and changes no lane.
    // TODO(proof #1217): between the last command of a lane and its next one,
    // `prepare_waiting` leaves `lane_states`, the borders and the state of every lane as they were,
    // and every key it prepares is the key the run of `cmd` asks for.
    pub(super) fn prepare_waiting(&mut self, cmd: &WorkerCmd) -> Result<(), String> {
        let t0 = Instant::now();
        let before = self.program_misses();
        let profile = self.step_profile;
        let done = match cmd {
            WorkerCmd::RunStep { slices, snapshot_for_rollback, .. } => {
                self.with_step_memory(|b| b.prepare_step(slices, *snapshot_for_rollback))
            }
            WorkerCmd::RunTile { tile, .. } => self.prepare_tile(*tile),
            _ => Ok(()),
        };
        // (the time belongs to no step or tile)
        self.step_profile = profile;
        let new = self.program_misses() - before;
        if self.profile_enabled && new > 0 {
            write_stage_stderr_line(&format!(
                "[PROFILE ahead stage {}] seq={:?} programs={new} in {:.2}ms ok={}\n",
                self.arena.rank,
                cmd.step_seq(),
                t0.elapsed().as_secs_f64() * 1e3,
                done.is_ok(),
            ));
        }
        done
    }

    fn program_misses(&self) -> u64 {
        self.decode_cache.stats().misses
            + self.decode_packed_cache.stats().misses
            + self.prefill_cache.stats().misses
            + self.wide_moe_cache.stats().misses
    }

    fn prepare_step(&mut self, slices: &[LaneStepSlice], snapshot: bool) -> Result<(), String> {
        if self.prepare_packed_step(slices, snapshot)? {
            return Ok(());
        }
        let is_last = self.arena.rank + 1 == self.arena.world_size;
        let mut row_off = 0u32;
        for sl in slices {
            if sl.lane >= self.arena.lanes || sl.row_count == 0 {
                return Ok(());
            }
            if self.runs_decode_program(sl.lane, sl.start_pos, sl.row_count, snapshot, ExpertClass::Writing)? {
                let key = self.decode_key(
                    sl.lane, sl.start_pos, sl.row_count, row_off, is_last, ExpertClass::Writing,
                )?;
                self.ensure_decode_program(key)?;
            }
            row_off += sl.row_count;
        }
        Ok(())
    }

    fn prepare_tile(&mut self, tile: TileArgs) -> Result<(), String> {
        if tile.lane >= self.arena.lanes || tile.active_rows == 0 {
            return Ok(());
        }
        let is_last = self.arena.rank + 1 == self.arena.world_size;
        let (want_head, want_hidden) = tile_outputs(is_last, self.arena.mtp.is_some());
        let class = ExpertClass::Reading;
        let (lane, pos, rows) = (tile.lane, tile.start_pos, tile.active_rows);
        if (self.prefill_buckets || (!want_head && !want_hidden))
            && self.runs_decode_program(lane, pos, rows, false, class)?
        {
            let need_head = is_last && (want_head || want_hidden);
            let key = self.decode_key(lane, pos, rows, 0, need_head, class)?;
            return self.ensure_decode_program(key);
        }
        // Only the first segment: what a later one needs depends on what this one leaves.
        if self.checked_tiles() && (!rows.is_power_of_two() || pos % 16 != 0) {
            return Ok(());
        }
        let segments = plan_stage_segments_for(pos, rows, self.max_wide_sub_rows(), false);
        let Some(&(cur_pos, valid_rows, _)) = segments.first() else { return Ok(()) };
        let sub_rows = self.prompt_width(valid_rows, 0, class);
        let conv_zero = [0u32; 1];
        let conv_slots: &[u32] = if self.prefill_buckets {
            &conv_zero
        } else {
            &self.lane_states[lane].conv_slot
        };
        let Some(fits) = can_use_cached_prefill(
            self.bypass_decode_cache,
            false,
            self.tap_writer.is_some() || self.observations.as_ref().is_some_and(|o| o.active(lane)),
            false,
            cur_pos,
            sub_rows,
            valid_rows,
            conv_slots,
            self.arena.lane_state.capacity_len as u32,
        ) else {
            return Ok(());
        };
        let outputs = (want_hidden, want_head && segments.len() == 1);
        let key = self.prefill_key(lane, cur_pos, sub_rows, 0, fits, outputs, class)?;
        let key = super::prefill::select_prompt(key, valid_rows, |k| self.prefill_cache.contains(k));
        // Under GAUDIUM_NEMO_PREFILL_POOL_PIN=1, throttle prepare_ahead whenever preparing the
        // next prefill bucket cannot fit by dropping only stale/unpinned prefill_cache entries
        // (never evicting wide_moe_cache or decode_cache speculatively).
        // TODO(proof #1217): throttled prepare_ahead returns Ok(()) without touching
        // wide_moe_cache or decode_cache whenever free_pages < target_free after prefill-only reclaim.
        let one_moe_min_free = if self.prefill_pool_pin {
            let budget = self.stage_prefill_pool_budget(key.sub_rows, key.ctx_bucket)?;
            if !self.prefill_cache.contains(&key) {
                // (dropping the program this one comes from would cost more than it frees)
                let built = self.prefill_donor(key)?.and_then(|(_, pages)| pages);
                let target_free = budget.target_free(built);
                let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                let live = guard
                    .as_mut()
                    .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
                let gone = Released::default();
                if built.is_some() {
                    // (the optional programs go before the preparation is given up)
                    if !gone.behind(optional_prefill_room(
                        &mut self.prefill_cache,
                        &live.sram_guard,
                        &[],
                        |k| k.full_only,
                        &mut live.session,
                        |s| s.free_command_pages() >= target_free,
                        |s, old| gone.note(old.release(s)),
                    ))? {
                        return Ok(());
                    }
                } else if !gone.behind(reclaim_prefill_only_for_pool_pin(
                    &mut self.prefill_cache,
                    &live.sram_guard,
                    &[],
                    |k| k.full_only,
                    &mut live.session,
                    |s| s.free_command_pages(),
                    target_free,
                    |s, old| gone.note(old.release(s)),
                ))?
                .fits_without_touching_pinned_caches
                {
                    return Ok(());
                }
            }
            Some(budget.one_moe.saturating_add(POOL_PIN_DECODE_RESERVE_PAGES as usize))
        } else {
            None
        };
        if !self.ensure_prefill_program(key)? {
            return Ok(());
        }

        let experts: Vec<_> = self
            .prefill_cache
            .get_ref(&key)
            .into_iter()
            .flat_map(|prog| &prog.steps)
            .filter_map(|st| match st {
                CachedPrefillStep::WideMoe(wm) => Some(*wm),
                CachedPrefillStep::Prepared(_) | CachedPrefillStep::SplitLoop(_) => None,
            })
            .collect();
        for wm in experts {
            let key = wide_moe_key(wm.block_idx, sub_rows, class, [wm.r_block_in, wm.r_post_mixer, wm.r_out, wm.work_base]);
            if self.keep_wide(&key, false)? != prefill_room::Keep::Always {
                break;
            }
            if let Some(min_free) = one_moe_min_free {
                let guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                let live = guard
                    .as_ref()
                    .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
                if live.session.free_command_pages() < min_free {
                    break;
                }
            }
            let blk = &self.arena.blocks[wm.stage_block_idx];
            let (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp)) = (&blk.ffn_slice, &blk.ffn) else {
                continue;
            };
            let (mp, fsl) = (mp.clone(), *fsl);
            self.prewarm_wide_moe_entry(
                wm.block_idx, &mp, fsl, sub_rows, class,
                wm.r_block_in, wm.r_post_mixer, wm.r_out, wm.work_base,
            )?;
        }
        Ok(())
    }
}
