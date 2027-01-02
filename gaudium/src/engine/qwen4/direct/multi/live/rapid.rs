//! Replay the loaded verifier through serving's prompt planner and single-row step.
//!
//! A token replay reads a recorded stream in pieces. Each piece is read as serving reads a prompt
//! that ends with it from a position it kept: wide tiles and blocks while more than one of them is
//! left (or a final block when the load staged its one-row readout), then tiles of up to 64 rows,
//! so the last row of every piece has scores and the card's pick behind it.
use super::super::super::planner::Layout;
use super::*;
use crate::engine::rapid_family::{self, Config};
use std::time::Duration;
type Reply<T> = std::result::Result<T, String>;

/// What a token replay keeps of the request between its calls.
#[derive(Default)]
struct Replay {
    /// The token of a forced reply step that the lane has not yet taken.
    stepped: Option<i32>,
    /// The card's pick behind the last row.
    pick: Option<i32>,
    /// A read ended between two of its tiles: only a reset or a rewind goes on.
    torn: bool,
    /// The 4,096-row chunks written since the last reset, mark or clean rewind.
    dirty: BTreeSet<u64>,
    /// The marks by slot. They are host memory: only a reset drops them.
    marks: std::collections::BTreeMap<usize, Mark>,
}

/// A position a replay returns to, as a kept position of serving holds one: the lane (on the host the
/// cursor and the context of the lookup table come back with it), the state its next step reads and the
/// token lines. The next call behind a rewind reads rows, so the scores of the marked row are not kept.
struct Mark {
    lane: Lane,
    state: Vec<(Span, Vec<u8>)>,
    lines: Vec<u8>,
}

/// `(offset, bytes)` of the target's state a mark at `pos` copies, past the append-only rows. A settled
/// lane on the grid of the kept positions has what one of those holds ([`kept::target_state`]): the next
/// step reads nothing else before it writes it. Anywhere else the mark takes every state and step input.
/// The rows of the caches stay where they are: those below the mark are not written again, and those
/// from it on are written before they count, as behind a rejected draft.
// TODO(proof #1217): a mark holds every byte past the caches that a step behind it reads
// before it writes it.
fn marked_state(layout: &Layout, pos: usize, settled: bool) -> Result<Vec<(u64, u64)>> {
    if settled && (pos as u64).is_multiple_of(kept::SAVED_GRID) {
        return kept::target_state(layout);
    }
    let start = layout.weights.checked_add(layout.kv).ok_or("Direct state overflow")?;
    match layout.gather_offset.checked_sub(start) {
        Some(bytes) if bytes > 0 && layout.recurrent > 0 && layout.kv > 0 => Ok(vec![(start, bytes)]),
        _ => Err("a Direct layout without state behind its rows".into()),
    }
}

/// Records the 4,096-row chunks (`KV_CHUNK`) that a step of `rows` rows at `pos` may write.
fn note_chunks(dirty: &mut BTreeSet<u64>, pos: usize, rows: usize) {
    if rows == 0 {
        return;
    }
    let chunk = KV_CHUNK as usize;
    let first = (pos / chunk) as u64;
    let end = pos.saturating_add(rows).div_ceil(chunk) as u64;
    dirty.extend(first..end);
}

/// Contiguous `[start, end)` chunk intervals covering `dirty`, in rising order.
fn coalesce_chunks(dirty: &BTreeSet<u64>) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for &c in dirty {
        match out.last_mut() {
            Some((_, end)) if *end == c => *end = c + 1,
            _ => out.push((c, c + 1)),
        }
    }
    out
}

/// Append-only cache ranges (`_kcache`, `_vcache`, `_ikcache`, `_ibcache`) to zero before returning
/// to `mark_pos` after steps whose scores were not finite or did not finish.
///
/// A step that reads the cache in place multiplies rows past its cursor by `0`, and the index
/// product reads all block keys of its program regardless of cursor; `0` times a value that is not
/// finite is not finite. Every chunk in `dirty` must start at or behind `mark_pos` so that zeroing
/// it leaves every row `< mark_pos` as the mark left it.
// TODO(proof #1217): every returned span lies inside `layout.weights..layout.weights + layout.kv`,
// is cache-line aligned and disjoint, covers every append-only cache chunk in `dirty`, and touches
// no row below `mark_pos`.
fn spoiled_cache_spans(
    model: Span,
    layout: &Layout,
    max_ctx: u64,
    mark_pos: usize,
    dirty: &BTreeSet<u64>,
) -> Result<Vec<Span>> {
    let Some(&first) = dirty.first() else {
        return Err(
            "Rapid replay cannot return to a mark: scores since the last reset were not finite or a step failed,             and the written chunks are unknown"
                .into(),
        );
    };
    if first.checked_mul(KV_CHUNK).is_none_or(|row| row < mark_pos as u64) {
        return Err(
            "Rapid replay cannot return to a mark behind rows whose scores were not finite or whose step failed"
                .into(),
        );
    }
    let rows = kept::rows(model, layout, max_ctx)?;
    let each = rows.chunk_each()?;
    let ranges = coalesce_chunks(dirty);
    if ranges.last().is_some_and(|&(_, end)| end > rows.chunks) {
        return Err("spoiled Rapid replay chunk exceeds the loaded context".into());
    }
    let kv_end = layout
        .weights
        .checked_add(layout.kv)
        .ok_or("Direct cache overflow")?;
    let mut raw: Vec<(u64, u64)> = Vec::with_capacity(rows.caches.len() * ranges.len());
    for (cache, chunk_bytes) in rows.caches.into_iter().zip(each) {
        let base = cache
            .address()
            .checked_sub(model.address())
            .ok_or("append-only cache outside model allocation")?;
        for &(c_lo, c_hi) in &ranges {
            let off = base
                .checked_add(c_lo.checked_mul(chunk_bytes).ok_or("Direct cache chunk overflow")?)
                .ok_or("Direct cache offset overflow")?;
            let len = (c_hi - c_lo)
                .checked_mul(chunk_bytes)
                .ok_or("Direct cache length overflow")?;
            let end = off.checked_add(len).ok_or("Direct cache range overflow")?;
            if off < layout.weights || end > kv_end {
                return Err("append-only cache chunk outside K/V region".into());
            }
            raw.push((off, len));
        }
    }
    raw.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(raw.len());
    for (off, len) in raw {
        match merged.last_mut() {
            Some((prev_off, prev_len)) if *prev_off + *prev_len > off => {
                return Err("overlapping append-only cache chunks".into());
            }
            Some((prev_off, prev_len)) if *prev_off + *prev_len == off => {
                *prev_len += len;
            }
            _ => merged.push((off, len)),
        }
    }
    merged
        .into_iter()
        .map(|(off, len)| Ok(model.subspan(off, len)?))
        .collect()
}

fn zero_source(draft: &Proposer) -> Result<Span> {
    match draft {
        Proposer::Flash(device) => device.zero(),
        Proposer::Seed(reset) => Ok(reset.zero()),
        Proposer::Lanes(zero) => Ok(*zero),
    }
}

/// The rows in front of the planner's tiles when a replay goes on at `pos`: the planner starts on
/// a multiple of 8, and a forced reply step takes each row before that.
// TODO(proof #1217): the single rows and the tiles behind them cover [pos, end) once.
fn single_rows(pos: usize, end: usize) -> usize {
    pos.next_multiple_of(8).min(end).saturating_sub(pos)
}

/// The prompt the planner is asked about when a replay goes on behind `pos` rows with `ids`. It looks at
/// the rows from its cursor on and at the prompt's length, so the rows in front stand for their count.
// TODO(proof #1217): no tile depends on a row in front of the cursor it starts at.
fn behind(pos: usize, ids: &[i32]) -> Vec<i32> {
    let mut prompt = vec![0; pos];
    prompt.extend_from_slice(ids);
    prompt
}

struct Adapter<'a, 's, 'p> {
    owner: &'a mut Resident<'s, 'p>,
    on: &'a mut reports::Counters,
    lane: Lane,
    scores: Option<(usize, bool, usize)>,
    free: Option<usize>,
    wide: Vec<usize>,
    replay: Replay,
}
pub(in crate::engine::qwen4::direct) fn screen(
    c: &Config,
    owner: &mut Resident<'_, '_>,
    on: &mut reports::Counters,
) -> Result<()> {
    let s = &owner.session;
    let wide = s
        .pairs
        .iter()
        .map(|p| p.plan.rows as usize)
        .filter(|&t| t > 8)
        .chain(s.block.as_ref().map(|b| b.rows))
        .collect();
    let lane = Lane::new(s);
    let mut a = Adapter {
        owner,
        on,
        lane,
        scores: None,
        free: None,
        wide,
        replay: Replay::default(),
    };
    rapid_family::screen(c, &mut a)?;
    rapid_family::retire_selected(a.owner.session.s, &mut a.free)?;
    a.owner.verify()
}

impl Adapter<'_, '_, '_> {
    /// Reads `prompt` from the lane's cursor to its end.
    // TODO(proof #1217): prompt padding never contributes to position or to the scored row, and
    // no prompt is read here in other programs than serving reads it in.
    fn prompt(&mut self, ids: &[i32]) -> Result<()> {
        let s = &mut self.owner.session;
        let lane = &mut self.lane;
        let (edge, near, limit) = (s.in_place, s.near, lane.limit);
        let final_block = s.block.as_ref().filter(|b| b.has_readout()).map(|b| b.rows);
        let block = |from, settled| {
            let wide = if from < edge && !near {
                &[][..]
            } else {
                &self.wide
            };
            request::prompt_tile(ids, from, limit, wide, settled, None, edge, final_block)
        };
        while lane.pos < ids.len() {
            let (input, n) = block(lane.pos, lane.settled())?;
            let end = lane.pos + n;
            let last = end == ids.len();
            let next = if last {
                None
            } else {
                block(end, true).ok().map(|b| b.0)
            };
            let t = input.len();
            let readout = last && final_block == Some(t);
            note_chunks(&mut self.replay.dirty, lane.pos, t);
            let mut r = if s.block.as_ref().is_some_and(|b| b.rows == t) {
                s.read_block(lane, &input, next, &crate::signals::term_requested)?
                    .ok_or("interrupted Rapid block")?
            } else {
                s.step_with(lane, &input, Some(n), next)?
            };
            if readout {
                s.finish_block(lane, &mut r)?;
            }
            s.live.prefill_progress(end as u64);
            if last {
                self.scores = Some(scored_row(t, lane.odd, n, readout));
                // (the prompt's last tile has scores, and the step or block readout has read the card's pick)
                self.replay.pick = r.tokens.get(n - 1).copied();
            }
            lane.advance(&input, n)?;
            if !last || readout {
                s.settle(lane, t)?;
            }
            drop(r);
        }
        Ok(())
    }
    fn restart(&mut self, prefix: &[i32]) -> Result<()> {
        self.owner.before_request(self.on)?;
        let s = &mut self.owner.session;
        s.room.request()?;
        s.soil();
        s.ahead = None;
        s.old_rows.begin();
        if s.old_rows.unsure() {
            self.owner.draft.clear_rows(s)?;
        }
        self.lane = self.owner.draft.fresh(s)?;
        self.lane.edge = s.in_place;
        self.scores = None;
        self.replay = Replay::default();
        self.prompt(prefix)
    }
    /// The lane takes the row of the last forced reply step, as a reply takes the token it chose.
    // TODO(proof #1217): every row of the stream advances the lane once, in order.
    fn commit(&mut self) -> Result<()> {
        match self.replay.stepped.take() {
            Some(id) => self.lane.advance(&[id], 1),
            None => Ok(()),
        }
    }
    /// One forced reply step at the lane's cursor: serving's single-row step, which the lane takes
    /// before the next call ([`Self::commit`]).
    fn step(&mut self, id: i32) -> Result<()> {
        note_chunks(&mut self.replay.dirty, self.lane.pos, 1);
        let s = &mut self.owner.session;
        let reply = s.step(&mut self.lane, &[id])?;
        self.scores = Some((1, self.lane.odd, 0));
        self.replay.pick = reply.tokens.first().copied();
        self.replay.stepped = Some(id);
        Ok(())
    }
    fn evaluate(&mut self, ids: &[i32], pos: usize, decode: bool) -> Result<()> {
        self.commit()?;
        if !decode {
            return self.prompt(ids);
        }
        if self.lane.pos != pos || ids.len() != 1 || self.replay.torn {
            return Err("wrong Qwen4 decode position".into());
        }
        self.step(ids[0])
    }
    /// Reads `ids` behind the `pos` rows of the request: as a prompt that ends with them and goes on
    /// from a kept position at `pos`.
    // TODO(proof #1217): a replay reads its rows in order, each once, and none at or past
    // the context of the load; a failed read leaves a request that only a reset or a rewind continues.
    fn read(&mut self, ids: &[i32], pos: usize) -> Result<()> {
        self.commit()?;
        if self.replay.torn {
            return Err("Rapid replay cannot go on behind a failed read: only a reset or a rewind does".into());
        }
        let end = crate::engine::direct_state::replay::rows_end(pos, ids.len(), self.lane.pos, self.lane.limit)?;
        self.replay.torn = true;
        self.scores = None;
        self.replay.pick = None;
        let single = single_rows(pos, end);
        let rows = rapid_family::rows();
        for &id in &ids[..single] {
            rapid_family::bound(rapid_family::measures(true, rows, true), || self.step(id))?;
            self.commit()?;
        }
        if single < ids.len() {
            // (only a settled lane starts a wide tile)
            settled(&mut self.owner.session, &mut self.lane)?;
            let prompt = behind(self.lane.pos, &ids[single..]);
            rapid_family::bound(rapid_family::measures(true, rows, false), || self.prompt(&prompt))?;
        }
        self.replay.torn = false;
        Ok(())
    }
    /// Keeps the request's position in `slot`, in place of what that slot held.
    // TODO(proof #1217): a mark holds every byte past the append-only rows that a step behind it
    // reads before it writes it, and the lane of the rows in front of it; none is taken inside a failed read.
    fn keep(&mut self, slot: usize) -> Result<bool> {
        let slot = rapid_family::mark_slot(slot)?;
        self.commit()?;
        if self.replay.torn {
            return Err("Rapid replay cannot mark a position inside a failed read".into());
        }
        let s = &mut self.owner.session;
        if s.old_rows.unsure() {
            return Err(
                "Rapid replay cannot mark a position behind scores that were not finite or an unfinished step"
                    .into(),
            );
        }
        s.lease.verify()?;
        let lane = &mut self.lane;
        if (lane.pos as u64).is_multiple_of(kept::SAVED_GRID) {
            settled(s, lane)?;
        }
        let layout = &s.pairs[0].plan.layout;
        let model = s.buf.model.span();
        let mut state = vec![];
        for (at, bytes) in marked_state(layout, lane.pos, lane.settled())? {
            let span = model.subspan(at, bytes)?;
            state.push((span, s.buf.read(s.s, span)?));
        }
        let lines = s.buf.read(s.s, s.buf.ids.span())?;
        self.replay.dirty.clear();
        self.replay.marks.insert(slot, Mark { lane: lane.clone(), state, lines });
        Ok(true)
    }
    /// Returns to the mark in `slot`, shallower or deeper than the last row read. Finite rows stay as they
    /// are: those below the mark are the ones it was taken behind, and a row from it on is written again
    /// before it counts, as behind a rejected draft. If a step since the last reset, mark or rewind failed or
    /// left scores that were not finite, its written 4,096-row chunks are zeroed first provided none holds a
    /// row below the mark.
    // TODO(proof #1217): behind a rewind the lane, the state it reads and the token lines are those
    // of the mark, the mark stays, and no row is gone on from whose numbers may not be finite.
    fn back(&mut self, slot: usize) -> Result<()> {
        let key = rapid_family::mark_slot(slot)?;
        let Some(mark_pos) = self.replay.marks.get(&key).map(|m| m.lane.pos) else {
            return Err(format!("Rapid replay has no mark in slot {slot}").into());
        };
        let s = &mut self.owner.session;
        s.lease.verify()?;
        let clear = if s.old_rows.unsure() {
            let plan = s.pairs[0].plan;
            let spans = spoiled_cache_spans(
                s.buf.model.span(),
                &plan.layout,
                plan.max_ctx,
                mark_pos,
                &self.replay.dirty,
            )?;
            Some((zero_source(&self.owner.draft)?, spans))
        } else {
            None
        };
        // (a failed clear or copy leaves a request that only a reset or a rewind continues)
        self.replay.torn = true;
        self.replay.stepped = None;
        self.replay.pick = None;
        self.scores = None;
        if let Some((zero, spans)) = clear {
            reset::once(s, zero, &spans)?;
            s.old_rows.cleared();
        }
        self.replay.dirty.clear();
        let m = &self.replay.marks[&key];
        for (span, bytes) in &m.state {
            s.buf.put(s.s, *span, bytes)?;
        }
        s.buf.put(s.s, s.buf.ids.span(), &m.lines)?;
        // (nothing read ahead or copied for another position counts here)
        s.ahead = None;
        s.soil();
        // (the next step writes its control word again)
        self.lane = Lane { device_rp_first: None, ..m.lane.clone() };
        self.replay.torn = false;
        Ok(())
    }
}

/// `(width, odd, row)` of the last prompt row's scores behind a final tile or final block readout.
// TODO(proof #1217): a final block readout writes row 0 of the even one-row step; every other
// final tile writes row `n - 1` of its own width and parity before the lane advances.
fn scored_row(t: usize, odd: bool, n: usize, readout: bool) -> (usize, bool, usize) {
    if readout {
        (1, false, 0)
    } else {
        (t, odd, n - 1)
    }
}

/// How a lane that is not settled gets there before a wide tile.
#[derive(Debug, PartialEq)]
enum Settling {
    /// It is settled, or its last step was a tile above 64 rows, which the engine settles itself.
    Nothing,
    /// The copy between two tiles of a prompt, behind a full tile of a width that has one.
    Tile,
    /// The copy of a whole side, behind single steps: what a step of a width without odd programs runs.
    Turn,
    /// Through the host, as a position that is kept settles.
    Host,
}

/// The way to settle a lane that is `odd` at `slot` behind a step of `prev` rows. `tile`: a full tile of
/// `prev` rows has a copy. `turn`: the session has the copy of a whole side.
// TODO(proof #1217): every way leaves side 0 with the state at the lane's cursor and the lane
// even at slot 0, and a lane that is not settled behind a step of up to 64 rows always has one.
fn settling(odd: bool, slot: usize, prev: usize, tile: bool, turn: bool) -> Settling {
    if (!odd && slot == 0) || prev as u64 > RING {
        Settling::Nothing
    } else if odd && slot + 1 == prev && tile {
        Settling::Tile
    } else if odd && slot == 0 && turn {
        Settling::Turn
    } else {
        Settling::Host
    }
}

/// Settles `lane` where it stands behind steps of up to 64 rows, with the engine's own copies.
fn settled(s: &mut Session<'_, '_>, lane: &mut Lane) -> Result<()> {
    let tile = s.settle.as_ref().is_some_and(|x| x.covers(lane.prev));
    match settling(lane.odd, lane.slot, lane.prev, tile, s.settle.is_some()) {
        Settling::Nothing => Ok(()),
        Settling::Tile => s.settle(lane, lane.prev),
        Settling::Turn => s.settle.as_ref().ok_or("no copy of a whole side")?.turn(s.s, lane),
        Settling::Host => settle::ahead(s.s, s.buf.model, &s.pairs[0].plan.layout, lane),
    }
}

fn row(s: &Session<'_, '_>, t: usize, odd: bool, i: usize) -> Result<Span> {
    let p = s
        .pairs
        .iter()
        .find(|p| p.plan.rows == t as u64)
        .ok_or("missing Qwen4 readout width")?;
    request::logits_row(p.bindings.tensor("logits", odd)?, t, i)
}

impl rapid_family::Resident for Adapter<'_, '_, '_> {
    fn ready(&mut self, c: &Config) -> Reply<()> {
        c.live
            .set_phase("loading", "Rapid Qwen4 PLE table into RAM");
        self.owner
            .session
            .ple
            .start_direct_ram("ram".parse()?, None)
            .map_err(|e| format!("Rapid requires the Qwen4 PLE table in RAM: {e}"))?;
        let mut progress = (0, Instant::now());
        loop {
            c.available()?;
            let stats = self.owner.session.ple.tables[0].1.stats();
            if resident(stats)? {
                return Ok(());
            }
            if stats.loaded_chunks != progress.0 {
                progress = (stats.loaded_chunks, Instant::now());
                c.live.set_phase(
                    "loading",
                    format!(
                        "Qwen4 PLE RAM {}/{} chunks",
                        stats.loaded_chunks, stats.total_chunks
                    ),
                );
            } else if progress.1.elapsed().as_secs() >= 60 {
                return Err(format!(
                    "Qwen4 PLE RAM load stalled at {}/{} chunks",
                    stats.loaded_chunks, stats.total_chunks
                ));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    fn check_sample(&self) -> Reply<()> {
        if !resident(self.owner.session.ple.tables[0].1.stats())? {
            return Err("Qwen4 PLE table lost RAM residency".into());
        }
        Ok(())
    }

    fn retire(&mut self) -> Reply<()> {
        self.owner
            .verify()
            .and_then(|_| rapid_family::retire_selected(self.owner.session.s, &mut self.free))
            .map_err(|e| e.to_string())
    }
    fn control_pages(&self) -> Option<usize> {
        Some(rapid_family::free_command_pages(self.owner.session.s))
    }
    fn command_pool_pages(&self) -> Option<(usize, usize)> {
        Some((
            self.owner.session.s.free_command_pages(),
            self.owner.session.s.total_command_pages(),
        ))
    }
    fn rebind(&mut self, _: usize, _: usize) -> std::result::Result<(), rapid_family::RebindError> {
        let s = &mut self.owner.session;
        rapid_family::bind_selected(s.s, || Ok(s.lease.before_program()?))
    }
    fn reset(&mut self, prefix: &[i32]) -> Reply<()> {
        self.restart(prefix).map_err(|e| e.to_string())
    }
    fn forward(&mut self, ids: &[i32], pos: usize, decode: bool) -> Reply<()> {
        let candidate = rapid_family::measures(rapid_family::replaying(), rapid_family::rows(), decode);
        rapid_family::bound(candidate, || self.evaluate(ids, pos, decode)).map_err(|e| e.to_string())
    }
    fn scores(&mut self) -> Reply<Vec<f32>> {
        let s = &mut self.owner.session;
        let (t, odd, i) = self.scores.ok_or("missing scored row")?;
        let at = row(s, t, odd, i).map_err(|e| e.to_string())?;
        let bytes = s.buf.read(s.s, at).map_err(|e| e.to_string())?;
        let out: Vec<f32> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .map(crate::fp8::bf16_to_f32)
            .collect();
        if out.iter().any(|x| !x.is_finite()) {
            s.old_rows.read(false);
        }
        Ok(out)
    }

    // Serving's prompt tiles and blocks from any position, behind single reply steps up to the next
    // multiple of 8. A candidate's programs run in place of the control's where it changes their kind.
    fn extend(&mut self, ids: &[i32], pos: usize) -> Reply<()> {
        // (a long stream is many requests' worth of programs: the reports are looked after as before each)
        self.owner.before_request(self.on).map_err(|e| e.to_string())?;
        self.read(ids, pos).map_err(|e| e.to_string())
    }
    // The card's own pick behind the last row: every step with scores returns one.
    fn pick(&mut self) -> Reply<i32> {
        self.replay.pick.ok_or_else(|| "Rapid replay has read no row with a pick behind it".into())
    }
    // Marks are host memory of the adapter: `retire` and `rebind` leave them and the state on the card
    // alone, and a `reset` drops them all.
    fn mark(&mut self, slot: usize) -> Reply<bool> {
        self.keep(slot).map_err(|e| e.to_string())
    }
    fn rewind(&mut self, slot: usize) -> Reply<()> {
        self.back(slot).map_err(|e| e.to_string())
    }
}

// TODO(proof #1217): every chunk and byte must be in RAM with no disk fallback or corrupt chunks.
fn resident(s: crate::engine::qwen4_ple::PleLookupStats) -> Reply<bool> {
    if s.total_chunks == 0 || s.total_bytes == 0 || s.corrupt_chunks != 0 || s.disk_rows != 0 {
        return Err(format!(
            "Qwen4 PLE requires an intact RAM table with zero disk lookups: {s:?}"
        ));
    }
    Ok(s.loaded_chunks == s.total_chunks && s.loaded_bytes == s.total_bytes)
}

#[test]
fn rapid_requires_full_ple_residency() {
    use crate::engine::qwen4_ple::PleLookupStats as Stats;
    let full = Stats {
        total_chunks: 2,
        loaded_chunks: 2,
        loaded_bytes: 10,
        total_bytes: 10,
        ..Default::default()
    };
    assert_eq!(resident(full), Ok(true));
    assert_eq!(
        resident(Stats {
            loaded_chunks: 1,
            ..full
        }),
        Ok(false)
    );
    assert_eq!(
        resident(Stats {
            loaded_bytes: 9,
            ..full
        }),
        Ok(false)
    );
    assert!(resident(Stats {
        disk_rows: 1,
        ..full
    })
    .is_err());
    assert!(resident(Stats {
        corrupt_chunks: 1,
        ..full
    })
    .is_err());
    assert!(resident(Stats::default()).is_err());
}

#[test]
fn rapid_control_lowers_serving_prompt_and_step_with_the_same_companions() -> Result<()> {
    let spec = crate::engine::qwen4::tests::spec_35b();
    let (input, n) = request::prompt_block(&[1; 31], 0, 4096, &[32, 64], true, None, 4096)?;
    assert_eq!(n, 31);
    for (t, index) in [(input.len(), n - 1), (1, 0)] {
        let p = RowsPlan::build_replay_ctx(&spec, t as u64, 4096)?;
        let [model, scratch, id_lines, storage] = step_spans(&p, ROUTE_ARENA)?;
        for odd in [false, true] {
            let b = Bound {
                p: &p,
                b: p.bind(model, scratch)?,
                odd,
                id_lines,
                prefill_commit: false,
            };
            let scores = b.b.tensor("logits", odd)?;
            let last = request::logits_row(scores, t, index)?;
            assert_eq!(
                last.address() - scores.address(),
                (index * 2 * VOCAB) as u64
            );
            let lower = || b.lower_paired(storage, Reach::whole(&p));
            let native = lower()?;
            let rapid = rapid_family::recording(|| rapid_family::control(n, 0, lower))?;
            assert!(!native.ops.is_empty());
            assert_eq!(rapid.labels, native.labels);
            assert_eq!(rapid.pairs, native.pairs);
            assert_eq!(rapid.published, native.published);
            assert_eq!(rapid.stock, native.stock);
            assert_eq!(rapid.recurrences, native.recurrences);
            assert_eq!(rapid.ops.len(), native.ops.len());
            for (a, b) in rapid.ops.iter().zip(&native.ops) {
                match (a, b) {
                    (Work::Routed(_, n), Work::Routed(_, m)) => assert_eq!(n, m),
                    (Work::Kernel(p, _, x), Work::Kernel(q, _, y)) => {
                        assert_eq!((p.file, x), (q.file, y));
                        assert_eq!(a.operands(), b.operands());
                    }
                    (Work::Matrix(_), Work::Matrix(_)) => {
                        assert_eq!(a.stock(), b.stock());
                        assert_eq!(a.operands(), b.operands());
                    }
                    _ => panic!("different operation in the control"),
                }
            }
        }
    }
    Ok(())
}

#[test]
fn rapid_control_lowers_block_readout_with_the_same_companions_and_scored_row() -> Result<()> {
    use crate::engine::qwen4::{direct::decode::resolved_fp8_spec, tests::spec_35b};
    assert_eq!(scored_row(2048, false, 2048, true), (1, false, 0));
    assert_eq!(scored_row(32, true, 17, false), (32, true, 16));
    for spec in [spec_35b(), resolved_fp8_spec(true)] {
        let p = RowsPlan::build_replay_ctx(&spec, 1, 262_144)?;
        let [model, scratch, id_lines, storage] = step_spans(&p, ROUTE_ARENA)?;
        let bindings = p.bind(model, scratch)?;
        let scores = bindings.tensor("logits", false)?;
        let first = request::logits_row(scores, 1, 0)?;
        assert_eq!(first.address(), scores.address());
        assert_eq!(first.bytes(), (2 * VOCAB) as u64);
        let b = Bound {
            p: &p,
            b: bindings,
            odd: false,
            id_lines,
            prefill_commit: false,
        };
        let lower = || b.lower_paired_steered(storage, Reach::whole(&p), None);
        let native_seq = lower()?;
        let rapid_seq = rapid_family::recording(|| rapid_family::control(1, 0, lower))?;
        let native = block::last_layer(&native_seq)?;
        let rapid = block::last_layer(&rapid_seq)?;
        assert_eq!(native.layers, 1);
        assert_eq!(native.labels.last().map(String::as_str), Some("argmax"));
        assert_eq!(rapid.labels, native.labels);
        assert_eq!(rapid.pairs, native.pairs);
        assert_eq!(rapid.ops.len(), native.ops.len());
        for (a, b) in rapid.ops.iter().zip(native.ops) {
            match (a, b) {
                (Work::Routed(_, n), Work::Routed(_, m)) => assert_eq!(n, m),
                (Work::Kernel(p, _, x), Work::Kernel(q, _, y)) => {
                    assert_eq!((p.file, x), (q.file, y));
                    assert_eq!(a.operands(), b.operands());
                }
                (Work::Matrix(_), Work::Matrix(_)) => {
                    assert_eq!(a.stock(), b.stock());
                    assert_eq!(a.operands(), b.operands());
                }
                _ => panic!("different operation in block readout control"),
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod replay_tests {
    use super::*;

    /// The tiles `(row, rows of the tile, rows of the stream)` that read `[pos, end)` behind the single
    /// rows, as [`Adapter::read`] asks the planner for them. Every tile above 8 rows settles its lane,
    /// as the planner's own tests take it.
    fn tiles(wide: &[usize], limit: usize, pos: usize, end: usize) -> Vec<(usize, usize, usize)> {
        let stream = vec![1; end];
        let (mut pos, mut settled, mut out) = (pos + single_rows(pos, end), true, vec![]);
        while pos < end {
            let (input, n) = request::prompt_block(&stream, pos, limit, wide, settled, None, 0).unwrap();
            out.push((pos, input.len(), n));
            (pos, settled) = (pos + n, input.len() > 8);
        }
        assert_eq!(pos, end);
        out
    }

    #[test]
    fn the_planner_reads_no_row_in_front_of_its_cursor() {
        let real: Vec<i32> = (0..20_000).map(|i| 7 + i % 1000).collect();
        for wide in LOADS {
            for (pos, end) in [(0, 4096), (8, 300), (4096, 4096 + 2048), (8192 + 64, 20_000), (128, 131), (16_384, 16_385)] {
                for settled in [true, false] {
                    let own = request::prompt_block(&real[..end], pos, 1 << 20, wide, settled, None, 0).unwrap();
                    assert_eq!(request::prompt_block(&behind(pos, &real[pos..end]), pos, 1 << 20, wide, settled, None, 0).unwrap(), own, "{wide:?} {pos} {end}");
                }
            }
        }
        assert_eq!(behind(3, &[5, 6]), [0, 0, 0, 5, 6]);
    }

    /// The loads a replay may meet: tiles of up to 64 rows alone, wide tiles, and blocks of them.
    const LOADS: [&[usize]; 5] = [&[32, 64], &[32, 64, 256], &[32, 64, 128, 256, 512], &[32, 64, 512, 2048], &[32, 64, 128, 256, 512, 1024]];

    #[test]
    fn single_rows_lead_to_the_next_multiple_of_eight_or_the_end() {
        for pos in 0..70 {
            for end in pos..pos + 20 {
                let n = single_rows(pos, end);
                assert!(pos + n <= end && n < 8);
                assert!((pos + n).is_multiple_of(8) || pos + n == end, "{pos} {end}");
                assert!(n == 0 || !pos.is_multiple_of(8));
            }
        }
        assert_eq!((single_rows(0, 0), single_rows(8, 4096), single_rows(1025, 4096), single_rows(1025, 1027)), (0, 0, 7, 2));
    }

    /// A piece of a stream is read as a prompt that ends with it: every row once, wide tiles and blocks
    /// from multiples of 128, and its last rows, up to as many as the narrowest wide tile has, in tiles
    /// with scores. So the last row of every piece has scores and the card's pick, with no program more.
    #[test]
    fn a_piece_ends_in_tiles_with_scores_and_reads_the_rest_wide() {
        let limit = 1 << 20;
        for wide in LOADS {
            let narrowest = wide.iter().copied().find(|&t| t > 64);
            let widest = wide.iter().copied().max().unwrap();
            for chunk in [128, 512, 1024, 2048, 4096, 16_384, 2048 + 128, 4096 + 512, 3 * 2048 + 512] {
                for at in [0, chunk, 5 * chunk, 1_048_576 - chunk] {
                    let read = tiles(wide, limit, at, at + chunk);
                    let mut row = at;
                    for &(pos, t, n) in &read {
                        assert_eq!((pos, n), (row, t), "{wide:?} {chunk}: a full tile behind the one before");
                        assert!(t <= 64 || (pos.is_multiple_of(128) && wide.contains(&t)), "{wide:?} {chunk} {pos} {t}");
                        row += n;
                    }
                    assert!(read.last().is_some_and(|r| r.1 <= 64), "{wide:?} {chunk} at {at}: a last tile without scores");
                    let scored: usize = read.iter().rev().take_while(|r| r.1 <= 64).map(|r| r.2).sum();
                    assert_eq!(scored, narrowest.map_or(chunk, |t| (chunk - 1) % t + 1), "{wide:?} {chunk} at {at}");
                    assert!(scored >= 128.min(chunk));
                    // all rows in front of those go to the widest tiles that fit in front of them
                    let front = chunk - scored;
                    let top: usize = read.iter().filter(|r| r.1 == widest).map(|r| r.2).sum();
                    assert!(widest <= 64 || top == front / widest * widest, "{wide:?} {chunk} at {at}: {top} of {front}");
                }
            }
        }
    }

    /// One cycle of the replay's grid: a read of 1,024 - n rows from a multiple of 1,024, then n reply steps.
    /// Every read starts with the widest tile of up to 512 rows the load has, where more rows than that
    /// follow, ends in a tile with scores, and never holds a block: one piece is too short for it.
    #[test]
    fn every_cycle_of_the_grid_reads_wide_and_ends_in_a_tile_with_scores() {
        let limit = 1 << 20;
        for wide in LOADS {
            for n in 0..=512 {
                for at in [0, 1024, 8192, limit - 1024] {
                    let rows = 1024 - n;
                    let read = tiles(wide, limit, at, at + rows);
                    assert_eq!(read[0].0, at, "{wide:?} {n}: the grid needs no single rows");
                    assert_eq!(read.iter().map(|r| r.2).sum::<usize>(), rows);
                    let first = wide.iter().copied().filter(|&t| t < rows).max().unwrap();
                    assert_eq!(read[0].1, first, "{wide:?} {n} at {at}");
                    assert!(read.iter().all(|r| r.1 <= 1024) && read.last().unwrap().1 <= 64, "{wide:?} {n} at {at}");
                    // (only the last tile is padded: the steps then write the positions its padding covered)
                    assert!(read[..read.len() - 1].iter().all(|r| r.1 == r.2), "{wide:?} {n} at {at}");
                }
            }
        }
    }

    /// One block of the walk: a read of 4,096 - n rows from a multiple of 4,096, then n reply steps. A load
    /// with the 2,048-row block reads the first rows of every such read with it, the widest tiles follow, and
    /// the read ends in a tile with scores. Only that last tile is padded.
    #[test]
    fn every_block_of_the_walk_reads_a_prompt_block_and_ends_in_a_tile_with_scores() {
        let limit = 1 << 20;
        let loads: [&[usize]; 3] = [&[32, 64, 512, 2048], &[32, 64, 128, 256, 512, 2048], &[32, 64, 128, 256, 512]];
        for wide in loads {
            for n in [0, 1, 7, 8, 31, 32, 33, 64, 255, 256, 511, 512] {
                for at in [0, 4096, 8192, 262_144 - 4096, limit - 4096] {
                    let rows = 4096 - n;
                    let read = tiles(wide, limit, at, at + rows);
                    assert_eq!(read[0].0, at, "{wide:?} {n}: a multiple of 4,096 needs no single rows");
                    assert_eq!(read.iter().map(|r| r.2).sum::<usize>(), rows);
                    assert!(read[..read.len() - 1].iter().all(|r| r.1 == r.2) && read.last().unwrap().1 <= 64, "{wide:?} {n} at {at}");
                    let blocks = read.iter().filter(|r| r.1 == 2048).count();
                    assert_eq!(blocks, usize::from(wide.contains(&2048)), "{wide:?} {n} at {at}");
                    assert!(blocks == 0 || read[0].1 == 2048);
                    // behind the block every 512-row tile that still has rows behind it
                    let tiles512 = read.iter().filter(|r| r.1 == 512).count();
                    assert_eq!(tiles512, (rows - 2048 * blocks - 1) / 512, "{wide:?} {n} at {at}");
                    if n == 32 && wide.len() == 6 {
                        assert_eq!(read.iter().map(|r| r.1).collect::<Vec<_>>(), [2048, 512, 512, 512, 256, 128, 64, 32]);
                    }
                }
            }
        }
    }

    /// Simulates `Adapter::prompt` from `(pos, settled)` to `end`, returning
    /// `(tile_pos, tile_rows, valid_rows, readout, next_rows)` for every step and the final
    /// `(settled, scored_row)` state left behind it.
    fn prompt_walk(
        wide: &[usize],
        limit: usize,
        mut pos: usize,
        mut settled: bool,
        end: usize,
        edge: usize,
        near: bool,
        final_block: Option<usize>,
    ) -> (Vec<(usize, usize, usize, bool, Option<usize>)>, bool, (usize, bool, usize)) {
        let stream: Vec<i32> = (0..end as i32).map(|i| 1 + (i % 1000)).collect();
        let block = |from: usize, is_settled: bool| {
            let avail = if from < edge && !near { &[][..] } else { wide };
            request::prompt_tile(&stream, from, limit, avail, is_settled, None, edge, final_block)
        };
        let mut steps = Vec::new();
        let mut odd = !settled;
        let mut last_scores = None;
        while pos < end {
            let (input, n) = block(pos, settled).unwrap();
            let next_pos = pos + n;
            let last = next_pos == end;
            let next = if last {
                None
            } else {
                block(next_pos, true).ok().map(|b| b.0.len())
            };
            let t = input.len();
            let readout = last && final_block == Some(t);
            if last {
                last_scores = Some(scored_row(t, odd, n, readout));
            }
            odd = !odd;
            if !last || readout {
                odd = false;
                settled = true;
            } else {
                settled = !odd && n == 1;
            }
            steps.push((pos, t, n, readout, next));
            pos = next_pos;
        }
        (steps, settled, last_scores.expect("non-empty prompt walk"))
    }

    /// A load whose block has its own one-row readout ends a prompt in that block wherever serving
    /// does (`final_block`), scores row 0 of the even one-row step, and settles the lane so a kept
    /// mark or single-row decode step can follow directly.
    #[test]
    fn a_prompt_ending_in_a_block_with_readout_matches_serving_and_settles() -> Result<()> {
        let wide = [32, 64, 128, 256, 512, 2048];
        let limit = 1 << 20;
        for (pos, end) in [
            (0, 2048),
            (0, 4096),
            (2048, 4096),
            (4096, 8192),
            (4096, 8192 - 32),
            (0, 2047),
            (128, 2176),
            (64, 2112),
        ] {
            let stream = vec![1; end];
            for settled in [true, false] {
                for (edge, near) in [(0, false), (1024, false), (1024, true), (2048, false), (4096, false)] {
                    let avail = if pos < edge && !near { &[][..] } else { &wide[..] };
                    let plain = request::prompt_block(&stream, pos, limit, avail, settled, None, edge).unwrap();
                    let serving = request::prompt_tile(&stream, pos, limit, avail, settled, None, edge, Some(2048)).unwrap();
                    let uses_final_block = end - pos == 2048
                        && settled
                        && pos.is_multiple_of(128)
                        && (pos >= edge || near)
                        && !(pos < edge && edge < end);
                    assert_eq!(
                        plain != serving,
                        uses_final_block,
                        "pos={pos} end={end} settled={settled} edge={edge} near={near}"
                    );
                    if uses_final_block {
                        assert_eq!(serving.0.len(), 2048);
                        assert_eq!(serving.1, 2048);
                    }
                }
            }
        }

        // A 4,096-row walk block with --generate 0 (or a 4,096-row decode prefix reset) reads two
        // 2,048-row blocks: the first prefetches all 2,048 PLE rows of the final block, and the
        // second finishes with the one-row readout and settles the lane.
        let (steps, settled_after, scores) = prompt_walk(&wide, limit, 0, true, 4096, 0, false, Some(2048));
        assert_eq!(
            steps,
            vec![
                (0, 2048, 2048, false, Some(2048)),
                (2048, 2048, 2048, true, None),
            ]
        );
        assert!(settled_after);
        assert_eq!(scores, (1, false, 0));

        // Walk blocks with n > 0 generated tokens stay identical to final_block = None; n = 0 uses readout.
        for n in [0, 1, 7, 8, 31, 32, 33, 64, 255, 256, 511, 512] {
            for at in [0, 4096, 262_144 - 4096] {
                let (with_ro, ro_settled, ro_scores) =
                    prompt_walk(&wide, limit, at, true, at + 4096 - n, 0, false, Some(2048));
                if n == 0 {
                    assert_eq!(with_ro.len(), 2);
                    assert!(with_ro[1].3 && ro_settled);
                    assert_eq!(ro_scores, (1, false, 0));
                } else {
                    let (without_ro, _, plain_scores) =
                        prompt_walk(&wide, limit, at, true, at + 4096 - n, 0, false, None);
                    assert_eq!(with_ro, without_ro, "n={n} at={at}");
                    assert_eq!(ro_scores, plain_scores);
                }
            }
        }

        // Verify Lane state invariants behind a settled 2,048-row final block before a mark or 1-row step.
        let spec = crate::engine::qwen4::tests::spec_35b();
        let json = crate::json::parse_json(r#"{"ple_layer_ids":[1],"vocab_size":1000,"eos_token_id":7}"#)?;
        let cfg = crate::engine::qwen4_ple::PleConfig::from_text_config(&json)?.ok_or("missing test PleConfig")?;
        let layout = RowsPlan::build_ctx_capped(&spec, 8, 16_384, RING)?.layout;
        let mut lane = Lane::with_limit(&cfg, 16_384);
        lane.advance(&vec![3; 2048], 2048)?;
        assert_eq!((lane.pos, lane.odd, lane.prev, lane.slot), (2048, true, 2048, 2047));
        // Settle::tile resets (odd, slot) to (false, 0) while keeping prev = 2048.
        (lane.odd, lane.slot) = (false, 0);
        assert!(lane.settled());
        assert!(lane.slot < lane.prev);
        assert_eq!(settling(lane.odd, lane.slot, lane.prev, true, true), Settling::Nothing);
        assert_eq!(marked_state(&layout, lane.pos, lane.settled())?, kept::target_state(&layout)?);
        lane.advance(&[9], 1)?;
        assert_eq!((lane.pos, lane.odd, lane.prev, lane.slot), (2049, true, 1, 0));
        Ok(())
    }

    /// Behind forced reply steps the cursor is anywhere. Single rows and narrow tiles lead to the next
    /// multiple of 128, and the wide tiles go on from there.
    #[test]
    fn a_piece_behind_reply_steps_returns_to_wide_tiles() {
        let limit = 1 << 20;
        for wide in LOADS.into_iter().filter(|w| w.len() > 2) {
            let widest = wide.iter().copied().max().unwrap();
            for steps in [1, 2, 7, 8, 9, 63, 64, 65, 127, 129] {
                let (at, end) = (8192 + steps, 8192 + 4 * widest + 4096);
                let read = tiles(wide, limit, at, end);
                let first = read.iter().find(|r| r.1 > 64).expect("a wide tile");
                assert_eq!(first.0, at.next_multiple_of(128), "{wide:?} {steps}");
                assert_eq!(read[0].0, at + single_rows(at, end));
                let mut row = read[0].0;
                for &(pos, _, n) in &read {
                    assert_eq!(pos, row);
                    row += n;
                }
                assert_eq!(row, end);
            }
        }
    }

    /// A lane the loop of a replay can leave (behind a prompt's last tile, full or padded, and behind any
    /// number of single steps) settles before the next wide tile: with a copy on the card where the load has
    /// one, through the host otherwise, and a settled lane copies nothing.
    #[test]
    fn a_lane_behind_a_short_tile_or_single_steps_settles_before_a_wide_tile() {
        for (tile, turn) in [(false, false), (false, true), (true, true)] {
            for t in [8, 16, 32, 64] {
                for valid in 1..=t {
                    // (behind the tile the lane is odd at the slot of its last row, then each step flips it)
                    let full = valid == t;
                    let want = match (full && tile, valid == 1 && turn) {
                        (true, _) => Settling::Tile,
                        // (at slot 0 the copy of the whole side is the lane's state)
                        (false, true) => Settling::Turn,
                        (false, false) => Settling::Host,
                    };
                    assert_eq!(settling(true, valid - 1, t, tile, turn), want, "{t} {valid}");
                    for steps in 1..=4 {
                        let odd = steps % 2 == 0;
                        let want = match (odd, turn) {
                            (false, _) => Settling::Nothing,
                            (true, true) => Settling::Turn,
                            (true, false) => Settling::Host,
                        };
                        assert_eq!(settling(odd, 0, 1, false, turn), want, "{t} {valid} {steps}");
                    }
                }
            }
            // An even lane off slot 0 has no copy on the card, and a tile above 64 rows is not this helper's.
            assert_eq!(settling(false, 3, 8, tile, turn), Settling::Host);
            assert_eq!(settling(true, 127, 128, tile, turn), Settling::Nothing);
            assert_eq!(settling(false, 0, 512, tile, turn), Settling::Nothing);
        }
    }

    /// The marks of a replay in windows are taken on multiples of 4,096, behind any number of reply steps.
    /// The lane settles there, so each mark is what a kept position copies: a small part of the state.
    #[test]
    fn a_mark_at_the_start_of_a_block_is_a_kept_position() -> Result<()> {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let l = RowsPlan::build_ctx_capped(&spec, 8, 1 << 20, 8)?.layout;
        let whole = marked_state(&l, 4096 + 8, true)?;
        for pos in [0usize, 4096, 8192, 262_144 - 4096, (1 << 20) - 4096] {
            assert!((pos as u64).is_multiple_of(kept::SAVED_GRID));
            for steps in 0..=3 {
                for turn in [false, true] {
                    // (behind single steps the lane is at slot 0, odd behind an odd number of them)
                    let way = settling(steps % 2 == 1, 0, 1, false, turn);
                    assert_eq!(way == Settling::Nothing, steps % 2 == 0);
                    assert!(way != Settling::Tile);
                }
            }
            let mark = marked_state(&l, pos, true)?;
            assert_eq!(mark, kept::target_state(&l)?);
            let bytes = |m: &[(u64, u64)]| m.iter().map(|x| x.1).sum::<u64>();
            assert!(bytes(&mark) * 8 < bytes(&whole), "{pos}");
            // (every slot of a replay filled stays a small part of host memory)
            let slots = (0..).take_while(|&slot| rapid_family::mark_slot(slot).is_ok()).count() as u64;
            assert!(slots >= 8 && bytes(&mark) * slots <= 2 << 30);
        }
        Ok(())
    }

    /// On the grid of the kept positions a settled lane's mark is what a kept position copies. Anywhere
    /// else it is every state and step input behind the rows of the caches, which holds all of that.
    #[test]
    fn a_mark_holds_what_a_kept_position_does_or_all_state() -> Result<()> {
        let spec = crate::engine::qwen4::tests::spec_35b();
        for (ctx, widest) in [(8192, RING), (1 << 20, 8)] {
            let l = RowsPlan::build_ctx_capped(&spec, 8, ctx, widest)?.layout;
            let kept = kept::target_state(&l)?;
            let whole = (l.weights + l.kv, l.gather_offset - l.weights - l.kv);
            for pos in [0, 128, 4096, ctx as usize - 128] {
                assert_eq!(marked_state(&l, pos, true)?, kept, "{ctx} {pos}");
                assert_eq!(marked_state(&l, pos, false)?, [whole], "{ctx} {pos}: a lane that is not settled");
            }
            for pos in [1, 8, 64, 127, 129, 4096 + 64] {
                for settled in [true, false] {
                    assert_eq!(marked_state(&l, pos, settled)?, [whole], "{ctx} {pos}");
                }
            }
            assert!(whole.1 >= l.recurrent && kept.iter().all(|&(at, n)| at >= whole.0 && at + n <= whole.0 + whole.1));
            let small: u64 = kept.iter().map(|k| k.1).sum();
            assert!(small * 5 < whole.1, "{small} of {}", whole.1);
            eprintln!("Qwen4 at {ctx} positions: a mark on the grid keeps {small} bytes of state in {} ranges, one elsewhere {} bytes", kept.len(), whole.1);
        }
        let mut l = RowsPlan::build_ctx_capped(&spec, 8, 8192, RING)?.layout;
        l.gather_offset = l.weights + l.kv;
        assert!(marked_state(&l, 1, true).is_err());
        Ok(())
    }

    #[test]
    fn spoiled_chunks_cover_every_append_only_cache_and_preserve_rows_below_the_mark() -> Result<()> {
        let spec = crate::engine::qwen4::tests::spec_35b();
        for (ctx, widest) in [(16_384u64, RING), (262_144, 8)] {
            let plan = RowsPlan::build_ctx_capped(&spec, 8, ctx, widest)?;
            let l = &plan.layout;
            let chunks = ctx / KV_CHUNK;
            let base = 0x1001_6000_8000_0000;
            let model = Arena::hbm(base, l.bytes())?.backing();
            let caches = l.row_caches();
            assert!(!caches.is_empty());

            // Non-adjacent and contiguous dirty chunks at or behind the mark produce disjoint aligned spans.
            let mut dirty = BTreeSet::new();
            note_chunks(&mut dirty, (chunks as usize - 2) * KV_CHUNK as usize, 2048);
            note_chunks(&mut dirty, (chunks as usize - 1) * KV_CHUNK as usize + 17, 1);
            assert_eq!(coalesce_chunks(&dirty), [(chunks - 2, chunks)]);

            let mark_pos = (chunks as usize - 2) * KV_CHUNK as usize;
            let spans = spoiled_cache_spans(model, l, ctx, mark_pos, &dirty)?;
            assert!(!spans.is_empty());
            let mut prev_end = base + l.weights;
            let mut total = 0u64;
            for sp in &spans {
                assert!(sp.address().is_multiple_of(CACHE_LINE));
                assert!(sp.bytes() > 0 && sp.bytes().is_multiple_of(CACHE_LINE));
                assert!(sp.address() >= prev_end);
                assert!(sp.address() + sp.bytes() <= base + l.weights + l.kv);
                prev_end = sp.address() + sp.bytes();
                total += sp.bytes();
            }
            assert_eq!(total, (l.kv / chunks) * 2);

            // Clearing every chunk covers the whole append-only K/V region.
            let all_dirty: BTreeSet<u64> = (0..chunks).collect();
            let whole = spoiled_cache_spans(model, l, ctx, 0, &all_dirty)?;
            assert_eq!(whole.iter().map(|s| s.bytes()).sum::<u64>(), l.kv);

            // Fail-closed cases: unknown dirty chunks, dirty chunks in front of the mark, or out-of-range chunks.
            assert!(spoiled_cache_spans(model, l, ctx, 0, &BTreeSet::new()).is_err());
            assert!(spoiled_cache_spans(model, l, ctx, mark_pos + 1, &dirty).is_err());
            assert!(spoiled_cache_spans(model, l, ctx, (chunks as usize - 1) * KV_CHUNK as usize, &dirty).is_err());
            let mut oob = BTreeSet::new();
            oob.insert(chunks);
            assert!(spoiled_cache_spans(model, l, ctx, 0, &oob).is_err());
        }
        Ok(())
    }

    /// Simulates a full quick-mode replay round (control fill with marks, deepest-first candidate
    /// windows that leave NaN/Inf in HBM caches, shallowest-first control repeats, and a clean
    /// candidate behind them) on a model whose in-place attention and index scan multiply every
    /// cache chunk by `0.0` past the cursor.
    #[test]
    fn quick_replay_recovers_from_nonfinite_windows_and_restores_control_rows() -> Result<()> {
        const CHUNKS: usize = 20;
        const CTX: u64 = CHUNKS as u64 * KV_CHUNK;
        const WINDOWS: [(usize, usize); 4] = [(0, 3), (7, 9), (15, 17), (18, 20)];

        struct SimCard {
            model: Span,
            layout: Layout,
            // One representative f32 per (cache_index, chunk) in the simulated HBM slab, plus recurrent state.
            hbm_chunks: Vec<f32>,
            cache_spans: Vec<(u64, u64)>,
            state: f32,
            pos: usize,
            old_rows: old_rows::OldRows,
            dirty: BTreeSet<u64>,
            marks: BTreeMap<usize, (usize, f32)>,
        }

        impl SimCard {
            fn new() -> Result<Self> {
                let spec = crate::engine::qwen4::tests::spec_35b();
                let layout = RowsPlan::build_ctx_capped(&spec, 8, CTX, RING)?.layout;
                let model = Arena::hbm(0x1001_6000_8000_0000, layout.bytes())?.backing();
                let cache_spans = layout.row_caches();
                let n = cache_spans.len() * CHUNKS;
                Ok(Self {
                    model,
                    layout,
                    hbm_chunks: vec![0.0; n],
                    cache_spans,
                    state: 0.0,
                    pos: 0,
                    old_rows: old_rows::OldRows::default(),
                    dirty: BTreeSet::new(),
                    marks: BTreeMap::new(),
                })
            }

            fn mark(&mut self, slot: usize) -> Result<()> {
                if self.old_rows.unsure() {
                    return Err("cannot mark behind unsure rows".into());
                }
                self.dirty.clear();
                self.marks.insert(slot, (self.pos, self.state));
                Ok(())
            }

            fn rewind(&mut self, slot: usize) -> Result<()> {
                let &(mark_pos, saved_state) = self.marks.get(&slot).ok_or("missing mark")?;
                if self.old_rows.unsure() {
                    let spans = spoiled_cache_spans(self.model, &self.layout, CTX, mark_pos, &self.dirty)?;
                    let base = self.model.address();
                    for sp in spans {
                        let lo = sp.address() - base;
                        let hi = lo + sp.bytes();
                        for (ci, &(c_off, c_bytes)) in self.cache_spans.iter().enumerate() {
                            let per_chunk = c_bytes / CHUNKS as u64;
                            for ch in 0..CHUNKS {
                                let ch_lo = c_off + ch as u64 * per_chunk;
                                let ch_hi = ch_lo + per_chunk;
                                if ch_lo >= lo && ch_hi <= hi {
                                    self.hbm_chunks[ci * CHUNKS + ch] = 0.0;
                                }
                            }
                        }
                    }
                    self.old_rows.cleared();
                }
                self.dirty.clear();
                self.pos = mark_pos;
                self.state = saved_state;
                Ok(())
            }

            /// Writes block `b` (`b * 4096 .. (b + 1) * 4096`), reading every chunk `< b` with weight `1.0`
            /// and every chunk `>= b` across the whole context with weight `0.0` (so `0.0 * NaN = NaN`).
            fn run_block(&mut self, b: usize, inject: Option<f32>) -> f32 {
                assert_eq!(self.pos, b * KV_CHUNK as usize);
                note_chunks(&mut self.dirty, self.pos, KV_CHUNK as usize);
                self.old_rows.step();
                let val = inject.unwrap_or((b + 1) as f32 * 0.25);
                for ci in 0..self.cache_spans.len() {
                    self.hbm_chunks[ci * CHUNKS + b] = val;
                }
                let mut acc = self.state;
                for ci in 0..self.cache_spans.len() {
                    for ch in 0..CHUNKS {
                        let w = if ch <= b { 1.0 } else { 0.0 };
                        acc += w * self.hbm_chunks[ci * CHUNKS + ch];
                    }
                }
                self.state = acc;
                self.pos += KV_CHUNK as usize;
                self.old_rows.read(acc.is_finite());
                acc
            }
        }

        for bad_windows in [
            &[3usize][..],
            &[1usize][..],
            &[0usize][..],
            &[0, 1, 2, 3][..],
        ] {
            for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut card = SimCard::new()?;
                // 1. Control fill 0..20, marking window starts.
                let mut record = [0.0f32; CHUNKS];
                for b in 0..CHUNKS {
                    if let Some(slot) = WINDOWS.iter().position(|w| w.0 == b) {
                        card.mark(slot)?;
                    }
                    record[b] = card.run_block(b, None);
                    assert!(record[b].is_finite());
                }
                let control_hbm = card.hbm_chunks.clone();

                // 2. Candidate walks deepest-first and injects non-finite values in `bad_windows`.
                let mut cand_all_finite = true;
                for (slot, &(first, last)) in WINDOWS.iter().enumerate().rev() {
                    card.rewind(slot)?;
                    for b in first..last {
                        let inj = bad_windows.contains(&slot).then_some(poison);
                        let score = card.run_block(b, inj);
                        cand_all_finite &= score.is_finite();
                    }
                }
                assert!(!cand_all_finite);

                // If window 0 is currently spoiled, jumping straight to a deeper mark is refused.
                if bad_windows.contains(&0) {
                    assert!(card.rewind(3).is_err());
                }

                // 3. Control anchor repeats shallowest-first, clearing window 0 if needed and restoring all rows.
                for (slot, &(first, last)) in WINDOWS.iter().enumerate() {
                    card.rewind(slot)?;
                    for b in first..last {
                        let score = card.run_block(b, None);
                        assert_eq!(score.to_bits(), record[b].to_bits(), "anchor block {b}");
                    }
                }
                assert_eq!(card.hbm_chunks, control_hbm);
                assert!(!card.old_rows.unsure());
                assert_eq!(card.dirty, BTreeSet::from([18, 19]));

                // 4. Next healthy candidate walks deepest-first and matches the control bit for bit.
                for (slot, &(first, last)) in WINDOWS.iter().enumerate().rev() {
                    card.rewind(slot)?;
                    for b in first..last {
                        let score = card.run_block(b, None);
                        assert_eq!(score.to_bits(), record[b].to_bits(), "next candidate block {b}");
                    }
                }
            }
        }
        Ok(())
    }
}
