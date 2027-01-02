//! Replay the owner’s own serial, paired, paged and whole programs.
use super::*;
use crate::engine::{
    direct_state::replay::rows_end,
    rapid_family::{self, Budget, Config, Resident},
    rope::RopePlan,
};
type Reply<T> = std::result::Result<T, String>;

// TODO(proof #1217): allocate whole KV pages covering the logical trial limit.
fn capacity(logical: u32) -> u64 {
    u64::from(logical).next_multiple_of(super::super::KV_CHUNK)
}

fn load(c: &Config) -> Result<Load> {
    let mut cfg = c.engine_config()?;
    cfg.max_ctx = capacity(c.context);
    let cfg = super::super::engine::kept_config(&cfg, false)?;
    let (proposals, _, model) = super::super::engine::proposals(&cfg)?;
    if !matches!(proposals, super::super::engine::Proposals::Plain) {
        return Err("Rapid requires Qwen3 text generation without a drafter".into());
    }
    let rope = RopePlan::new(&model.rope_facts(), cfg.rope_scaling)?;
    rope.check_ctx(cfg.max_ctx, super::super::KV_CHUNK)?;
    Ok(Load {
        cfg,
        proposals,
        model,
        rope,
        remote: None,
        group: None,
        calib: None,
        steer: None,
        vision: None,
        h6: c.h6.clone(),
        nic: None,
        teardown: Default::default(),
    })
}
pub(crate) fn check(c: &Config) -> Reply<Budget> {
    (|| -> Result<_> {
        let l = load(c)?;
        rapid_family::check_tokens(&c.tokens, l.model.vocab)?;
        let cfg = &l.cfg;
        eprintln!(
            "Rapid Qwen3 serving tiles, {} logical positions in {} allocated",
            c.context, cfg.max_ctx
        );
        let (_, layout) = l.proposals.layout_observed_steered(
            &l.model,
            cfg.max_ctx,
            keeps(cfg),
            tall(cfg),
            observed(cfg),
            watched(cfg, &l.model),
            None,
        )?;
        let profile = command_profile(&l.model, &layout, keeps(cfg), false, None, None, [0, 0])?;
        let offers = command_sets(profile, &layout)?;
        let (_, ledger) = memory(
            &layout,
            0,
            offers.last().ok_or("no Direct command plans")?.plan,
        )?;
        Ok(Budget {
            blocks: l.model.n_layers as usize,
            usable: c.usable,
            arena: layout.bytes,
            weights: layout.weight_bytes,
            overhead: ledger[4],
        })
    })()
    .map_err(|e| e.to_string())
}
pub(crate) fn run(c: &Config) -> Reply<()> {
    crate::signals::register_direct()?;
    load(c)
        .and_then(|load| rapid_family::recording(|| super::run(load, Work::Rapid(c))))
        .map_err(|e| e.to_string())
}

/// Rows between the positions a whole prompt read starts a 512-row tile or a pair of 256 at.
const ALIGN: usize = 512;

/// One tile of a replayed stream: where it starts, its kind, the bank it reads, and whether the rows
/// behind it are read as another prompt part (it may be padded, and leaves the state for a step).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tile {
    pos: usize,
    kind: NextTile,
    odd: bool,
    last: bool,
}

/// Where a stream read from `pos` to `end` ends a prompt part: at the next multiple of [`ALIGN`]
/// when it starts off one (behind decode steps), and at `end`.
// TODO(proof #1217): the parts cover [pos, end) once, in order, and none is empty.
fn stops(pos: usize, end: usize) -> impl Iterator<Item = usize> {
    let aligned = pos.next_multiple_of(ALIGN);
    Some(aligned).filter(|&a| a > pos && a < end).into_iter().chain((end > pos).then_some(end))
}

/// The tiles that read rows `[pos, end)` of a stream whose state is in bank `odd`: each part of
/// [`stops`] in the tiles a prompt that ends there is read in from that row.
// TODO(proof #1217): the tiles cover [pos, end) once, in order, each is the tile serving
// reads a prompt of its part's end with at that row and bank, and one schedule of calls gives one
// list of tiles.
fn tiles(t: &Tiling, pos: usize, end: usize, odd: bool) -> Vec<Tile> {
    let (mut pos, mut odd, mut out) = (pos, odd, vec![]);
    for stop in stops(pos, end) {
        while pos < stop {
            let kind = t.next(pos, stop, odd, false);
            let rows = match kind {
                NextTile::One(_, n) | NextTile::Pair(n) => n,
                NextTile::Tall => 1024,
            };
            out.push(Tile { pos, kind, odd, last: pos + rows == stop });
            pos += rows;
            // (two tiles together leave the bank they started from: the even one)
            odd = matches!(kind, NextTile::One(..)) && !odd;
        }
    }
    out
}

/// A position a replay returns to: everything a later row takes from the rows before it, but the K/V
/// rows below it, which no later row writes. The next call behind a rewind reads rows, so the scores
/// and the pick of the marked row are not kept.
struct Mark {
    at: usize,
    odd: bool,
    /// Where the recurrent state lies ([`Halves::second`]).
    second: Option<bool>,
    /// The state outside the K/V caches, as `(offset, bytes)` of the slab.
    state: Vec<(u64, Vec<u8>)>,
}

/// `(offset, bytes)` of the state outside the K/V caches that a mark at `at` copies, in address
/// order. Attention keeps nothing else: a row at position p writes K/V row p alone and reads rows
/// up to its own, so the rows below a mark stay as they are and those from it on are written again
/// before any row reads them. Of a recurrence, a mark on a chunk boundary keeps what a kept
/// position copies: the state in front of the next chunk and the convolution rows of the bank `odd`
/// that the next tile or step reads; inside a chunk it adds that chunk's keys and pending rows.
// TODO(proof #1217): the ranges are disjoint, inside the state, hold no K/V byte and
// every byte outside the K/V caches that a tile or step from `(at, odd, second)` reads before
// writing it.
fn kept_state(l: &Layout, at: usize, odd: bool, second: bool) -> Result<Vec<(u64, u64)>> {
    if !l.seed || l.geom.draft_layers > 0 {
        return Err("Rapid replay mark requires a target-only Direct layout".into());
    }
    let chunk = crate::engine::direct_gdn::CHUNK as usize;
    let wide = crate::engine::direct_gdn::WIDE as usize;
    if second && (!l.geom.recurs() || !at.is_multiple_of(wide)) {
        return Err("recurrent state in the second half off an even chunk".into());
    }
    let non_kv = l
        .fields
        .iter()
        .filter(|(name, f)| f.offset >= l.weight_bytes && f.offset < l.state_end && !super::super::layout::kv(name))
        .count();
    let layers: Vec<usize> = l.geom.recurrent().collect();
    if non_kv != 5 * layers.len() {
        return Err("unexpected non-K/V state fields in Direct layout".into());
    }
    if layers.is_empty() {
        return Ok(vec![]);
    }
    let [_, values] = l.geom.recurrence;
    let [qkv, _] = l.geom.recurrent_widths();
    let (gs_bytes, cs_bytes) = (values * 128 * 128 * 4, qkv * 3 * 4);
    let slot = if second { 1 } else { (at / chunk) % 2 };
    let pending = !at.is_multiple_of(chunk);
    let bank = u8::from(odd);
    let mut fields = Vec::with_capacity((2 + 2 * usize::from(pending)) * layers.len());
    for &layer in &layers {
        let gs = l.fields.get(&format!("L{layer}_gs")).ok_or("missing recurrent state")?;
        if gs.offset < l.weight_bytes || gs.bytes != 2 * gs_bytes {
            return Err("unexpected recurrent state size".into());
        }
        fields.push((gs.offset + slot as u64 * gs_bytes, gs_bytes));
        if pending {
            for name in ["gk", "gd"] {
                let f = l.fields.get(&format!("L{layer}_{name}")).ok_or("missing chunk state")?;
                if f.offset < l.weight_bytes || f.bytes == 0 || !f.bytes.is_multiple_of(256) {
                    return Err("unexpected chunk state size".into());
                }
                let half = f.bytes / 2;
                fields.push((f.offset + slot as u64 * half, half));
            }
        }
        let cs = l.fields.get(&format!("#L{layer}.cs.{bank}")).ok_or("missing convolution state")?;
        if cs.offset < l.weight_bytes || cs.bytes == 0 || !cs.bytes.is_multiple_of(cs_bytes) {
            return Err("unexpected convolution state size".into());
        }
        fields.push((cs.offset, cs_bytes));
    }
    fields.sort_unstable();
    let mut out: Vec<(u64, u64)> = vec![];
    for (offset, bytes) in fields {
        let end = offset.checked_add(bytes).filter(|&end| end <= l.state_end).ok_or("state field past the state")?;
        match out.last_mut() {
            Some(last) if last.0 + last.1 > offset => return Err("overlapping state fields".into()),
            Some(last) if last.0 + last.1 == offset => last.1 = end - last.0,
            _ => out.push((offset, bytes)),
        }
    }
    Ok(out)
}

/// What a token replay keeps of the request between its calls.
#[derive(Default)]
struct Replay {
    /// Rows read since the last reset.
    at: usize,
    /// A readout ran behind the last of them: the card holds its scores and its pick.
    read: bool,
    /// That pick, once it was taken from the card.
    pick: Option<u32>,
    /// The marks by slot. They are host memory: only a reset drops them.
    marks: std::collections::BTreeMap<usize, Mark>,
}

struct Adapter<'a, 'r> {
    r: &'a mut Runner<'r>,
    odd: bool,
    free: Option<usize>,
    replay: Replay,
}
pub(super) fn screen(c: &Config, r: &mut Runner<'_>) -> Result<()> {
    let mut a = Adapter {
        r,
        odd: false,
        free: None,
        replay: Replay::default(),
    };
    rapid_family::screen(c, &mut a)?;
    rapid_family::retire_selected(a.r.s, &mut a.free)
}

impl Adapter<'_, '_> {
    /// Reads `ids` as rows `base..` of the request, as a prompt that ends with them: the one-row
    /// readout runs behind the last row, and behind no other.
    // TODO(proof #1217): a paired tile crosses both state banks and reads the last valid late row.
    fn prompt(&mut self, ids: &[i32], base: usize) -> Result<()> {
        let ids: Vec<_> = ids.iter().map(|&id| id as u32).collect();
        let all = tiles(&self.r.tiling(), base, base + ids.len(), self.odd);
        let count = all.len();
        for (i, t) in all.into_iter().enumerate() {
            check_stop()?;
            // (a part that ends at a boundary behind reply steps goes on: no readout there)
            let read = i + 1 == count;
            let at = t.pos - base;
            let end = match t.kind {
                NextTile::One(w, rows) => {
                    let mut padded = [0u32; 512];
                    padded[..rows].copy_from_slice(&ids[at..at + rows]);
                    self.r.tile(&padded[..w], t.pos as u32, t.odd, rows, t.last, false, None)?;
                    if read {
                        self.r.prompt_votes(w as u32, t.odd, rows, true, false)?;
                    }
                    self.odd = !t.odd;
                    t.pos + rows
                }
                pair => {
                    let (w, rows) = match pair {
                        NextTile::Pair(rows) => {
                            self.r.paired_prompt(t.pos, &ids[at..at + rows], false)?;
                            (ROWS, rows)
                        }
                        NextTile::Tall => {
                            self.r.paired_tall(t.pos, &ids[at..at + 1024], false, None)?;
                            (512, 1024)
                        }
                        _ => unreachable!(),
                    };
                    self.r.put("cursor", &[(t.pos + w) as u32])?;
                    if read {
                        self.r.prompt_votes(w as u32, true, rows - w, true, true)?;
                    }
                    self.odd = false;
                    t.pos + rows
                }
            };
            self.r.live.prefill_progress(end as u64);
        }
        Ok(())
    }

    /// The card's pick behind the request's last row.
    fn read_out(&mut self) -> Result<u32> {
        if !self.replay.read {
            return Err("Rapid replay has read no row to pick behind".into());
        }
        match self.replay.pick {
            Some(id) => Ok(id),
            None => {
                let id = self.r.get("tokens", 1)?[0];
                self.replay.pick = Some(id);
                Ok(id)
            }
        }
    }

    /// The request has read up to `at` with a readout behind its last row. `pick`: the card's token
    /// there, where a step has returned it.
    fn arrived(&mut self, at: usize, pick: Option<u32>) {
        self.replay.at = at;
        self.replay.read = true;
        self.replay.pick = pick;
    }

    /// Keeps the request's position in `slot`, in place of what that slot held.
    // TODO(proof #1217): a mark holds every state byte outside the K/V caches that a tile or step
    // behind it reads before writing it, and all the adapter knows of the rows in front of it; no
    // mark is taken of a request a failed read left.
    fn keep(&mut self, slot: usize) -> Result<bool> {
        let slot = rapid_family::mark_slot(slot)?;
        if self.replay.at == usize::MAX {
            return Err("Rapid replay cannot mark a position inside a failed read".into());
        }
        self.r.lease.before_program()?;
        self.r.s.audit_sobs()?;
        let second = self.r.halves.as_ref().map(Halves::second);
        let mut state = vec![];
        for (at, bytes) in kept_state(self.r.layout, self.replay.at, self.odd, second.unwrap_or(false))? {
            state.push((at, self.r.s.download_range(self.r.slab, at, bytes)?));
        }
        self.replay.marks.insert(slot, Mark { at: self.replay.at, odd: self.odd, second, state });
        Ok(true)
    }

    /// Returns to the mark in `slot`, shallower or deeper than the last row read. The K/V rows stay as
    /// they are: those below the mark are the ones it was taken behind, and a row from it on is written
    /// again before any row reads it.
    // TODO(proof #1217): behind a rewind the state outside the K/V caches that the next tile or
    // step reads, the bank, the half of the recurrent state and the position are those of the mark,
    // and the mark stays.
    fn back(&mut self, slot: usize) -> Result<()> {
        let Self { r, replay, odd, .. } = self;
        let m = replay.marks.get(&rapid_family::mark_slot(slot)?).ok_or_else(|| format!("Rapid replay has no mark in slot {slot}"))?;
        r.lease.before_program()?;
        r.s.audit_sobs()?;
        // (a failed upload leaves a request that only a reset or a rewind continues)
        replay.at = usize::MAX;
        replay.read = false;
        replay.pick = None;
        for (at, bytes) in &m.state {
            r.s.upload_range(r.slab, *at, bytes)?;
        }
        if let (Some(h), Some(second)) = (&mut r.halves, m.second) {
            h.arrived(second);
        }
        // (the word of a narrow tile is written again before the next one)
        r.valid = None;
        *odd = m.odd;
        replay.at = m.at;
        Ok(())
    }
}
impl Resident for Adapter<'_, '_> {
    fn control_pages(&self) -> Option<usize> {
        Some(rapid_family::free_command_pages(self.r.s))
    }
    fn command_pool_pages(&self) -> Option<(usize, usize)> {
        Some((
            self.r.s.free_command_pages(),
            self.r.s.total_command_pages(),
        ))
    }
    fn rebind(&mut self, _: usize, _: usize) -> std::result::Result<(), rapid_family::RebindError> {
        let lease = self.r.lease;
        rapid_family::bind_selected(self.r.s, || Ok(lease.before_program()?))
    }
    fn retire(&mut self) -> Reply<()> {
        self.r
            .verify()
            .and_then(|_| rapid_family::retire_selected(self.r.s, &mut self.free))
            .map_err(|e| e.to_string())
    }
    fn reset(&mut self, prefix: &[i32]) -> Reply<()> {
        self.odd = false;
        self.replay = Replay::default();
        self.r
            .counters
            .before_step(self.r.s)
            .map_err(|e| e.to_string())?;
        (|| -> Result<()> {
            self.r.reset()?;
            if !prefix.is_empty() {
                let end = rows_end(0, prefix.len(), 0, self.r.layout.context() as usize)?;
                self.replay.at = usize::MAX;
                self.prompt(prefix, 0)?;
                self.arrived(end, None);
            }
            Ok(())
        })()
        .map_err(|e| e.to_string())
    }
    fn forward(&mut self, ids: &[i32], pos: usize, decode: bool) -> Reply<()> {
        rapid_family::bound(rapid_family::measures(rapid_family::replaying(), rapid_family::rows(), decode), || -> Result<()> {
            let end = rows_end(pos, ids.len(), self.replay.at, self.r.layout.context() as usize)?;
            match (decode, ids, pos) {
                (true, [id], _) => {
                    self.replay.read = false;
                    self.replay.at = usize::MAX;
                    let picks = self.r.launch(&[*id as u32], pos as u32, self.odd, 0)?;
                    // (every step reads the bank the one before wrote, as a reply's steps do)
                    self.odd = !self.odd;
                    self.arrived(end, Some(picks[0]));
                }
                (false, [_, ..], 0) => {
                    self.replay.read = false;
                    self.replay.at = usize::MAX;
                    self.prompt(ids, 0)?;
                    self.arrived(end, None);
                }
                _ => return Err("invalid Qwen3 Rapid input".into()),
            }
            Ok(())
        })
        .map_err(|e| e.to_string())
    }
    fn scores(&mut self) -> Reply<Vec<f32>> {
        Ok(self
            .r
            .logits(1, 0)
            .map_err(|e| e.to_string())?
            .unwrap_or_default()
            .into_iter()
            .map(crate::fp8::bf16_to_f32)
            .collect())
    }

    // The serving tiles of a prompt that ends with these rows, from any position: the last tile is
    // padded and the one-row readout runs behind the last row, as at the end of a serving prompt. A
    // candidate's programs run in place of the control's where it changes the prompt programs.
    fn extend(&mut self, ids: &[i32], pos: usize) -> Reply<()> {
        self.r.counters.before_step(self.r.s).map_err(|e| e.to_string())?;
        rapid_family::bound(rapid_family::measures(true, rapid_family::rows(), false), || -> Result<()> {
            let end = rows_end(pos, ids.len(), self.replay.at, self.r.layout.context() as usize)?;
            // (a tile that fails leaves a request that only a reset or a rewind continues)
            self.replay.read = false;
            self.replay.at = usize::MAX;
            self.prompt(ids, pos)?;
            self.arrived(end, None);
            Ok(())
        })
        .map_err(|e| e.to_string())
    }
    // The card's own pick: that of the step, or of the one-row readout behind a prompt's last row.
    fn pick(&mut self) -> Reply<i32> {
        self.read_out().map(|id| id as i32).map_err(|e| e.to_string())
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

#[cfg(test)]
#[test]
fn rapid_allocates_complete_kv_pages_without_rounding_down() {
    for n in [1, 1024, 4095, 4096, 4097, 8192, u32::MAX] {
        let room = capacity(n);
        assert_eq!(room % super::super::KV_CHUNK, 0);
        assert!(room - u64::from(n) < super::super::KV_CHUNK);
    }
}

#[test]
fn rapid_control_binds_serving_bf16_tiles_and_step() -> Result<()> {
    use super::super::{engine::Proposals, tests::model};
    let spec = model(false).0;
    for (ctx, tall) in [(4096, false), (8192, true)] {
        let build = || -> Result<_> {
            let (gs, l) = Proposals::Plain
                .layout_observed_steered(&spec, ctx, true, tall, false, None, None)?;
            let slab = g2cf_exec::arena::Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
            let mut lib = step::Library::unread();
            let mut sections = vec![];
            let mut paired = 0;
            for (w, g) in gs {
                if w == 256 && l.pairs() {
                    paired = stagger::paired(
                        &g,
                        l.bind(slab, w, false)?,
                        &mut lib,
                        std::path::Path::new(""),
                    )?
                    .len();
                }
                if w == 1 || w == l.prompt_rows {
                    sections.extend(step::lower(
                        &g,
                        l.bind(slab, w, false)?,
                        &mut lib,
                        std::path::Path::new(""),
                        false,
                    )?);
                }
            }
            Ok((l.prompt_rows, paired, sections))
        };
        let (width, pairs, serving) = build()?;
        assert_eq!(width, if tall { 512 } else { 256 });
        assert!(!serving.is_empty());
        let (w, n, rapid) = rapid_family::recording(|| rapid_family::control(512, 0, build))?;
        assert_eq!((w, n, rapid.len()), (width, pairs, serving.len()));
        assert!(rapid.iter().zip(&serving).all(|(a, b)| a.identical(b)));
    }
    Ok(())
}

#[cfg(test)]
mod replay_tests {
    use super::*;

    /// The loads the family runner makes: a long BF16 one with 512-row tiles and without (attention
    /// alone, recurrent, recurrent with routed experts), and one page.
    fn tilings() -> Vec<Tiling> {
        let mut out = vec![];
        for rows in [256, 512] {
            for (recurs, pairs) in [(false, true), (true, true), (true, false)] {
                for early in [true, false] {
                    out.push(Tiling { rows, early, tall: false, recurs, pairs });
                }
            }
        }
        // (FP8 weights run two 512-row tiles one layer apart)
        out.push(Tiling { rows: 512, early: true, tall: true, recurs: true, pairs: true });
        out
    }

    fn rows(t: &Tile) -> usize {
        match t.kind {
            NextTile::One(_, n) | NextTile::Pair(n) => n,
            NextTile::Tall => 1024,
        }
    }

    #[test]
    fn a_stream_read_off_a_boundary_first_reaches_it() {
        let all = |pos, end| stops(pos, end).collect::<Vec<_>>();
        assert_eq!(all(0, 4096), [4096]);
        assert_eq!(all(512, 1024), [1024]);
        assert_eq!(all(1027, 2051), [1536, 2051]);
        assert_eq!(all(1027, 1536), [1536]);
        assert_eq!(all(1027, 1100), [1100]);
        assert_eq!(all(7, 7), [0usize; 0]);
    }

    #[test]
    fn chunks_from_zero_read_every_row_in_the_tile_of_a_whole_prompt() {
        for t in tilings() {
            // (two 512-row tiles one layer apart read 1,024 rows: a chunk holds whole ones)
            for chunk in [512, 1024, 2048, 4096].into_iter().filter(|c| !t.tall || c % 1024 == 0) {
                let end = 16384;
                let whole = tiles(&t, 0, end, false);
                let (mut pos, mut odd, mut parts) = (0, false, vec![]);
                while pos < end {
                    let part = tiles(&t, pos, pos + chunk, odd);
                    let last = part.last().unwrap();
                    assert!(last.last && part[..part.len() - 1].iter().all(|x| !x.last), "{t:?} {chunk}");
                    odd = matches!(last.kind, NextTile::One(..)) && !last.odd;
                    pos += chunk;
                    parts.extend(part);
                }
                // (a part's end moves the recurrent state to its own half and back: a copy)
                let same = |a: &Tile, b: &Tile| (a.pos, a.kind, a.odd) == (b.pos, b.kind, b.odd);
                assert!(whole.len() == parts.len() && whole.iter().zip(&parts).all(|(a, b)| same(a, b)), "{t:?} {chunk}");
            }
        }
    }

    #[test]
    fn any_schedule_of_chunks_and_steps_reads_each_row_once_in_a_tile_serving_has() {
        for t in tilings() {
            for (chunk, steps) in [(512, 0), (1024, 3), (1024, 64), (2048, 1), (4096, 17), (300, 5), (64, 2), (1, 1)] {
                let (mut at, mut odd) = (0usize, false);
                while at + chunk + steps <= 12_000 {
                    let part = tiles(&t, at, at + chunk, odd);
                    assert_eq!(part, tiles(&t, at, at + chunk, odd));
                    for x in &part {
                        let n = rows(x);
                        assert_eq!((x.pos, x.odd), (at, odd), "{t:?} {chunk} {steps}");
                        match x.kind {
                            NextTile::One(w, n) => {
                                assert!(matches!(w, 64 | 128 | 256 | 512) && (1..=w).contains(&n) && w as u32 <= t.rows);
                                // a full tile, or the last of its part, or a narrow one of a recurrent model
                                assert!(n == w || x.last || (t.recurs && w == 64), "{x:?}");
                                assert!(w != 512 || (n == 512 && at.is_multiple_of(512)), "{x:?}");
                                assert!(!(t.recurs && w >= 128) || at.is_multiple_of(128), "{x:?}");
                                odd = !odd;
                            }
                            NextTile::Pair(n) => {
                                assert!(t.pairs && !odd && (257..=512).contains(&n) && at + n <= 4096, "{x:?}");
                                assert!(!t.recurs || at.is_multiple_of(128), "{x:?}");
                            }
                            NextTile::Tall => assert!(t.tall && !odd && at.is_multiple_of(512), "{x:?}"),
                        }
                        at += n;
                    }
                    assert!(part.last().is_some_and(|x| x.last));
                    // a part ends where the stream does, or at the boundary it was read up to
                    assert!(part.iter().filter(|x| x.last).all(|x| (x.pos + rows(x)).is_multiple_of(ALIGN) || std::ptr::eq(x, part.last().unwrap())));
                    // (forced steps, each from the bank the row before wrote)
                    at += steps;
                    odd ^= steps % 2 == 1;
                }
                // every later chunk of a load with 512-row tiles runs them again behind its steps
                if t.rows == 512 && chunk >= 2048 && (t.early || at >= 4096) {
                    let part = tiles(&t, at, at + chunk, odd);
                    assert!(part.iter().any(|x| matches!(x.kind, NextTile::One(512, 512) | NextTile::Tall)), "{t:?} {chunk} {steps}");
                }
            }
        }
    }

    /// One cycle of the replay's grid: a read of 1,024 - n rows from a multiple of 1,024, then n reply steps.
    /// The read is one prompt part: its last tile alone is padded and has the readout behind it, and a load
    /// with 512-row tiles starts every read with one where a whole prompt read would.
    #[test]
    fn every_cycle_of_the_grid_is_one_prompt_part_with_one_readout() {
        for t in tilings() {
            for n in [0, 1, 2, 3, 4, 63, 64, 255, 256, 257, 511, 512] {
                let (rows_read, mut odd) = (1024 - n, false);
                for at in (0..16_384).step_by(1024) {
                    assert_eq!(stops(at, at + rows_read).collect::<Vec<_>>(), [at + rows_read]);
                    let part = tiles(&t, at, at + rows_read, odd);
                    assert_eq!(part.iter().map(rows).sum::<usize>(), rows_read, "{t:?} {n} at {at}");
                    assert_eq!(part.iter().filter(|x| x.last).count(), 1);
                    let last = part.last().unwrap();
                    assert!(last.last && last.pos + rows(last) == at + rows_read);
                    // (only a tile of one bank is padded: a pair or two tiles a layer apart are whole rows)
                    let full = |x: &Tile| !matches!(x.kind, NextTile::One(w, r) if r < w);
                    assert!(part[..part.len() - 1].iter().all(full), "{t:?} {n} at {at}");
                    if t.rows == 512 && !t.tall && (t.early || at >= 4096) {
                        assert_eq!(part[0].kind, NextTile::One(512, 512), "{t:?} {n} at {at}");
                    }
                    odd = (matches!(last.kind, NextTile::One(..)) && !last.odd) ^ (n % 2 == 1);
                }
            }
        }
    }

    /// One block of the walk: a read of 4,096 - n rows from a multiple of 4,096, then n reply steps. The
    /// read is cut as a prompt that ends with its last row is: whole tiles first (the widest the load has
    /// there), one readout, and only the last tile padded.
    #[test]
    fn every_block_of_the_walk_is_cut_as_a_prompt_that_ends_there() {
        for t in tilings() {
            for n in [0, 1, 2, 31, 32, 33, 64, 255, 256, 511, 512] {
                let (read, mut odd) = (4096 - n, false);
                for at in (0..40_960).step_by(4096) {
                    assert_eq!(stops(at, at + read).collect::<Vec<_>>(), [at + read]);
                    let part = tiles(&t, at, at + read, odd);
                    // (what a prompt of exactly that length is read in from that row and bank)
                    let (mut pos, mut bank) = (at, odd);
                    for x in &part {
                        assert_eq!((x.pos, x.odd, x.kind), (pos, bank, t.next(pos, at + read, bank, false)), "{t:?} {n} at {at}");
                        pos += rows(x);
                        bank = matches!(x.kind, NextTile::One(..)) && !bank;
                    }
                    assert_eq!(pos, at + read);
                    assert_eq!(part.iter().filter(|x| x.last).count(), 1);
                    assert!(part.last().unwrap().last);
                    let whole = |x: &Tile| !matches!(x.kind, NextTile::One(w, r) if r < w as usize);
                    assert!(part[..part.len() - 1].iter().all(whole), "{t:?} {n} at {at}");
                    // a load with 512-row tiles reads all whole ones of the block with them, behind the first 4,096 rows at least
                    if t.rows == 512 && !t.tall && (t.early || at >= 4096) {
                        let wide = part.iter().filter(|x| x.kind == NextTile::One(512, 512)).count();
                        assert_eq!(wide, read / 512, "{t:?} {n} at {at}");
                    }
                    // (the first block of a load with pairs and no early 512-row tiles is the one the paired programs read)
                    if at == 0 && t.pairs && !t.tall && !(t.rows == 512 && t.early) {
                        // (rows that are left for less than a pair go to one tile)
                        assert!(part.iter().filter(|x| matches!(x.kind, NextTile::Pair(_))).count() >= read / 512, "{t:?} {n}");
                    } else {
                        assert!(part.iter().all(|x| !matches!(x.kind, NextTile::Pair(_))), "{t:?} {n} at {at}");
                    }
                    odd = bank ^ (n % 2 == 1);
                }
            }
        }
    }

    /// The largest context of each model plans in BF16, as the family runner asks for it. (What a
    /// card has room for decides the run: [`check`].)
    #[test]
    fn the_longest_context_of_each_model_plans_in_bf16() -> Result<()> {
        use super::super::super::{engine::Proposals, tests};
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        for (name, spec, ctx) in [("8B", tests::model_8b().0, 40_960), ("27B", tests::model(false).0, 262_144), ("35B-A3B", tests::model_35b(false), 262_144)] {
            for tall in [false, true] {
                let (_, l) = Proposals::Plain.layout_observed_steered(&spec, capacity(ctx), true, tall, false, None, None)?;
                assert!(l.context() >= u64::from(ctx) && l.weight_bytes < l.state_end && l.state_end <= l.bytes);
                assert_eq!(rows_end(ctx as usize - 1, 1, ctx as usize - 1, l.context() as usize)?, ctx as usize);
                eprintln!(
                    "{name} BF16 at {ctx} positions, 512-row tiles {tall}: {:.2} GiB planned, {:.2} weights, {:.2} K/V rows, {:.2} other state, {:.2} workspace",
                    gib(l.bytes),
                    gib(l.weight_bytes),
                    gib(l.pinned_kv),
                    gib(l.state_end - l.weight_bytes - l.pinned_kv),
                    gib(l.bytes - l.state_end)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn a_mark_keeps_what_a_kept_position_copies_outside_the_kv_caches() -> Result<()> {
        use super::super::super::{engine::Proposals, layout::kv, reuse, tests};
        let base = 0x1001_6000_8000_0000;
        let models = [("8B", tests::model_8b().0, 0u64), ("27B", tests::model(false).0, 156_893_184), ("35B-A3B", tests::model_35b(false), 65_863_680)];
        for (name, spec, want_bytes) in models {
            for (ctx, tall) in [(4096, false), (8192, true), (8192, false)] {
                let (_, l) = Proposals::Plain.layout_observed_steered(&spec, ctx, true, tall, false, None, None)?;
                let slab = g2cf_exec::arena::Arena::hbm(base, l.bytes)?.backing();
                let kv_ranges: Vec<(u64, u64)> = l
                    .fields
                    .iter()
                    .filter(|(n, f)| f.offset >= l.weight_bytes && f.offset < l.state_end && kv(n))
                    .map(|(_, f)| (f.offset, f.offset + f.bytes))
                    .collect();
                let check = |kept: &[(u64, u64)]| {
                    let mut end = l.weight_bytes + l.pinned_kv;
                    for &(from, bytes) in kept {
                        assert!(bytes > 0 && from >= end && from + bytes <= l.state_end, "{name} {ctx}");
                        assert!(kv_ranges.iter().all(|&(lo, hi)| from + bytes <= lo || from >= hi), "{name} {ctx}");
                        end = from + bytes;
                    }
                };
                // On an even chunk in bank 0, a mark holds the exact recurrent frame a kept position copies.
                let even = kept_state(&l, 4096, false, false)?;
                check(&even);
                let frame: Vec<(u64, u64)> = reuse::frame(&l, slab, true, true)?
                    .into_iter()
                    .map(|s| (s.address() - base, s.bytes()))
                    .collect();
                assert_eq!(even, frame, "{name} {ctx}");
                let bytes: u64 = even.iter().map(|k| k.1).sum();
                assert_eq!(bytes, want_bytes, "{name} {ctx}");
                assert_eq!(bytes == 0, !l.geom.recurs(), "{name} {ctx}");
                if l.long() && l.geom.recurs() {
                    assert_eq!(bytes, reuse::state_bytes(&l)?, "{name} {ctx}");
                }
                let layers = l.geom.recurrent().count();
                let half_one: Vec<(u64, u64)> = reuse::frame(&l, slab, false, true)?
                    .into_iter()
                    .map(|s| (s.address() - base, s.bytes()))
                    .collect();
                for (at, odd, second) in [
                    (0, false, false),
                    (4096, true, false),
                    (64, false, false),
                    (64, true, false),
                    (17, false, false),
                    (81, true, false),
                ] {
                    let kept = kept_state(&l, at, odd, second)?;
                    check(&kept);
                    let sum: u64 = kept.iter().map(|k| k.1).sum();
                    if at.is_multiple_of(64) {
                        assert_eq!(sum, want_bytes, "{name} {ctx} {at} {odd}");
                        let gs = if (at / 64) % 2 == 0 { &frame[..layers] } else { &half_one[..layers] };
                        let cs = if odd { &half_one[layers..] } else { &frame[layers..] };
                        let mut want = [gs, cs].concat();
                        want.sort_unstable();
                        assert_eq!(kept, want, "{name} {ctx} {at} {odd}");
                    } else if l.geom.recurs() {
                        let all_non_kv: u64 = l.state_end - l.weight_bytes - l.kv_bytes;
                        assert!(sum > want_bytes && sum < all_non_kv, "{name} {ctx} {at}: {sum} vs {all_non_kv}");
                        assert_eq!(kept.len(), 4 * layers, "{name} {ctx} {at}");
                    }
                }
                if l.geom.recurs() {
                    let second_half = kept_state(&l, 512, false, true)?;
                    check(&second_half);
                    let mut want = [&half_one[..layers], &frame[layers..]].concat();
                    want.sort_unstable();
                    assert_eq!(second_half, want, "{name} {ctx} second half");
                    assert!(kept_state(&l, 64, false, true).is_err());
                    assert!(kept_state(&l, 17, false, true).is_err());
                } else {
                    assert!(kept_state(&l, 0, false, true).is_err());
                }
                eprintln!("{name} at {ctx} positions, 512-row tiles {tall}: a mark keeps {bytes} bytes of state in {} ranges", even.len());
            }
        }
        // A layout with drafter state is outside Rapid's K=0 contract and is refused rather than under-copied.
        let (spec, dc) = tests::model_8b();
        let (_, drafted) = Proposals::Drafter {
            draft: "d".into(),
            block: super::super::super::Drafter::DSpine(dc),
        }
        .layout_observed_steered(&spec, 4096, true, false, false, None, None)?;
        assert!(kept_state(&drafted, 0, false, false).is_err());
        Ok(())
    }

    #[test]
    fn a_rewind_restores_every_live_recurrent_byte_over_poisoned_state() -> Result<()> {
        use super::super::super::{engine::Proposals, tests};
        let (_, l) = Proposals::Plain.layout_observed_steered(&tests::model_35b(false), 8192, false, false, false, None, None)?;
        let start = l.weight_bytes + l.pinned_kv;
        let len = (l.state_end - start) as usize;
        let original: Vec<u8> = (0..len).map(|i| ((i.wrapping_mul(131) >> 2) as u8) | 1).collect();
        for (at, odd, second) in [(0, false, false), (4096, true, false), (512, false, true), (64, true, false), (77, false, false)] {
            let ranges = kept_state(&l, at, odd, second)?;
            let saved: Vec<(u64, Vec<u8>)> = ranges
                .iter()
                .map(|&(off, n)| {
                    let i = (off - start) as usize;
                    (off, original[i..i + n as usize].to_vec())
                })
                .collect();
            // Poison the entire non-K/V state region with all-ones (quiet NaN bit patterns in FP32), then restore.
            let mut card = vec![0xffu8; len];
            for (off, bytes) in &saved {
                let i = (*off - start) as usize;
                card[i..i + bytes.len()].copy_from_slice(bytes);
            }
            for &(off, n) in &ranges {
                let i = (off - start) as usize;
                assert_eq!(&card[i..i + n as usize], &original[i..i + n as usize], "at={at} odd={odd} second={second}");
            }
        }
        Ok(())
    }
}
