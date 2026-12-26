//! Prompt tiles in one state parity. A prompt tile leaves the convolution states on side 1 of the
//! state pairs. With the rows behind the tile copied back onto side 0 (about 3 MB, eDMA), every
//! prompt width needs only its even program: half the command pages, which is what decides the
//! widths a load holds. The recurrence updates its chunk state in place and has no sides, but a tile
//! above 64 rows writes the state behind it to slot 1, and the copy (60 MB) puts it into slot 0.
//!
//! After the copy the lane is where a reset lane is, apart from its cursor: even, at slot 0. That
//! is also the only state a tile above 64 rows starts from.
use super::*;
use super::super::super::planner::{Layout, RING};
use g2cf_exec::{packets::dag::EdmaTransfer, tpc::Element};

pub(super) struct Settle {
    /// The states a full tile of each width leaves.
    rows: Vec<(usize, Vec<PreparedDag>)>,
    /// All of side 1 onto side 0, for an odd lane that did not settle.
    whole: Vec<PreparedDag>,
}

/// The slot a full prompt tile of `t` rows leaves its convolution states at.
fn last_slot(t: u64) -> u64 {
    if super::super::super::wide_prompt::is_wide_rows(t) { 0 } else { t - 1 }
}

pub(in super::super) fn transfers(model: Span, copies: &[Commit]) -> Result<Vec<EdmaTransfer>> {
    copies
        .iter()
        .map(|c| {
            let extent = (c.rows - 1) * c.pitch + c.bytes;
            let pitch = u32::try_from(c.pitch)?;
            Ok(EdmaTransfer::pitched(
                model.subspan(c.from, extent)?,
                model.subspan(c.to, extent)?,
                u32::try_from(c.rows)?,
                u32::try_from(c.bytes)?,
                [pitch; 2],
                Element::U32,
            )?)
        })
        .collect()
}

/// All that a full prompt tile of `t` rows leaves where the next step does not read it.
fn behind(layout: &Layout, t: u64) -> Result<Vec<Commit>> {
    let mut out = layout.commits(last_slot(t))?;
    if super::super::super::wide_prompt::is_wide_rows(t) {
        out.extend(layout.chunk_commits()?);
    }
    Ok(out)
}

impl Settle {
    /// The copies behind prompt tiles of `t` rows, for a session that may have those of other widths: all
    /// of them, or nothing changes.
    // TODO(rusty-bends-overhaul): the copy of a whole side is there with the first width.
    pub(super) fn add(s: &mut Session<'_, '_>, t: u64) -> Result<()> {
        use crate::engine::direct_prefix::{copy_programs, each, release};
        let model = s.buf.model.span();
        let layout = &s.pairs[0].plan.layout;
        let [even, odd] = layout.sides().ok_or("state pairs without separate sides")?;
        let mut copies = vec![transfers(model, &behind(layout, t)?)?];
        if s.settle.is_none() {
            copies.push(transfers(model, &[Commit { from: odd.0, to: even.0, rows: 1, bytes: odd.1, pitch: odd.1 }])?);
        }
        let mut made = each(s.s, copies, |s, c| copy_programs(s, &c), |s, p| release(s, p))?.into_iter();
        let rows = (usize::try_from(t)?, made.next().ok_or("missing state copy")?);
        match (&mut s.settle, made.next()) {
            (Some(all), None) => all.rows.push(rows),
            (none @ None, Some(whole)) => *none = Some(Self { rows: vec![rows], whole }),
            _ => return Err("the copy of a whole side drifted".into()),
        }
        Ok(())
    }

    /// Takes back [`Self::add`] for tiles of `t` rows, if it was called.
    pub(super) fn drop_width(s: &mut Session<'_, '_>, t: u64) -> Result<()> {
        use crate::engine::direct_prefix::release;
        let Some(all) = &mut s.settle else { return Ok(()) };
        for (_, programs) in all.rows.extract_if(.., |r| r.0 as u64 == t).collect::<Vec<_>>() {
            release(s.s, programs)?;
        }
        if all.rows.is_empty() {
            if let Some(all) = s.settle.take() {
                release(s.s, all.whole)?;
            }
        }
        Ok(())
    }

    pub(super) fn verify(&self, s: &mut DagSession) -> Result<()> {
        for p in self.whole.iter().chain(self.rows.iter().flat_map(|(_, p)| p)) {
            s.verify_program(p)?;
        }
        Ok(())
    }

    /// Whether a full prompt tile of `t` rows settles.
    pub(super) fn covers(&self, t: usize) -> bool {
        self.rows.iter().any(|&(w, _)| w == t)
    }

    /// Behind a full prompt tile of `t` rows: go on from it as an even lane at slot 0.
    /// `last` is the width whose tile wrote it: `t`, or the part a block of `t` rows is made of.
    // TODO(rusty-bends-overhaul): afterwards side 0 holds the state at the lane's cursor, and the lane
    // reads slot 0.
    pub(super) fn tile(&self, s: &mut DagSession, lane: &mut Lane, t: usize, last: usize) -> Result<()> {
        let (_, rows) = self.rows.iter().find(|(w, _)| *w == last).ok_or("no state copy for this prompt tile")?;
        if !lane.odd || lane.prev != t || lane.slot + 1 != t {
            return Err("only a full, even tile settles".into());
        }
        run(s, rows)?;
        (lane.odd, lane.slot) = (false, 0);
        Ok(())
    }

    /// The last tile of a prompt has `lane.slot + 1` rows of it: go on from there as [`Self::tile`]
    /// does. A slot of its own has no program: its few rows go through the host.
    // TODO(rusty-bends-overhaul): afterwards side 0 holds the state at the lane's cursor, as behind
    // a full tile.
    pub(super) fn short(&self, s: &mut DagSession, model: ResidentBuffer, layout: &Layout, lane: &mut Lane) -> Result<()> {
        if !lane.odd || lane.slot >= lane.prev || lane.prev as u64 > RING {
            return Err("only an even tile of up to 64 rows settles behind a part of its rows".into());
        }
        ahead(s, model, layout, lane)
    }

    /// Turns an odd lane even, its slots as they are.
    // TODO(rusty-bends-overhaul): only the parity changes: side 0 becomes the side 1 the lane read.
    pub(super) fn turn(&self, s: &mut DagSession, lane: &mut Lane) -> Result<()> {
        if lane.odd {
            // An odd step reads side 1: that side holds the lane's state.
            run(s, &self.whole)?;
            lane.odd = false;
        }
        Ok(())
    }
}

/// `(from, to, bytes)` of the convolution states of a lane at slot `slot` of side `odd`, up to 64 rows into
/// its step, and where an even step at slot 0 reads them.
// TODO(rusty-bends-overhaul): every convolution state once, from the side the lane reads, and no place that
// is written is read later.
fn ahead_of(layout: &Layout, odd: bool, slot: usize) -> Result<Vec<(u64, u64, u64)>> {
    let mut out = Vec::new();
    for c in layout.commits(slot as u64)? {
        // (a row of side 0 lies as far behind the first one there)
        let from = if odd { c.from } else { c.to + slot as u64 * c.bytes };
        out.extend((0..c.rows).map(|r| r * c.pitch).map(|row| (from + row, c.to + row, c.bytes)));
    }
    Ok(out)
}

/// Settles a lane behind narrow blocks or a part of a tile: even, at slot 0. It has no program of its own;
/// a few rows go through the host.
// TODO(rusty-bends-overhaul): afterwards side 0 holds the state at the lane's cursor, as behind a full tile.
pub(super) fn ahead(s: &mut DagSession, model: ResidentBuffer, layout: &Layout, lane: &mut Lane) -> Result<()> {
    if lane.slot >= lane.prev || lane.prev as u64 > RING {
        return Err("only a lane behind a step of up to 64 rows settles by itself".into());
    }
    for (from, to, bytes) in ahead_of(layout, lane.odd, lane.slot)? {
        let row = s.download_range(model, from, bytes)?;
        s.upload_range(model, to, &row)?;
    }
    (lane.odd, lane.slot) = (false, 0);
    Ok(())
}

pub(in super::super) fn run(s: &mut DagSession, programs: &[PreparedDag]) -> Result<()> {
    for p in programs {
        let r = s.run(p)?;
        if r.compute_increments != p.increments() || (r.mme_passthrough, r.mme_patched, r.mme_skipped) != (0, 0, 0) {
            return Err("invalid state copy completion".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::qwen4::{direct::planner::RING, tests::spec_35b};

    /// A lane behind narrow blocks may be on either side and at any slot: its rows come from the side it
    /// reads, go where an even step at slot 0 reads them, and are those a program would copy.
    #[test]
    fn a_lane_settles_from_either_side_and_slot() {
        let layout = RowsPlan::build_replay_ctx(&spec_35b(), 64, 8192).unwrap().layout;
        let [even, odd] = layout.sides().unwrap();
        let state = layout.committed_state(false, 0);
        for slot in [0, 7, 31, 63] {
            let from_odd = ahead_of(&layout, true, slot).unwrap();
            let from_even = ahead_of(&layout, false, slot).unwrap();
            assert!(!from_odd.is_empty() && from_odd.len() == from_even.len());
            for (&(a, to, n), &(b, to_too, n_too)) in from_odd.iter().zip(&from_even) {
                assert_eq!((to, n, a - odd.0), (to_too, n_too, b - even.0));
                assert_eq!(b, to + slot as u64 * n, "slot {slot} of the ring on side 0");
                // the place is one of those a kept position copies
                assert!(state.iter().any(|&(at, bytes)| (at[0], bytes) == (to, n)));
            }
        }
        assert!(ahead_of(&layout, true, 64).is_err());
    }

    /// The copies behind a tile, checked byte range by byte range against the tensors the step
    /// writes and the ones the next even step at slot 0 reads.
    #[test]
    fn a_settled_tile_puts_every_committed_state_where_an_even_lane_reads_it() {
        let spec = spec_35b();
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 160 << 30).unwrap();
        let plans = [
            RowsPlan::build_replay_ctx(&spec, 32, 8192).unwrap(),
            RowsPlan::build_replay_ctx(&spec, 64, 8192).unwrap(),
            RowsPlan::build_wide_prompt_ctx(&spec, 256, 8192).unwrap(),
        ];
        let layout = &plans[0].layout;
        let model = arena.persistent(layout.bytes(), CACHE_LINE).unwrap();
        let scratch = arena.persistent(plans.iter().map(|p| p.scratch_bytes).max().unwrap(), CACHE_LINE).unwrap();
        let next = plans[0].bind(model, scratch).unwrap();
        for p in &plans {
            assert_eq!(&p.layout, layout);
            let b = p.bind(model, scratch).unwrap();
            let slot = last_slot(p.rows);
            let copies = behind(layout, p.rows).unwrap();
            assert!(copies.len() <= if p.prompt_only { 33 } else { 3 }, "{copies:?}");
            transfers(model, &copies).unwrap();
            let mut moved: Vec<(u64, u64, u64)> = copies
                .iter()
                .flat_map(|c| (0..c.rows).map(move |i| (c.from + i * c.pitch, c.to + i * c.pitch, c.bytes)))
                .collect();
            let at = |s: Span| s.address() - model.address();
            for l in 0..40 {
                let ple = l == 1;
                let kinds: &[(&str, &str, &str, u64)] = &[
                    ("cs_in", "cs_ckpt", "cs_out", 3 * 8192 * 4),
                    ("ps_in", "ps_ck", "ps_out", 9 * 8192 * 4),
                ];
                for &(input, replay, wide, row) in kinds {
                    if if input == "ps_in" { !ple } else { l % 4 == 3 } {
                        continue;
                    }
                    let out = b.tensor(&format!("L{l}_{}", if p.prompt_only { wide } else { replay }), false).unwrap();
                    let read = next.tensor(&format!("L{l}_{input}"), false).unwrap();
                    let want = (at(out) + row * slot, at(read), row);
                    let i = moved.iter().position(|m| *m == want).unwrap_or_else(|| panic!("L{l} {input} T{}: {want:?}", p.rows));
                    moved.swap_remove(i);
                }
            }
            for l in (0..40).filter(|l| p.prompt_only && l % 4 != 3) {
                let [from, out] = ["gs_in", "gs_out"].map(|side| b.tensor(&format!("L{l}_{side}"), false).unwrap());
                let state = next.tensor(&format!("L{l}_gs"), false).unwrap();
                assert_eq!((from.address(), out.address()), (state.address(), state.address() + state.bytes() / 2));
                assert_eq!((from.bytes(), out.bytes()), (state.bytes() / 2, state.bytes() / 2));
                let i = moved.iter().position(|m| *m == (at(out), at(from), out.bytes())).unwrap();
                moved.swap_remove(i);
            }
            assert!(moved.is_empty(), "{moved:?}");
            // Up to 64 rows the recurrence reads and writes one place, whatever the parity.
            for l in (0..40).filter(|l| !p.prompt_only && l % 4 != 3) {
                for kind in ["gs", "gk", "gd"] {
                    let name = format!("L{l}_{kind}");
                    let own = b.tensor(&name, false).unwrap();
                    assert_eq!((b.tensor(&name, true).unwrap(), next.tensor(&name, false).unwrap()), (own, own));
                }
            }
        }
        // The whole-side copy: every pair, side 1 onto side 0.
        let [even, odd] = layout.sides().unwrap();
        assert!(even.0 + even.1 <= odd.0 && even.1 == odd.1);
        for name in ["L0_cs_in", "L1_cs_in", "L1_ps_in", "L38_cs_in"] {
            let (a, b) = (next.tensor(name, false).unwrap(), next.tensor(name, true).unwrap());
            assert_eq!(b.address() - a.address(), odd.0 - even.0, "{name}");
        }
        assert!(layout.commits(RING).is_err());
    }
}
