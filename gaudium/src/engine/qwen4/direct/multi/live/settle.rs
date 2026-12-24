//! Prompt tiles in one state parity. A prompt tile that commits its state leaves it on side 1 of
//! the state pairs. Copied back onto side 0 (about 66 MB, eDMA), every prompt width needs only
//! its even program: half the command pages, which is what decides the widths a load holds.
//!
//! After the copy the lane is where a reset lane is, apart from its cursor: even, at slot 0, with
//! nothing to replay. That is also the only state a committed tile above 64 rows starts from.
use super::*;
use super::super::super::planner::Layout;
use g2cf_exec::{packets::dag::EdmaTransfer, tpc::Element};

pub(super) struct Settle {
    /// The recurrent state: the same bytes behind every width.
    state: Vec<PreparedDag>,
    /// The convolution rows a full tile of each width leaves.
    rows: Vec<(usize, Vec<PreparedDag>)>,
    /// All of side 1 onto side 0, for a lane that is odd with rows still to replay.
    whole: Vec<PreparedDag>,
}

/// The slot a full prompt tile of `t` rows leaves its convolution states at.
fn last_slot(t: u64) -> u64 {
    if super::super::super::wide_prompt::is_wide_rows(t) { 0 } else { t - 1 }
}

fn transfers(model: Span, copies: &[Commit]) -> Result<Vec<EdmaTransfer>> {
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

impl Settle {
    /// The copies behind prompt tiles of `widths` rows: all of them, or none stays prepared.
    pub(super) fn prepare(s: &mut Session<'_, '_>, widths: &[u64]) -> Result<Self> {
        use crate::engine::direct_prefix::{copy_programs, each, release};
        let model = s.buf.model.span();
        let layout = &s.pairs[0].plan.layout;
        let [even, odd] = layout.sides().ok_or("state pairs without separate sides")?;
        let whole = Commit { from: odd.0, to: even.0, rows: 1, bytes: odd.1, pitch: odd.1 };
        let mut copies = vec![transfers(model, &[whole])?, transfers(model, &split(layout.commits(0)?).0)?];
        for &t in widths {
            copies.push(transfers(model, &split(layout.commits(last_slot(t))?).1)?);
        }
        let mut made = each(s.s, copies, |s, c| copy_programs(s, &c), |s, p| release(s, p))?.into_iter();
        let mut next = || made.next().ok_or("missing state copy");
        let (whole, state) = (next()?, next()?);
        let rows = widths.iter().map(|&t| Ok((usize::try_from(t)?, next()?))).collect::<Result<_>>()?;
        Ok(Self { state, rows, whole })
    }

    pub(super) fn verify(&self, s: &mut DagSession) -> Result<()> {
        for p in self.state.iter().chain(&self.whole).chain(self.rows.iter().flat_map(|(_, p)| p)) {
            s.verify_program(p)?;
        }
        Ok(())
    }

    /// A full prompt tile of `t` rows committed its state: go on from it as an even lane at slot 0.
    /// `last` is the width whose tile wrote it: `t`, or the part a block of `t` rows is made of.
    // TODO(rusty-bends-overhaul): afterwards side 0 holds the state at the lane's cursor, the lane
    // reads slot 0, and it has no row to replay.
    pub(super) fn tile(&self, s: &mut DagSession, lane: &mut Lane, t: usize, last: usize) -> Result<()> {
        let (_, rows) = self.rows.iter().find(|(w, _)| *w == last).ok_or("no state copy for this prompt tile")?;
        if !lane.odd || lane.prev != t || lane.slot + 1 != t || lane.rp_first != lane.pos {
            return Err("only a full, committed even tile settles".into());
        }
        run(s, &self.state)?;
        run(s, rows)?;
        (lane.odd, lane.slot) = (false, 0);
        Ok(())
    }

    /// The last tile of a prompt committed the state behind `lane.slot + 1` of its rows: go on from it
    /// as [`Self::tile`] does. A slot of its own has no program: its few rows go through the host.
    // TODO(rusty-bends-overhaul): afterwards side 0 holds the state at the lane's cursor, as behind
    // a full tile.
    pub(super) fn short(&self, s: &mut DagSession, model: ResidentBuffer, layout: &Layout, lane: &mut Lane) -> Result<()> {
        if !lane.odd || lane.slot >= lane.prev || lane.rp_first != lane.pos {
            return Err("only a committed even tile settles".into());
        }
        run(s, &self.state)?;
        for c in split(layout.commits(lane.slot as u64)?).1 {
            for row in (0..c.rows).map(|r| r * c.pitch) {
                let bytes = s.download_range(model, c.from + row, c.bytes)?;
                s.upload_range(model, c.to + row, &bytes)?;
            }
        }
        (lane.odd, lane.slot) = (false, 0);
        Ok(())
    }

    /// Turns an odd lane even, its replay rows and slots as they are.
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

/// The recurrent state's copies, then the convolution rows'.
fn split(copies: Vec<Commit>) -> (Vec<Commit>, Vec<Commit>) {
    let conv = |c: &Commit| c.bytes == 3 * 8192 * 4 || c.bytes == 9 * 8192 * 4;
    copies.into_iter().partition(|c| !conv(c))
}

pub(super) fn run(s: &mut DagSession, programs: &[PreparedDag]) -> Result<()> {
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
            let copies = layout.commits(slot).unwrap();
            assert!(copies.len() <= 3, "{copies:?}");
            transfers(model, &copies).unwrap();
            let mut moved: Vec<(u64, u64, u64)> = copies
                .iter()
                .flat_map(|c| (0..c.rows).map(move |i| (c.from + i * c.pitch, c.to + i * c.pitch, c.bytes)))
                .collect();
            let at = |s: Span| s.address() - model.address();
            for l in 0..40 {
                let ple = l == 1;
                let kinds: &[(&str, &str, &str, u64)] = &[
                    ("S_in", "S_base", "S_out", 0),
                    ("cs_in", "cs_ckpt", "cs_out", 3 * 8192 * 4),
                    ("ps_in", "ps_ck", "ps_out", 9 * 8192 * 4),
                ];
                for &(input, replay, wide, row) in kinds {
                    if if input == "ps_in" { !ple } else { l % 4 == 3 } {
                        continue;
                    }
                    let out = b.tensor(&format!("L{l}_{}", if p.prompt_only { wide } else { replay }), false).unwrap();
                    let read = next.tensor(&format!("L{l}_{input}"), false).unwrap();
                    let bytes = if row == 0 { out.bytes() } else { row };
                    let want = (at(out) + row * slot, at(read), bytes);
                    let i = moved.iter().position(|m| *m == want).unwrap_or_else(|| panic!("L{l} {input} T{}: {want:?}", p.rows));
                    moved.swap_remove(i);
                }
            }
            assert!(moved.is_empty(), "{moved:?}");
            let (state, conv) = split(copies);
            assert_eq!((state.len(), conv.len()), (1, 2));
        }
        // The whole-side copy: every pair of the replay form, side 1 onto side 0.
        let [even, odd] = layout.sides().unwrap();
        assert!(even.0 + even.1 <= odd.0 && even.1 == odd.1);
        for l in [0, 1, 38] {
            for kind in ["S", "cs", "rpk", "rpd", "rpg"] {
                let (a, b) = (next.tensor(&format!("L{l}_{kind}_in"), false).unwrap(), next.tensor(&format!("L{l}_{kind}_in"), true).unwrap());
                assert_eq!(b.address() - a.address(), odd.0 - even.0, "L{l}_{kind}");
            }
        }
        assert!(layout.commits(RING).is_err());
    }
}
