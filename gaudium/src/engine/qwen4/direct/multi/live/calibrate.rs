//! A calibration load (`--fp8-calibrate --q4-direct`): a prompt runs on the ordinary BF16 prompt
//! tiles, and what the matrices of an FP8 load would multiply is read back after each of them
//! ([`crate::engine::direct_calibrate`]). The routed experts scale their rows as they run and need
//! no site.
use super::*;
use crate::engine::{
    direct_calibrate::{Calibration, Site},
    GenReport,
};
use std::sync::atomic::AtomicBool;

/// The tiles of a calibration prompt. A wider one shares its workspace between the layers, a
/// narrower one holds a part of it on the chip.
const TILES: std::ops::RangeInclusive<usize> = 8..=64;

/// The sites of `pair`'s step, where its programs leave them.
fn sites(pair: &Pair<'_>) -> Result<Vec<Site>> {
    let of = |(name, width): (String, u64)| Ok(Site { span: pair.bindings.tensor(&name, false)?, name, width });
    pair.plan.calibration_sites()?.into_iter().map(of).collect()
}

/// Folds the first `rows` rows of `sites` into `cal`, from the workspace that the step's reply holds
/// (`running`).
// TODO(rusty-bends-overhaul): nobody is lent the workspace before the last site is read.
fn measure(cal: &Calibration, s: &mut Session<'_, '_>, sites: &[Site], rows: usize, _running: &Running) -> Result<()> {
    Ok(cal.fold(s.s, s.buf.scratch, sites, rows)?)
}

/// The next tile of a text of which `left` is still to be read: the widest of `widths` that it
/// fills, or 8 rows, padded with its last token.
// TODO(rusty-bends-overhaul): a tile holds the next tokens in order, and only the last one of a
// text is padded.
fn tile(widths: &[usize], left: &[i32]) -> Result<(Vec<i32>, usize)> {
    let last = *left.last().ok_or("a calibration tile without tokens")?;
    let rows = widths.iter().copied().filter(|&t| t <= left.len()).max().unwrap_or(*TILES.start());
    let n = rows.min(left.len());
    let mut input = left[..n].to_vec();
    input.resize(rows, last);
    Ok((input, n))
}

impl Resident<'_, '_> {
    /// Measures `prompt`, read from its start, and generates nothing.
    // TODO(rusty-bends-overhaul): every token is read once and in order, and only the rows of tokens
    // are measured, never the padding behind the last.
    pub(in crate::engine::qwen4::direct) fn calibrate(&mut self, prompt: &[i32], cal: &Calibration, stop: &AtomicBool) -> Result<GenReport> {
        let s = &mut self.session;
        s.live.begin_request(prompt.len() as u64, "K=0 BF16 Direct-SCAL", "FP8 calibration");
        let pairs = s.pairs.iter().filter(|p| TILES.contains(&(p.plan.rows as usize)) && p.plan.calibration_sites().is_ok());
        let sites = pairs.map(|p| Ok((p.plan.rows as usize, sites(p)?))).collect::<Result<BTreeMap<_, _>>>()?;
        let widths: Vec<usize> = sites.keys().copied().collect();
        let mut lane = self.draft.fresh(s)?;
        let ids = prompt.iter().map(|&id| u32::try_from(id)).collect::<std::result::Result<Vec<_>, _>>()?;
        let read = cal.run(&ids, *TILES.end(), stop, |tokens, at| {
            let end = at + tokens.len();
            let mut pass = || -> Result<()> {
                while lane.pos < end {
                    let (input, n) = tile(&widths, &prompt[lane.pos..end])?;
                    let (reply, committed) = s.step_with(&mut lane, &input, None, Some(n), None)?;
                    measure(cal, s, sites.get(&input.len()).ok_or("a calibration tile without sites")?, n, &reply.running)?;
                    lane.advance(&input, n, committed)?;
                    s.settle(&mut lane, input.len(), committed)?;
                }
                s.live.prefill_progress(end as u64);
                Ok(())
            };
            pass().map_err(|e| e.to_string())
        })?;
        Ok(GenReport { method: "FP8 calibration".into(), ..read })
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{storage, Bound};
    use super::*;
    use std::collections::BTreeSet;

    /// Every site of an FP8 table is measured, on the very values its products read: nothing writes
    /// over them later in the step, neither a product or kernel nor a routed expert.
    #[test]
    fn a_prompt_tile_leaves_what_every_fp8_matrix_multiplies() -> Result<()> {
        let mut spec = crate::engine::qwen4::tests::spec_35b();
        spec.moe_routed = true;
        let table: BTreeSet<String> = (0..spec.n_layers).flat_map(|l| ["h", "core", "h2", "ms"].map(|s| format!("L{l}_{s}"))).collect();
        for (rows, ctx) in [(8, 4096), (32, 4096), (64, 4096), (8, 131_072), (64, 32_768)] {
            let plan = RowsPlan::build_replay_ctx(&spec, rows, ctx)?;
            let sites = plan.calibration_sites()?;
            assert_eq!(sites.keys().cloned().collect::<BTreeSet<_>>(), table);
            let [model, scratch, id_lines, routes] = storage(&plan)?;
            let bound = Bound { prefill_commit: rows >= 32, p: &plan, b: plan.bind(model, scratch)?, odd: false, id_lines };
            let ops = bound.lower(routes)?.ops;
            let views = plan.graph.node_io_views();
            let routed: Vec<Span> = views.iter().flat_map(|n| &n.outputs).filter(|t| t.name.contains("_mw_")).filter_map(|t| bound.b.tensor(t.name, false).ok()).collect();
            assert!(!routed.is_empty());
            for (name, width) in sites {
                let site = bound.b.tensor(&name, false)?;
                assert!(scratch.contains(site) && site.bytes() == 2 * width * rows, "{name} at {rows} rows");
                assert!(!routed.iter().any(|r| r.overlaps(site)), "{name} at {rows} rows");
                let meets = |r: &std::ops::Range<u64>| r.start < site.address() + site.bytes() && site.address() < r.end;
                let plain = || ops.iter().enumerate().filter(|(_, op)| !matches!(op, Work::Routed(..)));
                let written = plain().filter(|(_, op)| op.operands()[1].iter().any(meets)).map(|(i, _)| i).max();
                let read = plain().filter(|(_, op)| matches!(op, Work::Matrix(_)) && op.operands()[0].iter().any(meets)).map(|(i, _)| i).min();
                assert!(written.is_some() && written < read, "{name} at {rows} rows: written by {written:?}, read by {read:?}");
            }
        }
        // the wide tiles and those of long contexts write over the early layers
        assert!(RowsPlan::build_wide_prompt_ctx(&spec, 512, 4096)?.calibration_sites().is_err());
        assert!(RowsPlan::build_replay_ctx(&spec, 64, 1_048_576)?.calibration_sites().is_err());
        Ok(())
    }

    #[test]
    fn a_calibration_reads_a_text_in_full_tiles_and_pads_its_last() {
        let text: Vec<i32> = (0..64 + 45).collect();
        for (widths, want) in [(&[8, 32, 64][..], vec![(64, 64), (32, 32), (8, 8), (8, 5)]), (&[8][..], [vec![(8, 8); 13], vec![(8, 5)]].concat())] {
            let (mut read, mut tiles) = (Vec::new(), Vec::new());
            while read.len() < text.len() {
                let (input, n) = tile(widths, &text[read.len()..]).unwrap();
                assert!(input[n..].iter().all(|&t| t == input[n - 1]));
                read.extend_from_slice(&input[..n]);
                tiles.push((input.len(), n));
            }
            assert_eq!((read, tiles), (text.clone(), want));
        }
        assert!(tile(&[8], &[]).is_err());
    }
}
