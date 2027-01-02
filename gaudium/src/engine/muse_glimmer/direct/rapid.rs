//! One text-only Muse Glimmer Direct owner for a resident Rapid session.
use super::{
    engine::{descriptor, plan_report_for_steer, PREFIX_PART},
    layout::{Drafter, Formats},
    prompt::{self, pass, Prompt},
    runtime::{host_steps, zero_kv_cache, EmbedRows, ResidentModel, Tapping},
    sample::Choice,
    Result as CardResult, N_LAYERS, PREFILL_ROWS, VOCAB,
};
use crate::engine::{
    direct_load::{host, packing::load_threads},
    direct_owner::acquire,
    direct_refusal::Ended,
    direct_state::{
        replay::{rows_end, Mark},
        PromptState,
    },
    shared::{lease::Lease, session_size::STOCK_RESERVE},
    rapid_family::{self, Budget, Config, Resident},
    GenParams,
};
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, ResidentBuffer},
};
use std::sync::atomic::AtomicBool;

pub(crate) fn check(c: &Config) -> Result<Budget, String> {
    rapid_family::check_tokens(&c.tokens, VOCAB as u64)?;
    if crate::engine::direct_trace::prompt_rows(usize::MAX).map_err(|e| e.to_string())?
        != usize::MAX
    {
        return Err("clear the Direct prompt row override for Muse Rapid".into());
    }
    let spec = descriptor(&c.engine_config()?)?;
    host::check(
        &host_steps(None, spec.fp8_quantized, Drafter::Absent, load_threads()),
        [],
    )?;
    let (total, weights, mark) = planned(Formats::of(&spec), c.context)?;
    budget(total, weights, mark, c.usable)
}

/// The bytes a load of `formats` at `context` rows reserves, those of its weights, and those of the
/// position a replay marks: one kept position of a serving load, in the same place beside the layout.
fn planned(formats: Formats, context: u32) -> Result<(u64, u64, u64), String> {
    let (report, total) = plan_report_for_steer(Drafter::Absent, formats, None, None, 1, None, context, None)?;
    Ok((total, report.part_bytes("target-weights"), report.part_bytes(PREFIX_PART)))
}

// TODO(proof #1217): all weights fit inside the arena and arena, marked position and owner fit the grant.
fn budget(total: u64, weights: u64, mark: u64, usable: u64) -> Result<Budget, String> {
    let overhead = STOCK_RESERVE.checked_add(mark);
    let arena = overhead
        .and_then(|n| total.checked_sub(n))
        .ok_or("invalid Muse owner reserve")?;
    if weights == 0 || weights > arena || total > usable {
        return Err(format!(
            "Muse requires {total} bytes with {weights} weight bytes and {mark} of a marked position, allowed {usable}"
        ));
    }
    Ok(Budget {
        blocks: N_LAYERS,
        arena,
        weights,
        overhead: total - arena,
        usable,
    })
}

pub(crate) fn run(c: &Config) -> Result<(), String> {
    let spec = descriptor(&c.engine_config()?)?;
    let (.., mark) = planned(Formats::of(&spec), c.context)?;
    crate::signals::register_direct()?;
    let files = crate::engine::direct_load::WeightFiles::open(&c.model, [])?;
    let (_exclusive, lease) = acquire(None)?;
    c.live.set_phase("loading", "opening Muse Glimmer Direct");
    let ended = Ended::default();
    let model = ResidentModel::open_and_load_inner(
        &c.model,
        &files,
        &c.kernels,
        &c.h6,
        &spec,
        c.context,
        false,
        Drafter::Absent,
        false,
        false,
        super::spec::DraftLogitScale::default(),
        None,
        None,
        false,
        false,
        Tapping {
            plan: None,
            capture: None,
            profile: None,
            lease: Some(&lease),
        },
        mark,
        &c.live,
        &ended,
        Some(c),
    )
    .map_err(|e| ended.told(e.to_string()))?;
    c.live.set_phase("closing", "Muse Glimmer Rapid");
    model.close().map_err(|e| e.to_string())
}

/// Whether a candidate that changes the decode step (`rows == 1`) or the prompt programs changes the
/// programs `what` in a replay: one request then runs its kind at every context length.
// TODO(proof #1217): in a replay every program a candidate's rows name is scored, and no other.
fn replayed(what: &str, rows: usize) -> bool {
    let of = |names: &[&str]| names.iter().any(|n| what.starts_with(n));
    if rows == 1 {
        of(&["decode_chunk(", "decode_group(", "decode_tail_readout("])
    } else {
        of(&["pf_pages(", "pf_group_pre[", "pf_post["])
    }
}

// Exclude programs that are prepared for a different request shape from the trial signature.
// The contexts of a timed round fit inside the first KV chunk. The timed decode always includes readout.
pub(crate) fn visible(what: &str, rows: usize, prefix: usize) -> bool {
    if rapid_family::replaying() {
        return replayed(what, rows);
    }
    let tile = PREFILL_ROWS as usize;
    let page = super::layout::PF_PAGE as usize;
    if what.starts_with("decode_chunk(") {
        return what.contains(&format!(
            ",pages={},first=true)",
            (prefix + 1).div_ceil(page)
        ));
    }
    if what.starts_with("pf_pages(") {
        return (1..=rows.div_ceil(page)).any(|p| what.contains(&format!(",p={p},first=true)")));
    }
    if what.starts_with("pf_group_pre[") || what.starts_with("pf_post[") {
        return !super::runtime::pf_pair_enabled() || (1..=tile).contains(&(rows % (2 * tile)));
    }
    what.starts_with("decode_group(") || what.starts_with("decode_tail_readout(")
}

// The paired path merges two independently built streams instead of using direct_trace::edges.
pub(super) fn merge_pair(
    b: &DagBinder<'_>,
    streams: [(Vec<Node>, Vec<u32>); 2],
    reuse: &[Span],
    score: Option<&dyn Fn(&Operation, u32) -> u32>,
) -> CardResult<Vec<Node>> {
    Ok(rapid_family::issue(
        crate::engine::direct_list::merge_pair(b, streams, reuse, score)?,
    )?)
}

struct Adapter<'a, F> {
    model: ResidentModel,
    c: &'a Config,
    lease: &'a Lease,
    sram: ResidentBuffer,
    rebuild: F,
    rows: usize,
    pick: Choice,
    /// The rows read since the request began: a prompt pass takes its tokens by their position.
    stream: Vec<u32>,
    /// The card's pick behind the last row read.
    picked: Option<u32>,
    /// The scores on the card are those of another position than the one returned to.
    stale: bool,
    /// What later rows overwrite: the rings of the sliding window, which a marked position holds a copy of.
    state: PromptState,
    /// The marked positions, each with the rows read in front of it.
    mark: Mark<Vec<u32>>,
}

pub(super) fn screen(
    c: &Config,
    model: ResidentModel,
    lease: &Lease,
    sram: ResidentBuffer,
    rebuild: impl FnMut(&mut ResidentModel, bool) -> CardResult<()>,
) -> CardResult<ResidentModel> {
    let mut model = model;
    let state = prompt::state(&model.layout);
    let mark = lease
        .before_program()
        .map_err(|e| e.to_string())
        .and_then(|()| Mark::open(&mut model.session, &state).map_err(|e| format!("Muse marked position: {e}")));
    let mark = match mark {
        Ok(mark) => mark,
        Err(e) => {
            let close = model.session.close().map_err(|e| e.to_string());
            rapid_family::finish(Err(e), close)?;
            unreachable!()
        }
    };
    let mut adapter = Adapter {
        model,
        c,
        lease,
        sram,
        rebuild,
        rows: 0,
        pick: greedy()?,
        stream: Vec::new(),
        picked: None,
        stale: false,
        state,
        mark,
    };
    let outcome = rapid_family::screen(c, &mut adapter);
    if outcome.is_err() {
        let close = adapter.model.session.close().map_err(|e| e.to_string());
        rapid_family::finish(outcome, close)?;
        unreachable!()
    }
    Ok(adapter.model)
}

// TODO(proof #1217): only one valid decode row may follow the populated prefix, and prefill starts at zero.
fn validate(
    ids: &[i32],
    pos: usize,
    rows: usize,
    decode: bool,
    context: u32,
) -> Result<(), String> {
    if ids.is_empty()
        || pos != rows
        || (decode && ids.len() != 1)
        || (!decode && pos != 0)
        || pos
            .checked_add(ids.len())
            .is_none_or(|end| end > context as usize)
        || ids.iter().any(|&id| id < 0 || id as usize >= VOCAB)
    {
        return Err("Muse Rapid invalid token, context or prefix position".into());
    }
    Ok(())
}

/// A prompt tile starts on a multiple of its rows, as every tile of a serving prompt does: read from
/// row 0 or from a kept position, two tiles apart. No program reads a tile that lies across two pages
/// of values.
// TODO(proof #1217): a replay starts prompt tiles only at rows serving starts them at.
fn tile_start(pos: usize) -> Result<(), String> {
    match pos.is_multiple_of(PREFILL_ROWS as usize) {
        true => Ok(()),
        false => Err(format!("Muse reads prompt tiles from a multiple of {PREFILL_ROWS} rows, not from row {pos}")),
    }
}

fn greedy() -> Result<Choice, String> {
    Choice::new(
        &GenParams {
            temperature: 0.,
            ..Default::default()
        },
        None,
    )
}

impl<F> Adapter<'_, F> {
    fn prefill(&mut self, ids: &[i32]) -> CardResult<()> {
        validate(ids, 0, self.rows, false, self.c.context)?;
        self.stream = ids.iter().map(|&id| id as u32).collect();
        self.read(0)
    }

    /// The rows of the stream from `from` on, as serving reads the rest of a long prompt: pairs of tiles
    /// on their grid, and the pick behind the last row.
    fn read(&mut self, from: usize) -> CardResult<()> {
        self.picked = None;
        let ids = &self.stream;
        let p = Prompt {
            ids,
            embeds: &EmbedRows {
                positions: vec![],
                rows: vec![],
                images: vec![],
            },
            stop: &AtomicBool::new(false),
            pick: &self.pick,
            blocks: false,
            steer_mark: None,
            together: None,
        };
        let model = &mut self.model;
        let (first, rows) = pass(
            model,
            &p,
            from,
            true,
            &self.c.live,
            None,
            &mut |_, _, _| Ok(false),
            |_, _| {
                self.lease.before_program()?;
                Ok(())
            },
        )?;
        if rows != ids.len() {
            return Err("Muse Rapid incomplete prompt".into());
        }
        let picked = match first {
            Some(token) => token,
            None => self.model.pick_logits(&self.pick, (rows - 1) as u32)?,
        };
        (self.rows, self.picked, self.stale) = (rows, Some(picked), false);
        Ok(())
    }
}

impl<F> Adapter<'_, F> {
    // The full-attention caches are only appended to, and a row never reads past its own position: a
    // marked position is the rings, and the rows read in front of it, which a pass takes by their
    // position. The model keeps nothing else of a request on the host.
    fn mark_at(&mut self, slot: usize) -> Result<bool, String> {
        let lease = self.lease;
        self.mark
            .save(&mut self.model.session, &self.state, slot, self.rows, self.stream.clone(), &|| lease.before_program().map_err(|e| e.to_string()))
            .map_err(|e| e.to_string())?;
        Ok(true)
    }

    // The rows in front of the position stay as they are on the card, whoever read them and whether
    // this request has read as far. Rows are read next: the pick and the scores are of another position.
    fn rewind_to(&mut self, slot: usize) -> Result<(), String> {
        let lease = self.lease;
        let (rows, stream) = self
            .mark
            .restore(&mut self.model.session, &self.state, slot, &|| lease.before_program().map_err(|e| e.to_string()))
            .map_err(|e| e.to_string())?;
        if stream.len() != rows {
            return Err(format!("Muse marked row {rows} with {} rows in front of it", stream.len()));
        }
        (self.stream, self.rows, self.picked, self.stale) = (stream.clone(), rows, None, true);
        Ok(())
    }
}

impl<F: FnMut(&mut ResidentModel, bool) -> CardResult<()>> Resident for Adapter<'_, F> {
    fn retire(&mut self) -> Result<(), String> {
        self.lease.before_program().map_err(|e| e.to_string())?;
        let s = &mut self.model.session;
        s.finish_uploads().map_err(|e| e.to_string())?;
        s.reset_programs().map_err(|e| e.to_string())?;
        // (the copies of the marked position went with every other program: the position stays)
        let _ = self.mark.forget();
        rapid_family::check_pages(&mut Some(s.total_command_pages()), s.free_command_pages())
    }
    fn control_pages(&self) -> Option<usize> {
        Some(rapid_family::free_command_pages(&self.model.session) + self.mark.pages())
    }
    fn command_pool_pages(&self) -> Option<(usize, usize)> {
        Some((
            self.model.session.free_command_pages(),
            self.model.session.total_command_pages(),
        ))
    }
    fn rebind(&mut self, prefix: usize, rows: usize) -> Result<(), rapid_family::RebindError> {
        // A timed decode round follows a prefix: a replay names the decode step by its one row.
        let decode = prefix != 0 || (rapid_family::replaying() && rows == 1);
        self.lease
            .before_program()
            .map_err(|e| rapid_family::RebindError::Fatal(e.into()))?;
        rapid_family::stage_active_kernels(&mut self.model.session)?;
        (self.rebuild)(&mut self.model, decode).map_err(rapid_family::prepare_error)?;
        self.mark.ready(&mut self.model.session, &self.state)
            .map_err(|e| rapid_family::prepare_error(crate::engine::direct_prefix::preparation_context(e, |e| format!("Muse marked position: {e}"))))
    }

    fn reset(&mut self, prefix: &[i32]) -> Result<(), String> {
        self.lease.before_program().map_err(|e| e.to_string())?;
        let m = &mut self.model;
        zero_kv_cache(&mut m.session, self.sram, &m.layout).map_err(|e| e.to_string())?;
        self.rows = 0;
        self.stream.clear();
        (self.picked, self.stale) = (None, false);
        self.mark.clear();
        if !prefix.is_empty() {
            self.prefill(prefix).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn forward(&mut self, ids: &[i32], pos: usize, decode: bool) -> Result<(), String> {
        self.lease.before_program().map_err(|e| e.to_string())?;
        if decode {
            validate(ids, pos, self.rows, true, self.c.context)?;
            self.picked = None;
            self.model
                .step_token(ids[0] as u32, pos as u32, true)
                .map_err(|e| e.to_string())?;
            let picked = self
                .model
                .pick_logits(&self.pick, pos as u32)
                .map_err(|e| e.to_string())?;
            self.stream.push(ids[0] as u32);
            self.rows += 1;
            (self.picked, self.stale) = (Some(picked), false);
        } else {
            self.prefill(ids).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
    fn scores(&mut self) -> Result<Vec<f32>, String> {
        if self.stale {
            return Err("Muse keeps no scores of a marked position".into());
        }
        self.model.read_logits_f32().map_err(|e| e.to_string())
    }

    fn extend(&mut self, ids: &[i32], pos: usize) -> Result<(), String> {
        let end = rows_end(pos, ids.len(), self.rows, self.c.context as usize)?;
        tile_start(pos)?;
        rapid_family::check_tokens(ids, VOCAB as u64)?;
        self.lease.before_program().map_err(|e| e.to_string())?;
        self.stream.truncate(pos);
        self.stream.extend(ids.iter().map(|&id| id as u32));
        self.c.live.set_phase("prefill", "Rapid Muse Glimmer");
        self.read(pos).map_err(|e| {
            // (the rows of a failed tile are in no cache: the request is over)
            self.stream.truncate(pos);
            format!("Muse rows {pos}..{end}: {e}")
        })
    }

    // The readout behind a prompt and behind a step leave the pick the card's lists or scores decide.
    fn pick(&mut self) -> Result<i32, String> {
        let token = self.picked.ok_or("Muse has no pick behind a failed read or an empty request")?;
        i32::try_from(token).map_err(|_| format!("Muse picked {token}"))
    }

    fn mark(&mut self, slot: usize) -> Result<bool, String> {
        self.mark_at(slot)
    }

    fn rewind(&mut self, slot: usize) -> Result<(), String> {
        self.rewind_to(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rapid_greedy_reads_the_serving_lists() {
        assert!(greedy().unwrap().lists());
    }

    #[test]
    fn only_replayed_shapes_are_scored() {
        assert!(visible(
            "decode_chunk(t=1,l=3,c=0,pages=2,first=true)",
            1,
            4096
        ));
        assert!(!visible(
            "decode_chunk(t=1,l=3,c=0,pages=2,first=true)",
            1,
            4095
        ));
        assert!(visible("pf_pages(l=3,c=0,p=1,first=true)", 4097, 0));
        assert!(visible("pf_pages(l=3,c=0,p=2,first=true)", 4097, 0));
        assert!(!visible("pf_pages(l=3,c=0,p=2,first=true)", 4096, 0));
        assert!(visible("pf_group_pre[0]", 1025, 0));
        assert!(!visible("decode_tail(t=1)", 1, 1));
    }
    #[test]
    fn owner_included_once() {
        let total = STOCK_RESERVE + 100;
        assert_eq!(budget(total, 100, 0, total).unwrap().arena, 100);
        assert!(budget(total, 100, 0, total - 1).is_err());
        assert!(budget(total, 101, 0, total).is_err());
        assert!(budget(0, 1, 0, total).is_err());
        // the marked position lies beside the arena, inside the grant
        let b = budget(total + 7, 100, 7, total + 7).unwrap();
        assert_eq!((b.arena, b.overhead), (100, STOCK_RESERVE + 7));
        assert!(budget(total + 7, 100, 7, total + 6).is_err());
        assert!(budget(total + 7, 100, 8, total + 7).is_err());
        assert!(budget(total, 1, u64::MAX, u64::MAX).is_err());
    }
    /// What the longest context takes on one card, by format, beside one marked position, and the longest
    /// context BF16 holds there. (The numbers a replay at the model's maximum is planned from.)
    #[test]
    fn the_longest_context_by_format_beside_a_marked_position() {
        use super::super::{layout::WeightMode, KV_CHUNK, MAX_CTX};
        const USABLE: u64 = 95 << 30;
        let fp8 = Formats { weights: WeightMode::Fp8, values8: true };
        let fits = |f, ctx| planned(f, ctx).is_ok_and(|(total, weights, mark)| budget(total, weights, mark, USABLE).is_ok());
        for (name, f) in [("BF16", Formats::BF16), ("FP8 weights, BF16 values", Formats { values8: false, ..fp8 }), ("FP8 weights and values", fp8)] {
            let (total, weights, mark) = planned(f, MAX_CTX).unwrap();
            // the marked position is one kept position of serving: the rings, at every context
            assert_eq!(mark, planned(f, KV_CHUNK).unwrap().2);
            assert!(mark > 0 && total > weights + mark + STOCK_RESERVE);
            let most = (1..=MAX_CTX / KV_CHUNK).rev().map(|n| n * KV_CHUNK).find(|&ctx| fits(f, ctx));
            eprintln!("Muse Glimmer {name} at {MAX_CTX}: {total} bytes ({weights} weights, {mark} marked position) of {USABLE}; longest context that fits: {most:?}");
        }
    }

    #[test]
    fn a_replay_reads_tiles_from_their_grid() {
        let tile = PREFILL_ROWS as usize;
        for pos in [0, tile, 2 * tile, 1 << 20] {
            assert!(tile_start(pos).is_ok());
        }
        for pos in [1, tile - 1, tile + 4, 2 * tile + 4] {
            assert!(tile_start(pos).unwrap_err().contains(&pos.to_string()));
        }
    }

    /// A block of a replay: 4,096 positions from a multiple of 4,096, all but the last `steps` of them read
    /// in one call. Serving's rule cuts them into three whole pairs and the rest, a pair with a padded
    /// second tile or one tile, behind which the readout runs: no row goes to a step or is read twice.
    #[test]
    fn a_block_of_a_replay_reads_whole_pairs_first_and_its_ragged_rest_last() {
        use super::super::MAX_CTX;
        use crate::engine::direct_prompt::{Plan, Tail};
        use prompt::{select, Pass, TILE};
        const BLOCK: usize = 4096;
        let (tile, ctx) = (PREFILL_ROWS as usize, MAX_CTX as usize);
        let none = EmbedRows { positions: vec![], rows: vec![], images: vec![] };
        let plan = Plan::new(tile, ctx, true, Tail::Smaller);
        for steps in [0, 1, 32, 511, 512] {
            for block in [0, 1, 2, ctx / BLOCK / 2, ctx / BLOCK - 1] {
                let (pos, end) = (block * BLOCK, (block + 1) * BLOCK - steps);
                assert!(tile_start(pos).is_ok());
                let (mut at, mut passes) = (pos, vec![]);
                while at < end {
                    let (pass, rows, pick) = select(plan, at, end, usize::MAX, true, false, &none);
                    assert_eq!(pick.is_some(), at + rows == end, "the readout of rows {at}..{end}");
                    passes.push((pass, rows));
                    at += rows;
                }
                assert_eq!(at, end);
                assert_eq!(passes[..3], [(Pass::Pair, TILE); 3], "block {block}, {steps} steps");
                let rest = BLOCK - 3 * TILE - steps;
                assert_eq!(passes[3..], [(if rest > tile { Pass::Pair } else { Pass::Tile }, rest)], "block {block}, {steps} steps");
            }
        }
    }

    #[test]
    fn a_replay_scores_the_programs_its_rows_name_at_every_context_length() {
        for what in ["pf_pages(l=3,c=0,p=1,first=true)", "pf_pages(l=3,c=5,p=4,first=false)", "pf_group_pre[0]", "pf_post[2]"] {
            assert!(replayed(what, 1024) && !replayed(what, 1), "{what}");
        }
        for what in ["decode_chunk(t=1,l=3,c=0,pages=2,first=true)", "decode_chunk(t=1,l=3,c=7,pages=4,first=false)", "decode_group(3)", "decode_tail_readout(t=1)"] {
            assert!(replayed(what, 1) && !replayed(what, 1024), "{what}");
        }
        // the step without its readout never runs in a replay, and other programs are no candidate's
        assert!(!replayed("decode_tail(t=1)", 1) && !replayed("readout", 1) && !replayed("readout", 1024));
        // a timed round is scored as before
        assert!(!rapid_family::replaying() && !visible("pf_pages(l=3,c=0,p=2,first=true)", 4096, 0));
    }

    #[test]
    fn request_bounds() {
        assert!(validate(&[0, 1], 0, 0, false, 2).is_ok());
        assert!(validate(&[0], 1, 1, true, 2).is_ok());
        assert!(validate(&[0], 1, 0, true, 2).is_err());
        assert!(validate(&[0, 1], 1, 1, true, 3).is_err());
        assert!(validate(&[0], usize::MAX, usize::MAX, true, 3).is_err());
        assert!(validate(&[-1], 0, 0, false, 2).is_err());
        assert!(validate(&[VOCAB as i32], 0, 0, false, 2).is_err());
    }
}
