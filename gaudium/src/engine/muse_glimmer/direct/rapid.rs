//! One text-only Muse Glimmer Direct owner for a resident Rapid session.
use super::{
    engine::{descriptor, plan_report_for_steer},
    layout::{Drafter, Formats},
    prompt::{pass, Prompt},
    runtime::{host_steps, zero_kv_cache, EmbedRows, ResidentModel, Tapping},
    sample::Choice,
    Result as CardResult, N_LAYERS, VOCAB,
};
use crate::engine::{
    direct_load::{host, packing::load_threads},
    direct_owner::{acquire, STOCK_RESERVE},
    direct_refusal::Ended,
    shared::lease::Lease,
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
    let (report, total) = plan_report_for_steer(
        Drafter::Absent,
        Formats::of(&spec),
        None,
        None,
        0,
        None,
        c.context,
        None,
    )?;
    budget(total, report.part_bytes("target-weights"), c.usable)
}

// TODO(rusty-bends-overhaul): all weights fit inside the arena and arena plus owner fits the grant.
fn budget(total: u64, weights: u64, usable: u64) -> Result<Budget, String> {
    let arena = total
        .checked_sub(STOCK_RESERVE)
        .ok_or("invalid Muse owner reserve")?;
    if weights == 0 || weights > arena || total > usable {
        return Err(format!(
            "Muse BF16 requires {total} bytes with {weights} weight bytes, allowed {usable}"
        ));
    }
    Ok(Budget {
        blocks: N_LAYERS,
        arena,
        weights,
        overhead: STOCK_RESERVE,
        usable,
    })
}

pub(crate) fn run(c: &Config) -> Result<(), String> {
    let spec = descriptor(&c.engine_config()?)?;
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
            profile: None,
            lease: Some(&lease),
        },
        0,
        &c.live,
        &ended,
        Some(c),
    )
    .map_err(|e| ended.told(e.to_string()))?;
    c.live.set_phase("closing", "Muse Glimmer Rapid");
    model.close().map_err(|e| e.to_string())
}

// Exclude programs that are prepared for a different request shape from the trial signature.
// Rapid contexts fit inside the first KV chunk. The timed decode always includes readout.
pub(crate) fn visible(what: &str, rows: usize, prefix: usize) -> bool {
    let tile = super::PREFILL_ROWS as usize;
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
}

pub(super) fn screen(
    c: &Config,
    model: ResidentModel,
    lease: &Lease,
    sram: ResidentBuffer,
    rebuild: impl FnMut(&mut ResidentModel, bool) -> CardResult<()>,
) -> CardResult<ResidentModel> {
    let mut adapter = Adapter {
        model,
        c,
        lease,
        sram,
        rebuild,
        rows: 0,
        pick: greedy()?,
    };
    let outcome = rapid_family::screen(c, &mut adapter);
    if outcome.is_err() {
        let close = adapter.model.session.close().map_err(|e| e.to_string());
        rapid_family::finish(outcome, close)?;
        unreachable!()
    }
    Ok(adapter.model)
}

// TODO(rusty-bends-overhaul): only one valid decode row may follow the populated prefix, and prefill starts at zero.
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
        let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        let p = Prompt {
            ids: &ids,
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
            0,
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
        if first.is_none() {
            self.model.pick_logits(&self.pick, (rows - 1) as u32)?;
        }
        self.rows = rows;
        Ok(())
    }
}

impl<F: FnMut(&mut ResidentModel, bool) -> CardResult<()>> Resident for Adapter<'_, F> {
    fn retire(&mut self) -> Result<(), String> {
        self.lease.before_program().map_err(|e| e.to_string())?;
        let s = &mut self.model.session;
        s.finish_uploads().map_err(|e| e.to_string())?;
        s.reset_programs().map_err(|e| e.to_string())?;
        rapid_family::check_pages(&mut Some(s.total_command_pages()), s.free_command_pages())
    }
    fn control_pages(&self) -> Option<usize> {
        Some(self.model.session.free_command_pages())
    }
    fn rebind(&mut self, prefix: usize, _: usize) -> Result<(), String> {
        (self.rebuild)(&mut self.model, prefix != 0).map_err(|e| e.to_string())
    }

    fn reset(&mut self, prefix: &[i32]) -> Result<(), String> {
        self.lease.before_program().map_err(|e| e.to_string())?;
        let m = &mut self.model;
        zero_kv_cache(&mut m.session, self.sram, &m.layout).map_err(|e| e.to_string())?;
        self.rows = 0;
        if !prefix.is_empty() {
            self.prefill(prefix).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn forward(&mut self, ids: &[i32], pos: usize, decode: bool) -> Result<(), String> {
        self.lease.before_program().map_err(|e| e.to_string())?;
        if decode {
            validate(ids, pos, self.rows, true, self.c.context)?;
            self.model
                .step_token(ids[0] as u32, pos as u32, true)
                .map_err(|e| e.to_string())?;
            self.model
                .pick_logits(&self.pick, pos as u32)
                .map_err(|e| e.to_string())?;
            self.rows += 1;
        } else {
            self.prefill(ids).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
    fn scores(&mut self) -> Result<Vec<f32>, String> {
        self.model.read_logits_f32().map_err(|e| e.to_string())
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
        assert_eq!(budget(total, 100, total).unwrap().arena, 100);
        assert!(budget(total, 100, total - 1).is_err());
        assert!(budget(total, 101, total).is_err());
        assert!(budget(0, 1, total).is_err());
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
