//! Drop the two lazy program caches while keeping the native load and its staged kernels.
use super::super::{pages::Paged, reuse};
use super::{check_host, describe, s, zero_spans, Engine, Left, Model, Options, Result};
use crate::engine::direct_close::all;
use crate::engine::direct_prefix::Kept;
use crate::engine::direct_schedule::{StepOrder, STEP_ORDER_ENV};
use crate::engine::direct_state::{
    replay::{self, rows_end, Mark},
    PromptState,
};
use crate::engine::rapid_family::{self, Budget, Config};

fn options(c: &Config) -> Result<Options> {
    Ok(Options {
        model_dir: c.model.clone(),
        kernels_dir: c.kernels.clone(),
        h6: c.h6.clone(),
        precision: c.engine_config()?.precision,
        max_ctx: c.context.into(),
        hbm_budget: c.usable,
        draft: false,
        lanes: 1,
        keep: Default::default(),
        probes: None,
        nic: false,
        images: None,
        verbose: false,
        dump: false,
        parent: None,
        steer: None,
    })
}

/// The load of `c`, and the HBM of the position a replay marks: beside the plan, as the kept
/// positions of a serving load are. Narrower prompt tiles make the room, as they do for the context.
fn planned(c: &Config) -> Result<(Options, Model, u64)> {
    let o = options(c)?;
    let ((o, model), mark) = replay::beside(c.usable, |card| {
        let o = Options { hbm_budget: card, ..o.clone() };
        let model = describe(&o)?;
        let (reserved, mark) = (model.plan.serving_bytes()?, replay::bytes(&reuse::planned(&model.d, &model.plan)?));
        Ok(((o, model), reserved, mark))
    })?;
    Ok((o, model, mark))
}

pub(crate) fn check(c: &Config) -> Result<Budget> {
    let (_, model, mark) = planned(c)?;
    rapid_family::check_tokens(&c.tokens, model.spec.vocab)?;
    check_host(&model, None, [])?;
    let arena = model.plan.total()?;
    Ok(Budget {
        blocks: model.d.n_layers,
        usable: c.usable,
        arena,
        weights: model.plan.weights,
        overhead: model
            .plan
            .serving_bytes()?
            .checked_sub(arena)
            .and_then(|n| n.checked_add(mark))
            .ok_or("Inkling arena exceeds the load plan")?,
    })
}

pub(crate) fn run(c: &Config) -> Result<()> {
    let (o, model, mark) = planned(c)?;
    crate::signals::register_direct()?;
    let kept = Kept { slots: 1, slots_bytes: mark, park: None };
    let mut e = Engine::open(&o, model, &kept)?;
    let marked = e.state(None).and_then(|state| {
        e.owner.lease.before_program().map_err(s)?;
        let mark = Mark::open(e.session(), &state).map_err(|e| format!("Inkling 2 marked position: {e}"))?;
        Ok((state, mark))
    });
    let (state, mark) = match marked {
        Ok(v) => v,
        Err(why) => return rapid_family::finish(Err(why), e.close(Left::Whole)),
    };
    let mut adapter = Adapter { e, free: None, at: At::default(), state, mark };
    adapter
        .e
        .owner
        .live
        .set_phase("ready", "Rapid Inkling 2 ready");
    let result = rapid_family::screen(c, &mut adapter);
    adapter.e.owner.live.set_phase("closing", "Rapid Inkling 2");
    rapid_family::finish(result, adapter.e.close(Left::Whole))
}

/// The setting can give the control another launch order than the load serves by default.
fn control_is(order: StepOrder, default: StepOrder) -> String {
    if order == default {
        return "serving".into();
    }
    format!("its decode steps launch in the {} order, set by {STEP_ORDER_ENV}, and serving defaults to {}", order.name(), default.name())
}

#[test]
fn a_control_in_another_order_is_not_called_the_served_program() {
    let (listed, critical) = (StepOrder::Listed, StepOrder::Critical);
    for order in [listed, critical] {
        assert_eq!(control_is(order, order), "serving");
    }
    for (order, default) in [(listed, critical), (critical, listed)] {
        let note = control_is(order, default);
        assert!(note.contains(&format!("the {} order", order.name())) && note.ends_with(default.name()) && !note.contains('\t'), "{note}");
    }
}

/// Why the prompt programs of a replay cannot be changed: the groups of a tile that attends page by page are not
/// among the programs a candidate is made of (#1360). A replay of changed decode steps (one row) reads its
/// prompt with them as serving does.
// TODO(proof #1217): no candidate for the prompt runs beside programs that Rapid did not see.
fn unseen(replaying: bool, rows: usize, paged: u64) -> Option<&'static str> {
    (replaying && rows > 1 && paged > 0).then_some(
        "the prompt tiles of this load attend page by page, and Rapid cannot change those programs yet (#1360). \
         With GAUDIUM_IK_PAGES=0 it can, but then the control is not the program that serving runs",
    )
}

#[test]
fn a_replay_of_the_prompt_refuses_tiles_of_pages() {
    assert!(unseen(true, 1024, 1024).is_some_and(|why| why.contains("#1360") && why.contains("GAUDIUM_IK_PAGES=0")));
    assert_eq!([unseen(true, 1, 1024), unseen(true, 1024, 0), unseen(false, 1024, 1024)], [None; 3]);
}

/// Where a request stands: the rows read, the card's pick behind the last of them, and the row of
/// the last pass the drafter's next block would start from.
#[derive(Clone, Copy, Default)]
struct At {
    rows: usize,
    pick: Option<i32>,
    markov: u64,
}

struct Adapter {
    e: Engine,
    free: Option<usize>,
    at: At,
    /// What later rows overwrite: the sliding rings and the short histories, which a marked position
    /// holds a copy of.
    state: PromptState,
    /// The marked positions, each with where the request stood there.
    mark: Mark<At>,
}

impl Adapter {
    fn context(&self) -> usize {
        self.e.model.plan.max_ctx as usize
    }

    /// The rows of `ids` at `pos`, in the tiles serving reads the rest of a long prompt in: the pick
    /// behind the last one.
    fn tiles(&mut self, ids: &[i32], pos: usize) -> Result<i32> {
        let (from, end) = (pos as u64, (pos + ids.len()) as u64);
        let mut at = from;
        loop {
            let (next, token) = self.e.tile(at, end, end, false, &|row| ids[(row - from) as usize], &[])?;
            self.e.owner.live.prefill_progress(next);
            if let Some(token) = token {
                return Ok(token);
            }
            at = next;
        }
    }
}

impl Adapter {
    // The global caches are only appended to, and a row never reads past its own position: a marked
    // position is the rings and the short histories, and where the request stood.
    fn mark_at(&mut self, slot: usize) -> Result<bool> {
        let e = &mut self.e;
        let lease = &e.owner.lease;
        let session = e.session.as_mut().ok_or("Inkling 2 session closed")?;
        self.mark.save(session, &self.state, slot, self.at.rows, self.at, &|| lease.before_program().map_err(s)).map_err(s)?;
        Ok(true)
    }

    // The rows in front of the position stay as they are on the card, whoever read them and whether
    // this request has read as far. Rows are read next: the scores are of another position.
    fn rewind_to(&mut self, slot: usize) -> Result<()> {
        let e = &mut self.e;
        let lease = &e.owner.lease;
        let session = e.session.as_mut().ok_or("Inkling 2 session closed")?;
        let (rows, &at) = self.mark.restore(session, &self.state, slot, &|| lease.before_program().map_err(s)).map_err(s)?;
        if rows != at.rows {
            return Err(format!("Inkling 2 marked row {rows} where the request stood at row {}", at.rows));
        }
        (self.at, e.markov, e.last_logits) = (At { pick: None, ..at }, at.markov, None);
        Ok(())
    }
}

impl rapid_family::Resident for Adapter {
    fn control_pages(&self) -> Option<usize> {
        Some(rapid_family::free_command_pages(self.e.session.as_ref()?) + self.mark.pages())
    }
    fn command_pool_pages(&self) -> Option<(usize, usize)> {
        let s = self.e.session.as_ref()?;
        Some((s.free_command_pages(), s.total_command_pages()))
    }
    fn control_is(&self) -> String {
        let (d, plan) = (&self.e.model.d, &self.e.model.plan);
        if Paged::tiles(d, plan.tile, plan.max_ctx) != plan.paged {
            return "its prompt tiles attend over the whole context at once, set by GAUDIUM_IK_PAGES, and serving defaults to page by page".into();
        }
        control_is(self.e.model.step_order, self.e.model.step_default)
    }
    fn rebind(&mut self, _: usize, rows: usize) -> std::result::Result<(), rapid_family::RebindError> {
        if let Some(why) = unseen(rapid_family::replaying(), rows, self.e.model.plan.paged) {
            return Err(rapid_family::RebindError::Fatal(why.into()));
        }
        // The programs of a load are made as a request needs them and fill the command pages: the
        // copies of a marked position come first, as those of a kept position do in serving.
        self.e.owner.lease.before_program().map_err(|e| rapid_family::RebindError::Fatal(e.into()))?;
        let session = self.e.session.as_mut()
            .ok_or_else(|| rapid_family::RebindError::Fatal("Inkling 2 session closed".into()))?;
        rapid_family::stage_active_kernels(session)?;
        self.mark.ready(session, &self.state)
            .map_err(|e| rapid_family::prepare_error(crate::engine::direct_prefix::preparation_context(e, |e| format!("Inkling 2 marked position: {e}"))))
    }
    fn retire(&mut self) -> Result<()> {
        let e = &mut self.e;
        e.owner
            .live
            .set_phase("loading", "Rapid Inkling 2 releasing programs");
        e.owner.lease.before_program().map_err(s)?;
        let session = e.session.as_mut().ok_or("Inkling 2 session closed")?;
        session.finish_uploads().map_err(s)?;
        self.mark.retire(session).map_err(s)?;
        let old = std::mem::take(&mut e.steps)
            .into_values()
            .chain(std::mem::take(&mut e.prompt).into_values());
        all(old.map(|step| step.release(session, &mut e.routes))).map_err(s)?;
        e.sizes.clear();
        e.pages.clear();
        e.seen.clear();
        e.last_keys.clear();
        e.last_logits = None;
        rapid_family::check_pages(&mut self.free, rapid_family::free_command_pages(session))
    }

    fn reset(&mut self, prefix: &[i32]) -> Result<()> {
        let e = &mut self.e;
        e.owner.lease.before_program().map_err(s)?;
        let zero = e.zero_targets();
        let scratch = e.scratch;
        let tile = e.rapid_zero.ok_or("Inkling 2 load missing zero tile")?;
        zero_spans(e.session(), tile, zero.into_iter().chain([scratch])).map_err(s)?;
        e.markov = 0;
        e.last_logits = None;
        self.at = At::default();
        self.mark.clear();
        let prompt = if prefix.is_empty() {
            rapid_family::rows()
        } else {
            prefix.len()
        };
        self.e
            .owner
            .live
            .begin_request(prompt as u64, "K=0", "Rapid Inkling 2");
        if !prefix.is_empty() {
            let pick = self.e.prefill(prefix)?;
            self.at = At { rows: prefix.len(), pick: Some(pick), markov: self.e.markov };
        }
        Ok(())
    }

    fn forward(&mut self, ids: &[i32], pos: usize, decode: bool) -> Result<()> {
        let pick = match (decode, ids) {
            (true, &[token]) => {
                rows_end(pos, 1, self.at.rows, self.context())?;
                self.e.owner.live.set_phase("decode", "Rapid Inkling 2");
                let pick = self.e.step(token, pos as u64)?;
                self.e.owner.live.step(1, 0, 0);
                pick
            }
            (false, _) if pos == 0 => self.e.prefill(ids)?,
            _ => return Err("Inkling 2 requires uncached prefill or a single decode row".into()),
        };
        self.at = At { rows: pos + ids.len(), pick: Some(pick), markov: self.e.markov };
        Ok(())
    }
    fn end_sample(&self, status: &str) {
        self.e.owner.live.end_request_with(status);
    }
    fn heartbeat(&self, detail: &str) {
        self.e.owner.live.set_phase("ready", detail);
    }
    fn scores(&mut self) -> Result<Vec<f32>> {
        Ok(self
            .e
            .logits_of(0)?
            .into_iter()
            .map(crate::fp8::bf16_to_f32)
            .collect())
    }

    fn extend(&mut self, ids: &[i32], pos: usize) -> Result<()> {
        let end = rows_end(pos, ids.len(), self.at.rows, self.context())?;
        rapid_family::check_tokens(ids, self.e.model.spec.vocab)?;
        self.e.owner.live.set_phase("prefill", "Rapid Inkling 2");
        // (the rows of a failed tile are in no cache: the request is over)
        self.at.pick = None;
        let pick = self.tiles(ids, pos).map_err(|e| format!("Inkling 2 rows {pos}..{end}: {e}"))?;
        self.at = At { rows: end, pick: Some(pick), markov: self.e.markov };
        Ok(())
    }

    // The head of a prompt's last tile and of a step leave the card's own pick.
    fn pick(&mut self) -> Result<i32> {
        self.at.pick.ok_or_else(|| "Inkling 2 has no pick behind a failed read or an empty request".into())
    }

    fn mark(&mut self, slot: usize) -> Result<bool> {
        self.mark_at(slot)
    }

    fn rewind(&mut self, slot: usize) -> Result<()> {
        self.rewind_to(slot)
    }
}

#[test]
fn rapid_control_uses_the_serving_mini_prompt_and_step_lowering() {
    use super::super::{
        plan,
        tests::{check_lowered, routed},
    };
    use super::{prompt_graph, PromptKey};
    let d = routed(plan::MAX_TILE).with_fp8_banks(false);
    let ctx = super::IK_CHUNK;
    let p = plan::build(&d, ctx, plan::MAX_TILE).unwrap();
    let build = |rows| {
        let (_, t) = plan::tile_at(rows, ctx, &|w| w <= p.tile);
        let prompt = prompt_graph(
            &d,
            None,
            ctx,
            PromptKey::App(0, t, u64::from(!d.apps[0].sliding)),
        )
        .unwrap()
        .0;
        let step = plan::lane_lower(&d, &p, plan::chunks(&d, ctx), 1).unwrap();
        let shape = |l: &super::Lowered| {
            (
                check_lowered(l).tiles,
                l.ops
                    .iter()
                    .map(|op| (op.node.clone(), op.work.clone()))
                    .collect::<Vec<_>>(),
            )
        };
        (t, shape(&prompt), shape(&step))
    };
    let serving = build(256);
    assert!(!serving.1 .1.is_empty() && !serving.2 .1.is_empty());
    for (rows, prefix) in [(256, 0), (1, 256)] {
        assert_eq!(rapid_family::control(rows, prefix, || build(256)), serving);
    }
}

/// The control launches a step as serving does, a candidate starts from there, and the listed order
/// of `GAUDIUM_DIRECT_STEP_ORDER` is a control too, from which the serving order is a candidate.
#[test]
fn rapid_orders_a_step_from_the_order_serving_launches() {
    use super::issued;
    use crate::engine::direct_schedule::priority::{Weights, CRITICAL};
    use g2cf_exec::{
        arena::Arena,
        packets::dag::{Node, Operation},
    };
    use g2cf_mme_desc::{Bf16Matrix, Gemm};
    let mut hbm = Arena::hbm(0x1001_6000_0000_0000, 1 << 27).unwrap();
    let mut nodes = vec![];
    for i in 0..60 {
        let mut m = |rows: u64, row: u32| {
            let s = hbm.persistent(rows * u64::from(row) * 2, 128).unwrap();
            Bf16Matrix::new(s.address(), s.bytes(), row)
        };
        let (a, b, c) = (m(64, 128), m(128, 64), m(64, 64));
        nodes.push(Node {
            op: Operation::Gemm(Gemm::bf16(64, 128, 64, a, b, c).unwrap()),
            after: (0..i).filter(|p| (p * 19 + i * 17) % 37 == 0).collect(),
        });
    }
    let make = |order| {
        let made = issued(nodes.clone(), order).unwrap();
        let at = |n: &Node| match &n.op {
            Operation::Gemm(g) => (g.matrix_spans()[2].0, n.after.clone()),
            _ => unreachable!(),
        };
        made.iter().map(at).collect::<Vec<_>>()
    };
    let (listed, serving) = (Some(StepOrder::Listed), Some(StepOrder::Critical));
    let (was, new) = (make(listed), make(serving));
    assert_ne!(was, new);
    assert_eq!(make(None), was);
    // (a decode round: one row behind a prefix)
    for (order, own) in [(serving, &new), (listed, &was), (None, &was)] {
        assert_eq!(rapid_family::control(1, 256, || make(order)), *own);
    }
    let candidate = |weights, order| rapid_family::candidate(1, 256, weights, || make(order));
    assert_eq!(candidate(CRITICAL, serving), (new.clone(), 0));
    let (same, moved) = candidate(CRITICAL, listed);
    assert!(same == new && moved > 0);
    let (other, moved) = candidate(Weights([0, 0, 0, 0, 1, 0]), serving);
    assert!(other != new && moved > 0);
    // A prompt round leaves the steps, and a decode round the prompt, as they are.
    let prompt = rapid_family::candidate(256, 0, Weights([0, 0, 0, 0, 1, 0]), || make(serving));
    assert_eq!(prompt, (new, 0));
    assert_eq!(candidate(CRITICAL, None), (was, 0));
}

#[cfg(test)]
mod tests {
    use super::super::super::{plan, reuse, tests::routed};
    use super::replay;
    use crate::engine::inkling2::{step_bucket, IK_CHUNK};

    /// The Mini reads its longest context in BF16 beside a marked position, which holds the rings and
    /// the short histories: what a prompt tile or a step overwrites.
    #[test]
    fn the_mini_holds_its_longest_context_and_a_marked_position_in_bf16() {
        const USABLE: u64 = 95 << 30;
        let (d, ctx) = (routed(plan::MAX_TILE).with_fp8_banks(false), 256 * IK_CHUNK);
        assert_eq!(ctx, 1 << 20);
        let (p, mark) = replay::beside(USABLE, |card| {
            let p = plan::fit(&d, ctx, card)?;
            let (reserved, mark) = (p.serving_bytes()?, replay::bytes(&reuse::planned(&d, &p)?));
            Ok((p, reserved, mark))
        })
        .unwrap();
        assert_eq!(mark, p.rings.next_multiple_of(4096));
        assert!(p.serving_bytes().unwrap() + mark <= USABLE && p.max_ctx == ctx && p.tile >= plan::MIN_TILE);
        eprintln!(
            "Inkling 2 Mini BF16 at {ctx}: tiles of {} rows, weights {} K/V {} rings {} serving {} + marked position {mark} of {USABLE}",
            p.tile,
            p.weights,
            p.kv,
            p.rings,
            p.serving_bytes().unwrap()
        );
    }

    /// A replay reads on behind decode steps, at positions no tile of a cold prompt starts at: the tiles
    /// the engine picks there take every row once, in order, none past the context, and the last one
    /// ends the rows asked for, where the head runs.
    #[test]
    fn a_replay_reads_every_row_once_from_any_position() {
        let (d, ctx) = (routed(plan::MAX_TILE), 256 * IK_CHUNK);
        let most = plan::chunks(&d, ctx);
        let bucket = |end: u64| step_bucket(end.div_ceil(d.chunk), most);
        for tile in [plan::MAX_TILE, 256, plan::MIN_TILE] {
            for (from, steps) in [(0, 0), (0, 4), (1024, 1), (300_000, 4), (700_000, 64), (ctx - 2 * 1024 - 7, 3)] {
                let mut pos = from;
                while pos + 1024 <= ctx && pos < from + 3 * 1024 {
                    let end = pos + 1024;
                    let mut at = pos;
                    while at < end {
                        // (as `Engine::tile` asks, with the whole of the rows left as its prompt)
                        let (rows, t) = plan::next_tile(&d, tile, ctx, at, end - at, &bucket);
                        assert!(rows >= 1 && at + rows <= end && at + t <= ctx, "tile at {at}: {rows} of {t} rows");
                        assert!(bucket(at + t) <= plan::tile_chunks(&d, t, ctx) || t == 1, "tile at {at} reads too many chunks");
                        at += rows;
                    }
                    assert_eq!(at, end);
                    pos = (end + steps).min(ctx);
                }
            }
        }
    }

    /// A block of a replay: 4,096 positions from a multiple of 4,096, all but the last `steps` of them read
    /// in one call. The engine reads them in whole tiles of the width the depth allows, and pads only the
    /// tile that ends them, where the head runs.
    #[test]
    fn a_block_of_a_replay_reads_whole_tiles_first_and_its_ragged_rest_last() {
        const BLOCK: u64 = 4096;
        let (d, ctx) = (routed(plan::MAX_TILE), 256 * IK_CHUNK);
        let most = plan::chunks(&d, ctx);
        let bucket = |end: u64| step_bucket(end.div_ceil(d.chunk), most);
        for tile in [plan::MAX_TILE, 256, plan::MIN_TILE] {
            for steps in [0, 1, 32, 512] {
                for block in [0, 1, 20, 21, 42, 85, 170, ctx / BLOCK - 1] {
                    let (pos, end) = (block * BLOCK, (block + 1) * BLOCK - steps);
                    let (mut at, mut tiles) = (pos, 0);
                    while at < end {
                        // (as `Engine::tile` asks, with the whole of the rows left as its prompt)
                        let (rows, t) = plan::next_tile(&d, tile, ctx, at, end - at, &bucket);
                        assert!(rows >= 1 && at + rows <= end && at + t <= ctx, "tile at {at}: {rows} of {t} rows");
                        assert!(rows == t || at + rows == end, "a padded tile at {at} before the end of rows {pos}..{end}");
                        (at, tiles) = (at + rows, tiles + 1);
                    }
                    assert_eq!(at, end);
                    assert!(tiles >= (BLOCK - steps).div_ceil(tile), "{tiles} tiles of at most {tile} rows");
                }
            }
        }
    }
}
