//! Drop the two lazy program caches while keeping the native load and its staged kernels.
use super::{check_host, describe, s, zero_spans, Engine, Left, Options, Result};
use crate::engine::direct_schedule::{StepOrder, STEP_ORDER_ENV};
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

pub(crate) fn check(c: &Config) -> Result<Budget> {
    let model = describe(&options(c)?)?;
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
            .ok_or("Inkling arena exceeds the load plan")?,
    })
}

pub(crate) fn run(c: &Config) -> Result<()> {
    let o = options(c)?;
    let model = describe(&o)?;
    crate::signals::register_direct()?;
    let e = Engine::open(&o, model, &Default::default())?;
    let mut adapter = Adapter { e, free: None };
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

struct Adapter {
    e: Engine,
    free: Option<usize>,
}

impl rapid_family::Resident for Adapter {
    fn control_pages(&self) -> Option<usize> {
        Some(self.e.session.as_ref()?.free_command_pages())
    }
    fn control_is(&self) -> String {
        control_is(self.e.model.step_order, self.e.model.step_default)
    }
    fn rebind(&mut self, _: usize, _: usize) -> Result<()> {
        Ok(())
    }
    fn retire(&mut self) -> Result<()> {
        let e = &mut self.e;
        e.owner
            .live
            .set_phase("loading", "Rapid Inkling 2 releasing programs");
        e.owner.lease.before_program().map_err(s)?;
        let session = e.session.as_mut().ok_or("Inkling 2 session closed")?;
        session.finish_uploads().map_err(s)?;
        let old = std::mem::take(&mut e.steps)
            .into_values()
            .chain(std::mem::take(&mut e.prompt).into_values());
        old.fold(Ok(()), |done, step| {
            done.and(step.release(session, &mut e.routes))
        })?;
        e.sizes.clear();
        e.pages.clear();
        e.seen.clear();
        e.last_keys.clear();
        e.last_logits = None;
        rapid_family::check_pages(&mut self.free, session.free_command_pages())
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
            self.e.prefill(prefix)?;
        }
        Ok(())
    }

    fn forward(&mut self, ids: &[i32], pos: usize, decode: bool) -> Result<()> {
        match (decode, ids) {
            (true, &[token]) => {
                self.e.owner.live.set_phase("decode", "Rapid Inkling 2");
                self.e.step(token, pos as u64)?;
                self.e.owner.live.step(1, 0, 0);
            }
            (false, _) if pos == 0 => {
                self.e.prefill(ids)?;
            }
            _ => return Err("Inkling 2 requires uncached prefill or a single decode row".into()),
        }
        Ok(())
    }
    fn end_sample(&self, status: &str) {
        self.e.owner.live.end_request_with(status);
    }
    fn scores(&mut self) -> Result<Vec<f32>> {
        Ok(self
            .e
            .logits_of(0)?
            .into_iter()
            .map(crate::fp8::bf16_to_f32)
            .collect())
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
        let (_, t) = plan::tile_at(rows, p.tile, ctx);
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
