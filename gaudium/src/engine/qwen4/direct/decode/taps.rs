//! Where the radar and mind reader find the rows of a one-row step.
//!
//! The token schedule keeps its single-assignment activations intact
//! through each drain. Other schedules recycle them before the head.
use super::*;
use crate::engine::insight::direct::observer::{Model as Observed, Source};
use crate::engine::insight::direct::{Blocks, TapSource, Taps, View, decode_capture};
use crate::engine::insight::TapModel;
use g2cf_exec::arena::Span;

// TODO(rusty-bends-overhaul): Both parities expose the same physical
// tensor. Never interpret a recycled SRAM slot as an activation.
fn stable(plan: &DecodePlan, hbm: Span, name: &str) -> Result<Span> {
    let bound = plan.bind_storage(hbm)?;
    let span = bound.tensor(name, false)?;
    if bound.tensor(name, true)? != span {
        return Err(format!("Direct NIC tensor changes with parity: {name}").into());
    }
    Ok(span)
}

/// A plane the schedule keeps from its producer through the head.
fn retained(plan: &DecodePlan, hbm: Span, name: &str) -> Result<Span> {
    let row = plan
        .activations
        .get(name)
        .ok_or("missing Direct NIC activation")?;
    if row.first != 0 || row.last != super::super::resident::GROUPS {
        return Err(format!("Direct NIC tensor is not retained: {name}").into());
    }
    stable(plan, hbm, name)
}

/// Where the token schedule keeps a step's rows.
struct Rows<'a, 'b> {
    owner: &'a Model<'b>,
    model: &'a TapModel,
}

impl Rows<'_, '_> {
    fn view(&self, span: Result<Span>) -> std::result::Result<View, String> {
        let span = span.map_err(|e| e.to_string())?;
        let buffer = if self.owner.sram.span().contains(span) {
            self.owner.sram
        } else if self.owner.hbm.span().contains(span) {
            self.owner.hbm
        } else {
            return Err("unowned Direct NIC view".into());
        };
        Ok((buffer, span))
    }
    fn hbm(&self) -> Span {
        self.owner.hbm.span()
    }
}

impl TapSource for Rows<'_, '_> {
    fn widths(&self) -> Vec<u32> {
        vec![1]
    }
    fn hidden(&self, unit: u64, _: usize, _: u32, _: bool) -> std::result::Result<View, String> {
        self.view(retained(self.owner.plan, self.hbm(), &(self.model.hidden_name)(unit)))
    }
    fn query(&self, unit: u64, _: usize, _: u32, _: bool) -> std::result::Result<View, String> {
        self.view(retained(self.owner.plan, self.hbm(), &(self.model.query_name)(unit)))
    }
    fn keys(&self, unit: u64, _: usize) -> std::result::Result<View, String> {
        self.view(stable(self.owner.plan, self.hbm(), &(self.model.kcache_name)(unit)))
    }
    fn attention_blocks(&self, unit: u64) -> std::result::Result<[Blocks; 2], String> {
        self.owner.plan.attention_blocks(unit)
    }
}

pub(super) fn bind(
    plan: DirectPlan,
    model: &Model<'_>,
    session: &mut DagSession,
    verified: &VerifiedArcs,
    checkpoint: &std::path::Path,
) -> Result<Taps> {
    if !model.programs.token() {
        return Err("Direct NIC taps require the token schedule".into());
    }
    let described = plan.model().clone();
    model.lease.verify()?;
    let source = model.programs.observer.as_ref().map(|(allocation, planes)| Source {
        model: Observed::routed(checkpoint, "BF16", planes.len()),
        allocation: *allocation,
        planes: planes.clone(),
        max_rows: 1,
        route_planes: None,
    });
    let rows = Rows {
        owner: model,
        model: &described,
    };
    Ok(Taps::bind(plan, &rows, session, verified, source)?)
}

pub(super) fn bind_capture(plan: decode_capture::Plan, owner: &Model<'_>) -> Result<decode_capture::Capture> {
    if !owner.programs.token() {
        return Err("Qwen4 capture needs the token schedule's retained rows".into());
    }
    let model = super::super::super::insight::tap_model(owner.spec);
    Ok(plan.bind(&Rows { owner, model: &model })?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::qwen4::{insight::tap_model, tests::spec_35b};
    use g2cf_exec::arena::Arena;

    fn hbm(plan: &DecodePlan) -> Span {
        Arena::hbm(0x1001_6000_0000_0000, plan.storage.bytes())
            .unwrap()
            .backing()
    }

    #[test]
    fn token_graph_retains_every_named_tap_through_the_head() {
        let spec = spec_35b();
        let model = tap_model(&spec);
        let read = DirectPlan::planned(model.clone(), 4096, true, false, false).unwrap();
        let (plan, _) = DecodePlan::token(&spec).unwrap();
        for l in 0..model.units {
            let att = model.attention_units.contains(&l);
            let hidden = retained(&plan, hbm(&plan), &(model.hidden_name)(l)).unwrap();
            assert_eq!(hidden.bytes(), model.hidden_stride);
            if att {
                let query = retained(&plan, hbm(&plan), &(model.query_name)(l)).unwrap();
                let keys = stable(&plan, hbm(&plan), &(model.kcache_name)(l)).unwrap();
                assert_eq!(query.bytes(), model.nkv * model.gq * model.dh * 2);
                assert_eq!(keys.bytes(), model.kv_chunk * model.nkv * model.dh * 2);
                read.reads(plan.attention_blocks(l).unwrap()).unwrap();
                assert!(!query.overlaps(hidden));
            }
        }
    }

    #[test]
    fn reject_recycled_rows_and_count_nic_memory_once() {
        let spec = spec_35b();
        let (plan, _) = DecodePlan::resident(&spec).unwrap();
        assert!(retained(&plan, hbm(&plan), "L3_qb").is_err());
        let cache = cache::Layout::new(&plan, 0).unwrap();
        let bytes = 4 << 20;
        let config = allocation(&plan, cache, bytes, 0).unwrap();
        assert!(config.hbm_bytes >= plan.storage.bytes() + cache.total + bytes);
        let report = memory_plan(&plan, config, cache, bytes, 0).unwrap();
        assert_eq!(
            report.totals().into_iter().sum::<u64>(),
            session_size::bytes(&reserved(config).unwrap())
        );
        assert!(memory_plan(&plan, config, cache, config.hbm_bytes, 0).is_err());
    }
}
