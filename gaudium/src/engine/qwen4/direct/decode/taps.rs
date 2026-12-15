//! The token schedule keeps its single-assignment activations intact
//! through each drain. Other schedules recycle them before the head.
use super::*;
use crate::engine::insight::direct::{DirectStep, DirectTaps, TapNames, View};
use crate::engine::insight::direct::observer::{Model as Observed, Observer, Source};
use g2cf_exec::arena::Span;

pub(super) struct Taps {
    active: DirectTaps,
    query: Option<View>,
    hidden: Option<View>,
}

struct Rows {
    query: Option<Span>,
    hidden: Option<Span>,
    kcache: Option<Span>,
}

// TODO(rusty-bends-overhaul): Both parities expose the same retained
// physical plane. Never interpret a recycled SRAM slot as an activation.
fn resolve(plan: &DecodePlan, hbm: Span, names: &TapNames) -> Result<Rows> {
    let bound = plan.bind_storage(hbm)?;
    let get = |name: &str| -> Result<Span> {
        let span = bound.tensor(name, false)?;
        if bound.tensor(name, true)? != span {
            return Err(format!("Direct NIC tensor changes with parity: {name}").into());
        }
        Ok(span)
    };
    let plane = |name: &str| -> Result<Span> {
        let row = plan
            .activations
            .get(name)
            .ok_or("missing Direct NIC activation")?;
        if row.first != 0 || row.last != super::super::resident::GROUPS {
            return Err(format!("Direct NIC tensor is not retained: {name}").into());
        }
        get(name)
    };
    Ok(Rows {
        query: names.query.as_deref().map(plane).transpose()?,
        hidden: names.hidden.as_deref().map(plane).transpose()?,
        kcache: names.kcache.as_deref().map(get).transpose()?,
    })
}

impl Taps {
    pub(super) fn bind(
        plan: DirectPlan,
        model: &Model<'_>,
        session: &mut DagSession,
        verified: &VerifiedArcs,
    ) -> Result<Self> {
        if !model.programs.token() {
            return Err("Direct NIC taps require the token schedule".into());
        }
        let rows = resolve(model.plan, model.hbm.span(), plan.names())?;
        let view = |span: Span| -> Result<View> {
            let buffer = if model.sram.span().contains(span) {
                model.sram
            } else if model.hbm.span().contains(span) {
                model.hbm
            } else {
                return Err("unowned Direct NIC view".into());
            };
            Ok((buffer, span))
        };
        let keys = rows.kcache.map(view).transpose()?;
        let query = rows.query.map(view).transpose()?;
        let hidden = rows.hidden.map(view).transpose()?;
        model.lease.verify()?;
        let source = model.programs.observer.as_ref().map(|(allocation, planes)| Source {
            model: Observed::Routed,
            allocation: *allocation,
            planes: planes.clone(),
            max_rows: 1,
        });
        let active = plan.bind(session, verified, keys.as_slice(), source)?;
        Ok(Self {
            active,
            query,
            hidden,
        })
    }

    pub(super) fn observer(&mut self) -> Option<&mut Observer> {
        self.active.observer.as_mut()
    }

    pub(super) fn begin(&mut self, request: &Request) -> Result<()> {
        if let Some(observer) = self.observer() {
            observer.begin(request.prompt.len());
        }
        self.active
            .begin_request(0, request.params.insight.clone())?;
        Ok(())
    }

    pub(super) fn step(&mut self, session: &mut DagSession, valid: u64) -> Result<()> {
        self.active.step(
            session,
            DirectStep {
                lane: 0,
                valid,
                trows: 1,
                rows: &[0],
                query: self.query,
                hidden: self.hidden,
            },
        )?;
        Ok(())
    }

    pub(super) fn close(self) -> Result<()> {
        self.active.close()?;
        Ok(())
    }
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
        let (plan, _) = DecodePlan::token(&spec).unwrap();
        for l in 0..model.units {
            let att = model.attention_units.contains(&l);
            let names = TapNames {
                query: att.then(|| (model.query_name)(l)),
                kcache: att.then(|| (model.kcache_name)(l)),
                hidden: Some((model.hidden_name)(l)),
            };
            let rows = resolve(&plan, hbm(&plan), &names).unwrap();
            assert_eq!(rows.hidden.unwrap().bytes(), model.hidden_stride);
            if att {
                assert_eq!(
                    rows.query.unwrap().bytes(),
                    model.nkv * model.gq * model.dh * 2
                );
                assert_eq!(
                    rows.kcache.unwrap().bytes(),
                    model.kv_chunk * model.nkv * model.dh * 2
                );
                assert!(!rows.query.unwrap().overlaps(rows.hidden.unwrap()));
            }
        }
    }

    #[test]
    fn reject_recycled_rows_and_count_nic_memory_once() {
        let spec = spec_35b();
        let (plan, _) = DecodePlan::resident(&spec).unwrap();
        let names = TapNames {
            query: Some("L3_qb".into()),
            kcache: Some("L3_kcache".into()),
            hidden: None,
        };
        assert!(resolve(&plan, hbm(&plan), &names).is_err());
        let cache = cache::Layout::new(&plan, 0).unwrap();
        let bytes = 4 << 20;
        let config = allocation(&plan, cache, bytes).unwrap();
        assert!(config.hbm_bytes >= plan.storage.bytes() + cache.total + bytes);
        let report = memory_plan(&plan, config, cache, bytes).unwrap();
        assert_eq!(
            report.totals().into_iter().sum::<u64>(),
            config.hbm_bytes + config.shared_bytes + SETUP + H6_BYTES + COMPACT
        );
        assert!(memory_plan(&plan, config, cache, config.hbm_bytes).is_err());
    }
}
