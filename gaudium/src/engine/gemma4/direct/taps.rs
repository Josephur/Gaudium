//! What Gemma 4 Direct tells the shared taps (`engine/insight/direct`): the family's description
//! at this layout's strides, and where a step's rows are. A step keeps every layer's output row
//! and every global layer's query block until the next one ([`super::plan::Acts`]), so the taps
//! add nothing to a program.
use super::plan::{Layout, CHUNK};
use crate::engine::gemma4::ins_rt::tap_model;
use crate::engine::gemma4::G4Dims;
use crate::engine::insight::direct::observer::{Model, Source};
use crate::engine::insight::direct::link::MAX_GROUP;
use crate::engine::insight::direct::{stock, DirectPlan, TapSource, Taps, VerifiedArcs, View};
use crate::engine::insight::TapModel;
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagSession, ResidentBuffer},
};
use std::path::Path;

/// The family's step tensors as this layout holds them: rows at the padded width.
fn model(d: &G4Dims) -> TapModel {
    TapModel { hidden_stride: super::plan::padded_hidden(d) * 2, kv_chunk: u64::from(CHUNK), ..tap_model(d) }
}

/// The taps a load of `ctx` positions and steps of up to `rows` rows runs with the model's
/// `probes`. `profile`: whether a staged NIC profile was given to it.
pub(super) fn plan(d: &G4Dims, ctx: u32, rows: u32, probes: Option<&Path>, profile: bool) -> Result<Option<DirectPlan>, String> {
    let plan = DirectPlan::new(model(d), u64::from(ctx), 1, probes)?;
    stock::require_profile(plan.is_some(), profile)?;
    if plan.is_some() && rows as usize > MAX_GROUP {
        return Err(format!("Gemma 4 Direct reads its step taps for up to {} drafts a step, not {}", MAX_GROUP - 1, rows - 1));
    }
    Ok(plan)
}

/// HBM the readers of `plan` allocate beside the layout, in whole pages.
pub(super) fn workspace_bytes(plan: Option<&DirectPlan>) -> Result<u64, String> {
    let bytes = plan.map_or(0, DirectPlan::hbm_bytes).checked_next_multiple_of(4096);
    bytes.ok_or_else(|| "Direct tap workspace overflow".into())
}

struct Rows<'a> {
    l: &'a Layout,
    hbm: ResidentBuffer,
    /// The rows a step may run.
    widths: &'a [u32],
}

/// The output rows of layer `unit` after a step of `rows` rows.
fn hidden(l: &Layout, unit: u64, rows: u32) -> Result<Span, String> {
    let a = l.step.get(unit as usize).ok_or_else(|| format!("no layer {unit}"))?;
    leading(a.x[1], l, rows)
}

/// What a step of `rows` rows writes of a buffer sized for the widest one.
fn leading(all: Span, l: &Layout, rows: u32) -> Result<Span, String> {
    all.subspan(0, all.bytes() / u64::from(l.rows) * u64::from(rows)).map_err(|e| format!("{rows} rows of a step: {e}"))
}

/// The query block of a step of `rows` rows and the whole key cache of global layer `unit`.
// TODO(rusty-bends-overhaul): a radar unit is a global layer, whose step query block no other
// layer writes and whose keys are the load's positions in chunks of 4,096.
fn attention(l: &Layout, unit: u64, rows: u32) -> Result<(Span, Span), String> {
    let layer = unit as usize;
    if layer >= l.d.n_layers || !l.d.is_global(layer) {
        return Err(format!("layer {unit} keeps no keys of the whole context"));
    }
    let kv = l.kv[l.d.kv_source(layer)].ok_or("a global layer without a cache")?;
    Ok((leading(l.step[layer].gqb, l, rows)?, kv.k))
}

impl TapSource for Rows<'_> {
    fn widths(&self) -> Vec<u32> {
        self.widths.to_vec()
    }

    fn hidden(&self, unit: u64, _: usize, rows: u32, _: bool) -> Result<View, String> {
        Ok((self.hbm, hidden(self.l, unit, rows)?))
    }

    fn query(&self, unit: u64, _: usize, rows: u32, _: bool) -> Result<View, String> {
        Ok((self.hbm, attention(self.l, unit, rows)?.0))
    }

    fn keys(&self, unit: u64, _: usize) -> Result<View, String> {
        Ok((self.hbm, attention(self.l, unit, self.l.rows)?.1))
    }
}

/// Binds the readers, after authenticated discovery and before the first model program. `checkpoint`:
/// its directory, which names the model in the observatory; `widths`: the rows a step may run.
pub(super) fn bind(plan: DirectPlan, l: &Layout, widths: &[u32], hbm: ResidentBuffer, checkpoint: &std::path::Path, session: &mut DagSession, arcs: &VerifiedArcs) -> Result<Taps, String> {
    let stride = plan.model().hidden_stride;
    let observe = plan.observes().then(|| Source {
        model: Model::dense(checkpoint, "BF16", l.d.n_layers, stride),
        allocation: hbm,
        planes: l.step.iter().map(|a| a.x[1]).collect(),
        max_rows: l.rows,
    });
    Taps::bind(plan, &Rows { l, hbm, widths }, session, arcs, observe)
}

#[cfg(test)]
mod tests {
    use super::super::plan::{dims, Extra, STEP_ROWS};
    use super::*;
    use crate::engine::gemma4::tests::{b12, b31};

    #[test]
    fn the_kept_rows_match_the_shared_plan_and_overlap_nothing() {
        // The radar's firmware takes 1,024 key elements a position: 31B's global layers have 2,048.
        for (spec, radar) in [(b12(), true), (b31(), false)] {
            let d = dims(&spec).unwrap();
            assert_eq!(DirectPlan::planned(model(&d), 4096, true, false, false).is_ok(), radar);
            for ctx in [4096u32, 131_072, 262_144] {
                let plan = DirectPlan::planned(model(&d), u64::from(ctx), radar, true, true).unwrap();
                let l = Layout::plan(&d, ctx, &Extra::default()).unwrap();
                let (query_row, hidden_row) = plan.row_bytes();
                assert_eq!(hidden(&l, plan.probe_unit().unwrap(), STEP_ROWS).unwrap().bytes(), hidden_row);
                if let Some(unit) = plan.radar_unit() {
                    let (q, keys) = attention(&l, unit, STEP_ROWS).unwrap();
                    assert_eq!(q.bytes(), query_row);
                    plan.check_keys(&[keys]).unwrap();
                    assert!(attention(&l, unit - 1, STEP_ROWS).is_err());
                }
                // each layer reads the row the one before it left
                assert!(l.step.windows(2).all(|w| w[0].x[1] == w[1].x[0]));
            }
        }
    }
}
