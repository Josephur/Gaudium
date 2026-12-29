//! What Muse Glimmer Direct tells the shared taps (`engine/insight/direct`):
//! its description, which planes its layout keeps for them and where a
//! step's rows are. It names no reader: which unit is read, by which core
//! and for which feature is decided by the shared module.
use super::{
    batch::BatchLayout,
    is_full_layer,
    layout::{Formats, ModelLayout, Retain, ATTENTION_BLOCKS},
    HEAD_DIM, HIDDEN, KV_CHUNK, N_KV_HEADS, N_LAYERS, Q_DIM, ROWS,
};
use crate::{
    core::kv_cache::KvDtype,
    engine::{
        insight::{
            self as shared,
            direct::{
                decode_capture, lanes::LaneTaps,
                observer::{Model, Source},
                Blocks, DirectPlan, Lanes, TapSource, Taps, VerifiedArcs, View,
            },
            QueryOrder, TapModel, Unit,
        },
    },
};
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagSession, ResidentBuffer},
};
use std::path::Path;

pub(super) use crate::engine::insight::direct::workspace_bytes;

/// The step tensors of this engine. Sliding-window layers keep a ring of
/// keys, not the context, so only the full-attention layers (every fourth)
/// are attention units; they apply no rotary embedding, and their grouped
/// queries and chunked key caches are in the order the shared readers take.
pub(super) fn model() -> TapModel {
    let attention: Vec<u64> = (0..N_LAYERS as u64)
        .filter(|&l| is_full_layer(l as usize))
        .collect();
    let (nkv, dh) = (u64::from(N_KV_HEADS), u64::from(HEAD_DIM));
    TapModel {
        family: "Muse Glimmer",
        unit: Unit::Layer,
        units: N_LAYERS as u64,
        hidden: u64::from(HIDDEN),
        hidden_stride: 2 * u64::from(HIDDEN),
        hidden_bf16: true,
        default_radar_unit: shared::default_radar_unit(N_LAYERS as u64, &attention),
        attention_units: attention,
        nkv,
        gq: u64::from(Q_DIM) / (nkv * dh),
        dh,
        query_order: QueryOrder::HeadGroupRows,
        kv_dtype: KvDtype::KvBf16,
        kv_chunk: u64::from(KV_CHUNK),
        watchdog_unit: N_LAYERS as u64 - 1,
        hidden_name: |l| format!("L{l}_out"),
        query_name: |l| format!("L{l}_q"),
        kcache_name: |l| format!("L{l}_k"),
        kstep_name: None,
    }
}

/// The taps a one-lane load runs at `max_ctx` with the model's `probes`.
/// `profile`: whether a staged NIC profile was given to it.
pub(super) fn plan(
    max_ctx: u64,
    probes: Option<&Path>,
    profile: bool,
) -> Result<Option<DirectPlan>, String> {
    let plan = DirectPlan::select(model(), max_ctx, Lanes::ONE, probes, true)?;
    shared::direct::stock::require_profile(plan.as_ref(), profile, "--direct-nic")?;
    Ok(plan)
}

/// The taps `lanes` lanes of `max_ctx` positions run, whose largest step has `each` rows of each. `key_rows`:
/// the rows of a run of keys in a lane's caches.
pub(super) fn plan_lanes(
    max_ctx: u64,
    lanes: u64,
    each: u64,
    key_rows: u64,
    probes: Option<&Path>,
    profile: bool,
) -> Result<Option<DirectPlan>, String> {
    let model = TapModel { kv_chunk: key_rows, ..model() };
    let plan = DirectPlan::for_lanes(model, max_ctx, Lanes { count: lanes, rows: lanes * each }, probes)?;
    shared::direct::stock::require_profile(plan.as_ref(), profile, "--direct-nic")?;
    Ok(plan)
}

/// The planes the layout keeps for `plan`.
pub(super) fn retain(plan: &DirectPlan) -> Retain {
    Retain::all(plan.radar_unit().map(|unit| unit as usize))
}

pub(super) fn capture_plan(formats: Formats, lanes: u64) -> Result<Option<decode_capture::Plan>, String> {
    if crate::nic::options::get().capture_dir.is_none() {
        return Ok(None);
    }
    decode_capture::Plan::selected(&model(), lanes, !formats.fp8() && !formats.weights.is_lbf16())
}

pub(super) fn retain_for(readers: Option<&DirectPlan>, capture: Option<&decode_capture::Plan>) -> Option<Retain> {
    readers.map(retain).or_else(|| capture.map(|plan| Retain {
        query: None,
        outputs: plan.units().fold(0, |bits, layer| bits | (1 << layer)),
    }))
}

// TODO(rusty-bends-overhaul): every view is a kept plane of the step
// program of that width, or the leading chunks of one full-attention
// layer's key cache up to the served context rounded to a chunk.
pub(super) fn hidden_span(layout: &ModelLayout, unit: u64, width: u32) -> Result<Span, String> {
    let kept = match width {
        1 => layout.scratch.kept,
        ROWS => layout.block.kept,
        _ => None,
    };
    if let Some(span) = kept.and_then(|k| k.output(unit as usize)) {
        return Ok(span);
    }
    if let Some(st) = layout.steer.filter(|st| st.layer == unit as usize) {
        return match width {
            1 => Ok(st.t1_raw),
            ROWS => Ok(st.block_raw),
            _ => Err(format!("no kept output rows of layer {unit} for a {width}-row step")),
        };
    }
    Err(format!("no kept output rows of layer {unit} for a {width}-row step"))
}

pub(super) fn query_span(layout: &ModelLayout, unit: u64, width: u32) -> Result<Span, String> {
    let kept = match width {
        1 => layout.scratch.kept,
        ROWS => layout.block.kept,
        _ => None,
    };
    kept.and_then(|k| k.query(unit as usize))
        .ok_or_else(|| format!("no kept query block of layer {unit} for a {width}-row step"))
}

pub(super) fn keys_span(layout: &ModelLayout, unit: u64, max_ctx: u64) -> Result<Span, String> {
    let layer = layout
        .layers
        .get(unit as usize)
        .filter(|_| is_full_layer(unit as usize))
        .ok_or("only a full-attention layer keeps the context's keys")?;
    let bytes = max_ctx
        .checked_next_multiple_of(u64::from(KV_CHUNK))
        .and_then(|rows| rows.checked_mul(u64::from(N_KV_HEADS) * u64::from(HEAD_DIM) * 2))
        .ok_or("key cache size overflow")?;
    layer.k_cache.subspan(0, bytes).map_err(|e| e.to_string())
}

struct Rows<'a> {
    layout: &'a ModelLayout,
    hbm: ResidentBuffer,
    block: bool,
    max_ctx: u64,
}

pub(super) fn bind_host_rows(
    layout: &ModelLayout,
    hbm: ResidentBuffer,
    block: bool,
    max_ctx: u64,
    capture: Option<&decode_capture::Plan>,
    steer: Option<&crate::engine::direct_steer::SteerPlan>,
) -> Result<Option<crate::engine::insight::direct::host_rows::HostRows>, String> {
    let m = model();
    crate::engine::insight::direct::host_rows::HostRows::bind_for_consumers(
        &Rows { layout, hbm, block, max_ctx },
        1,
        m.hidden * 2,
        m.hidden_stride,
        capture,
        steer,
    )
}

pub(super) fn bind_lane_host_rows(
    layout: &BatchLayout,
    hbm: ResidentBuffer,
    max_ctx: u64,
    steer: Option<&crate::engine::direct_steer::SteerPlan>,
) -> Result<Option<crate::engine::insight::direct::host_rows::HostRows>, String> {
    let m = model();
    crate::engine::insight::direct::host_rows::HostRows::bind_for_consumers(
        &LaneRows { layout, hbm, max_ctx },
        layout.lanes as usize,
        m.hidden * 2,
        m.hidden_stride,
        None,
        steer,
    )
}

impl TapSource for Rows<'_> {
    fn widths(&self) -> Vec<u32> {
        if self.block {
            vec![1, ROWS]
        } else {
            vec![1]
        }
    }

    fn hidden(&self, unit: u64, _: usize, width: u32, _: bool) -> Result<View, String> {
        Ok((self.hbm, hidden_span(self.layout, unit, width)?))
    }

    fn query(&self, unit: u64, _: usize, width: u32, _: bool) -> Result<View, String> {
        Ok((self.hbm, query_span(self.layout, unit, width)?))
    }

    fn keys(&self, unit: u64, _: usize) -> Result<View, String> {
        Ok((self.hbm, keys_span(self.layout, unit, self.max_ctx)?))
    }

    fn attention_blocks(&self, _: u64) -> Result<[Blocks; 2], String> {
        Ok(ATTENTION_BLOCKS)
    }
}

/// The rows of several lanes, which step together: one row each, or the rows of a drafted step. A lane
/// takes that one alone too, and leaves its rows where its part of the others' lies.
struct LaneRows<'a> {
    layout: &'a BatchLayout,
    hbm: ResidentBuffer,
    max_ctx: u64,
}

impl TapSource for LaneRows<'_> {
    fn widths(&self) -> Vec<u32> {
        if self.layout.own(0).is_some() { vec![ROWS] } else { Vec::new() }
    }

    fn hidden(&self, unit: u64, lane: usize, width: u32, _: bool) -> Result<View, String> {
        let own = self.layout.own(lane).ok_or_else(|| format!("lane {lane} runs layer {unit} with the others alone"))?;
        Ok((self.hbm, hidden_span(own, unit, width)?))
    }

    fn query(&self, unit: u64, lane: usize, width: u32, _: bool) -> Result<View, String> {
        let own = self.layout.own(lane).ok_or_else(|| format!("lane {lane} runs layer {unit} with the others alone"))?;
        Ok((self.hbm, query_span(own, unit, width)?))
    }

    fn keys(&self, unit: u64, lane: usize) -> Result<View, String> {
        Ok((self.hbm, lane_keys(self.layout, unit, lane)?))
    }

    fn attention_blocks(&self, _: u64) -> Result<[Blocks; 2], String> {
        Ok(ATTENTION_BLOCKS)
    }

    fn staged_keys(&self, unit: u64) -> Result<Option<View>, String> {
        let staging = self.layout.staging();
        staging.map(|one| Ok((self.hbm, keys_span(one, unit, self.max_ctx)?))).transpose()
    }

    fn shared(&self) -> Vec<u32> {
        if self.layout.drafts() { vec![1, ROWS] } else { vec![1] }
    }

    fn hidden_of_all(&self, unit: u64, each: u32) -> Result<View, String> {
        let rows = self.layout.kept_rows(unit as usize, each);
        Ok((self.hbm, rows.ok_or_else(|| format!("no kept output rows of layer {unit}"))?))
    }

    fn query_of_all(&self, unit: u64, each: u32) -> Result<Vec<View>, String> {
        let blocks = self.layout.kept_queries(unit as usize, each).map_err(|e| e.to_string())?;
        let blocks = blocks.ok_or_else(|| format!("no kept query blocks of layer {unit}"))?;
        Ok(blocks.into_iter().map(|q| (self.hbm, q)).collect())
    }
}

/// The keys lane `lane` keeps of full-attention layer `unit`.
pub(super) fn lane_keys(layout: &BatchLayout, unit: u64, lane: usize) -> Result<Span, String> {
    let layer = usize::try_from(unit).ok().filter(|&l| l < N_LAYERS && is_full_layer(l));
    let layer = layer.ok_or("only a full-attention layer keeps the context's keys")?;
    layout.lane_cache(layer, lane as u32).map(|(k, _)| k).map_err(|e| e.to_string())
}

/// The readers of several lanes, after authenticated discovery and before the first program.
pub(super) fn bind_lanes(
    plan: DirectPlan,
    layout: &BatchLayout,
    hbm: ResidentBuffer,
    session: &mut DagSession,
    arcs: &VerifiedArcs,
    checkpoint: &std::path::Path,
) -> Result<LaneTaps, String> {
    let rows = LaneRows { layout, hbm, max_ctx: plan.max_ctx() };
    let watched = Model::dense(checkpoint, layout.precision(), N_LAYERS, plan.model().hidden_stride);
    LaneTaps::bind(plan, &rows, watched, session, arcs)
}

/// After authenticated discovery and before the first target program.
pub(super) fn bind(
    plan: DirectPlan,
    layout: &ModelLayout,
    hbm: ResidentBuffer,
    session: &mut DagSession,
    arcs: &VerifiedArcs,
    block: bool,
    checkpoint: &std::path::Path,
) -> Result<Taps, String> {
    let stride = plan.model().hidden_stride;
    let observe = if plan.observes() {
        let kept = layout.block.kept.ok_or("the layout keeps no rows for the taps")?;
        let planes = (0..N_LAYERS)
            .map(|l| kept.output(l).ok_or("missing kept layer output"))
            .collect::<Result<Vec<_>, _>>()?;
        Some(Source {
            model: Model::dense(
                checkpoint,
                layout.precision(),
                N_LAYERS,
                stride,
            ),
            allocation: hbm,
            planes,
            max_rows: ROWS,
            route_planes: None,
        })
    } else {
        None
    };
    let rows = Rows {
        layout,
        hbm,
        block,
        max_ctx: plan.max_ctx(),
    };
    Taps::bind(plan, &rows, session, arcs, observe)
}

#[cfg(test)]
mod tests {
    use super::{super::{layout::{Drafter, WeightMode}, MAX_CTX}, *};

    #[test]
    fn the_description_names_only_full_attention_layers_for_the_radar() {
        let m = model();
        m.check().unwrap();
        assert_eq!(m.attention_units, (0..13).map(|i| 4 * i + 3).collect::<Vec<u64>>());
        assert_eq!((m.nkv, m.gq, m.dh), (2, 16, 128));
        assert_eq!((m.hidden, m.hidden_stride), (6656, 13312));
        assert!(m.attention_units.contains(&m.default_radar_unit.unwrap()));
        assert_eq!(shared::calibration_unit(m.units), 48);
        DirectPlan::planned(m, 8192, true, false, false).unwrap().reads(ATTENTION_BLOCKS).unwrap();
    }

    // The kept planes come after every other span, each layer has its own, a
    // one-row step uses row 0 of the block plane, and an untapped layout is
    // unchanged.
    #[test]
    fn kept_planes_are_disjoint_and_leave_an_untapped_layout_as_it_was() {
        for fp8 in [false, true] {
            kept_planes(fp8);
        }
        let base = 0x1001_6000_8000_0000;
        let drafter = super::super::layout::Drafter::resolve(false, false, None);
        let max_ctx = super::super::MAX_CTX;
        let bf16 = ModelLayout::build_for_ctx(
            base, 256 << 30, drafter, super::super::layout::WeightMode::Bf16, None, max_ctx,
        )
        .unwrap();
        let fp8 = ModelLayout::build_for_ctx(
            base, 256 << 30, drafter, super::super::layout::WeightMode::Fp8, None, max_ctx,
        )
        .unwrap();
        let lbf16 = ModelLayout::build_for_ctx(
            base,
            256 << 30,
            drafter,
            super::super::layout::WeightMode::Lbf16,
            Some(Retain::all(Some(39))),
            max_ctx,
        )
        .unwrap();
        assert_eq!((bf16.precision(), fp8.precision(), lbf16.precision()), ("BF16", "FP8", "LBF16"));
        assert!(lbf16.block.kept.is_some());
    }

    #[test]
    fn capture_retains_just_the_named_layers_in_both_decode_programs() {
        let base = 0x1001_6000_8000_0000;
        let plain = ModelLayout::build_with(base, 256 << 30, false, false, None).unwrap();
        let retain = Retain { query: None, outputs: (1 << 4) | (1 << 26) };
        let kept = ModelLayout::build_with(base, 256 << 30, false, false, Some(retain)).unwrap();
        assert_eq!(kept.kept_bytes, 2 * 2 * u64::from(HIDDEN) * u64::from(ROWS));
        for (width, rows) in [(1, kept.scratch.kept.unwrap()), (ROWS, kept.block.kept.unwrap())] {
            for layer in 0..N_LAYERS {
                assert_eq!(rows.output(layer).is_some(), [4, 26].contains(&layer));
                assert_eq!(rows.query(layer), None);
            }
            for layer in [4, 26] {
                assert_eq!(hidden_span(&kept, layer, width).unwrap().bytes(), 2 * u64::from(HIDDEN) * u64::from(width));
            }
        }
        assert_eq!(plain.prefill.res_a, kept.prefill.res_a);
        assert_eq!(plain.layers[51].k_cache, kept.layers[51].k_cache);
        assert_eq!(plain.block.residual(2), kept.block.residual(2));
    }

    fn kept_planes(fp8: bool) {
        let base = 0x1001_6000_8000_0000;
        let plain = ModelLayout::build_with(base, 256 << 30, false, fp8, None).unwrap();
        let retain = Retain::all(Some(39));
        let kept = ModelLayout::build_with(base, 256 << 30, false, fp8, Some(retain)).unwrap();
        assert_eq!(plain.kept_bytes, 0);
        assert!(plain.scratch.kept.is_none() && plain.block.kept.is_none());
        assert_eq!(plain.layers[51].k_cache, kept.layers[51].k_cache);
        assert_eq!(plain.prefill.res_a, kept.prefill.res_a);
        assert_eq!(plain.scratch.residual(1), kept.scratch.residual(1));
        assert_eq!(plain.scratch.residual(0), kept.scratch.residual(0));
        let (t1, block) = (kept.scratch.kept.unwrap(), kept.block.kept.unwrap());
        let row = 2 * u64::from(HIDDEN);
        let mut seen: Vec<g2cf_exec::arena::Span> = Vec::new();
        for l in 0..N_LAYERS {
            let (one, rows) = (t1.output(l).unwrap(), block.output(l).unwrap());
            assert_eq!((one.bytes(), rows.bytes()), (row, row * u64::from(ROWS)));
            assert_eq!(one.address(), rows.address());
            assert!(rows.address() >= base + plain.total_bytes - 4096);
            assert!(seen.iter().all(|s| !s.overlaps(rows)));
            seen.push(rows);
            // a layer's output is the next layer's input, in both programs
            assert_eq!(kept.block.layer_io(l).2, rows);
            assert_eq!(kept.scratch.layer_io(l).2, one);
            if l + 1 < N_LAYERS {
                assert_eq!(kept.block.layer_io(l + 1).0, rows);
            }
            assert_ne!(kept.block.layer_io(l).1, rows);
        }
        assert_eq!(kept.block.final_residual(), block.output(N_LAYERS - 1).unwrap());
        // a steered layer leaves its rows before steering in its plane too, and the next one reads the others
        for sl in [0, 26, 48, N_LAYERS - 1] {
            let drafter = Drafter::resolve(false, fp8, None);
            let mode = if fp8 { WeightMode::Fp8 } else { WeightMode::Bf16 };
            let l = ModelLayout::build_for_ctx_steer(base, 256 << 30, drafter, mode, Some(retain), MAX_CTX, Some(sl)).unwrap();
            let (t1, block, st) = (l.scratch.kept.unwrap(), l.block.kept.unwrap(), l.steer.unwrap());
            for i in 0..N_LAYERS {
                assert_eq!((l.scratch.layer_io(i).2, l.block.layer_io(i).2), (t1.output(i).unwrap(), block.output(i).unwrap()));
                assert!([st.t1_out, st.block_out].iter().all(|s| !s.overlaps(block.output(i).unwrap())));
                if i > 0 {
                    let steered = sl + 1 == i;
                    assert_eq!(l.scratch.layer_io(i).0, if steered { st.t1_out } else { t1.output(i - 1).unwrap() });
                    assert_eq!(l.block.layer_io(i).0, if steered { st.block_out } else { block.output(i - 1).unwrap() });
                }
            }
            assert_eq!((st.t1_raw, st.block_raw), (t1.output(sl).unwrap(), block.output(sl).unwrap()));
        }
        for (k, bytes) in [(t1, 2 * 2 * 16 * 128), (block, 2 * 2 * 256 * 128)] {
            let q = k.query(39).unwrap();
            assert_eq!(q.bytes(), bytes);
            assert!(seen.iter().all(|s| !s.overlaps(q)) && k.query(43).is_none());
            seen.push(q);
        }
        assert_eq!(kept.block.query(39), block.query(39).unwrap());
        assert_eq!(kept.block.query(43), kept.block.q_grouped);
        assert_eq!(plain.block.query(39), plain.block.q_grouped);
        assert!(kept.kept_bytes >= 52 * row * 16 + 8192 + 131072 && kept.kept_bytes < 12 << 20);
        // a sliding-window layer has no query block a reader can take
        assert!(ModelLayout::build_with(base, 256 << 30, false, fp8, Some(Retain::all(Some(38))))
            .is_err());
    }

    // What the shared module binds: for both step widths the planes are the
    // sizes its plan expects, and the key view covers the served context in
    // whole cache chunks inside one layer's cache.
    #[test]
    fn the_planes_match_the_shared_plan_at_every_context() {
        let base = 0x1001_6000_8000_0000;
        for max_ctx in [4096u64, 32_768, 262_144, 1_048_576] {
            let plan = DirectPlan::planned(model(), max_ctx, true, true, true).unwrap();
            let (radar, probe) = (plan.radar_unit().unwrap(), plan.probe_unit().unwrap());
            assert_eq!((radar, probe), (39, 48));
            assert_eq!(retain(&plan), Retain::all(Some(39)));
            let layout =
                ModelLayout::build_with(base, 256 << 30, false, false, Some(retain(&plan))).unwrap();
            let (query_row, hidden_row) = plan.row_bytes();
            for width in [1, ROWS] {
                let (q, h) = (
                    query_span(&layout, radar, width).unwrap(),
                    hidden_span(&layout, probe, width).unwrap(),
                );
                assert_eq!(q.bytes(), query_row * u64::from(width));
                assert_eq!(h.bytes(), hidden_row * u64::from(width));
                assert!(!q.overlaps(h));
                assert!(query_span(&layout, 43, width).is_err());
            }
            assert!(hidden_span(&layout, probe, 2).is_err());
            let keys = keys_span(&layout, radar, max_ctx).unwrap();
            let chunk = u64::from(KV_CHUNK) * 2 * 128 * 2;
            assert_eq!(keys.bytes(), max_ctx.div_ceil(16384) * chunk);
            assert_eq!(keys.address(), layout.layers[39].k_cache.address());
            assert!(layout.layers[39].k_cache.contains(keys));
            plan.check_keys(&[keys]).unwrap();
            assert!(keys_span(&layout, 38, max_ctx).is_err());
            assert!(workspace_bytes(Some(&plan)).unwrap().is_multiple_of(4096));
        }
        assert_eq!(workspace_bytes(None), Ok(0));
        // The observatory alone plans only its cell-gather staging buffer.
        let only = DirectPlan::planned(model(), 4096, false, false, true).unwrap();
        assert_eq!((retain(&only), only.hbm_bytes()), (Retain::all(None), only.cells_hbm_bytes()));
        assert!(only.cells_hbm_bytes() > 0 && only.workspace_hbm_bytes() == 0);
    }
}
