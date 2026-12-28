//! The Qwen4-MoE engine's side of the shared step taps (`engine/insight/`): the description of its
//! step tensors, and the hooks its decode loops call.
//!
//! The engine's taps are a layer's output rows (`L<l>_R_out`, BF16 `[hc * hidden, rows]`: the
//! residual of all four hyper-connection streams, 8,192 values a row on the 35B-A3B, which is the
//! firmware's hidden limit) and a full-attention layer's query block (`L<l>_qb`, `rd_q_row`
//! order). The decode step graphs hold both as compiler intermediates: a load that taps them
//! makes the tapped ones persistent (`GraphBuilder::expose`), and only then (see [`exposed`]).
//!
//! The mind reader's row is the full residual width, not one stream or the stream mean: a linear
//! probe over the four streams can weigh them as it likes (one stream and the mean are two of its
//! choices), so it separates at least as well as either, at the cost of a row 8,192 values long.
//!
//! Every decode loop reports its collected steps: the single stream's K=0 loop and its verify
//! loop (DFlash2, DFlash2 with the MTP gate, native MTP), and the batched launches of the lanes
//! (K=0 and speculative, with or without a launch queued ahead).

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::circuit_breaker::Breaker;
use crate::engine::insight::{self as tapl, Launch, Path, TapModel, Unit};
use crate::model_spec::ModelSpec;
use crate::nic::insight::InsightTap;
use crate::verified as v;

use super::Qwen4Engine;

/// The description of this engine's step tensors for a model.
pub fn tap_model(spec: &ModelSpec) -> TapModel {
    let attention: Vec<u64> = (0..spec.n_layers).filter(|&l| spec.is_full_attention_layer(l as usize)).collect();
    let rw = super::graphs::hc_stream_width(spec);
    TapModel {
        family: "Qwen4-MoE",
        unit: Unit::Layer,
        units: spec.n_layers,
        hidden: rw,
        hidden_stride: v::nc_bf16_row(rw),
        hidden_bf16: true,
        default_radar_unit: tapl::default_radar_unit(spec.n_layers, &attention),
        attention_units: attention,
        nkv: spec.n_kv_heads,
        gq: spec.n_heads / spec.n_kv_heads.max(1),
        dh: spec.head_dim,
        query_order: tapl::QueryOrder::HeadGroupRows,
        // the decode graphs' key caches are BF16 (`kcache`, `[dh, KV_CHUNK, nkv * chunks]`)
        kv_dtype: crate::core::kv_cache::KvDtype::KvBf16,
        kv_chunk: crate::engine::shared::kv::KV_CHUNK,
        // the residual the final norm and the head read (a NaN or an infinity any layer makes
        // reaches it)
        watchdog_unit: spec.n_layers.saturating_sub(1),
        hidden_name: |l| format!("L{l}_R_out"),
        query_name: |l| format!("L{l}_qb"),
        kcache_name: |l| format!("L{l}_kcache"),
        kstep_name: None,
    }
}

/// The names a load with taps `w` makes persistent in its step graphs: none without taps; the
/// tapped tensors, and each with the name prefix of a batched step's slot (`slot_prefixes`).
pub fn exposed(w: Option<&tapl::Want>, slot_prefixes: &[String]) -> Vec<String> {
    w.map_or_else(Vec::new, |w| tapl::exposed_names(&w.tensors, slot_prefixes))
}

/// The lane the single stream's request runs on (the active lane of a load with lanes).
pub fn stream_lane(eng: &Qwen4Engine) -> usize {
    eng.lanes.as_ref().map_or(0, |rt| rt.active)
}

/// A request begins on `lane` (`Taps::begin_request`).
pub fn begin_request(eng: &mut Qwen4Engine, lane: usize, prompt_ids: &[i32], tap: Option<InsightTap>, ask: Option<crate::steer::Ask>, breaker: Option<Arc<Breaker>>) -> Result<(), String> {
    if eng.insight.is_none() {
        return Ok(());
    }
    let fi = tapl::first_image(eng.vision.as_ref(), prompt_ids);
    eng.insight.as_mut().expect("taps").begin_request(lane, prompt_ids, fi, tap, ask, breaker)
}

/// The prefill of `lane` has written and synchronised the key rows `[0, rows)`.
pub fn prefill_rows(eng: &Qwen4Engine, lane: usize, rows: u64) {
    if let Some(t) = eng.insight.as_ref() {
        t.prefill_rows(lane, rows);
    }
}

/// Counts a launch of the single stream (`Taps::launch`): it is synchronised before the next.
pub fn launch(eng: &mut Qwen4Engine, parity: bool) -> Launch {
    tapl::launch_of(eng.insight.as_mut(), false, usize::from(parity))
}

/// Counts a launch of the lanes (`Taps::launch_turn`). A speculative group may queue its next
/// launch before it collects the one in flight, so every lane launch takes its buffer from the
/// ring of four in turn (`it_turn_slot`). Without taps: the tensors' own buffers.
pub fn launch_lanes(eng: &mut Qwen4Engine) -> Launch {
    tapl::launch_turn_of(eng.insight.as_mut(), true)
}

/// One collected chain step of the single stream on `path`, launched as `tl`: `trows` rows at
/// `cursor`, which read `tok` and emitted `em`, of which the loop handed the first `handed` over
/// (`chain_out`: only those give readouts).
#[allow(clippy::too_many_arguments)]
pub fn step(eng: &mut Qwen4Engine, path: Path, tl: Launch, trows: u64, cursor: u64, tok: i32, em: &[i32], handed: usize) -> Result<(), String> {
    if eng.insight.is_none() {
        return Ok(());
    }
    let slot = tapl::SlotStep { lane: stream_lane(eng), trows, out: (handed > 0).then(|| tapl::chain_out(cursor, tok, em, handed)) };
    let Some(t) = eng.insight.as_mut() else {
        return Ok(());
    };
    t.step_slots(&eng.dev, path, tl, &[slot], &|_| String::new())
}

/// One collected batched launch of the lanes (`Taps::step_slots`): `slots` in the launch's slot
/// order, slot `j`'s own tensors named with `prefix(j)`.
pub fn step_slots(eng: &mut Qwen4Engine, tl: Launch, slots: &[tapl::SlotStep], prefix: &dyn Fn(u64) -> String) -> Result<(), String> {
    let Some(t) = eng.insight.as_mut() else {
        return Ok(());
    };
    t.step_slots(&eng.dev, Path::Batched, tl, slots, prefix)
}

/// The request of `lane` ends; the lane is active (its caches are the engine's).
pub fn end_request(eng: &mut Qwen4Engine, lane: usize) -> Result<(), String> {
    let Some(t) = eng.insight.as_mut() else {
        return Ok(());
    };
    let kv: BTreeMap<String, (u64, u64)> = eng
        .tap_kv_bytes
        .iter()
        .filter_map(|(n, &b)| eng.addrs.kv.get(n).map(|&a| (n.clone(), (a, b))))
        .collect();
    t.end_request(lane, &eng.dev, &kv)
}

#[cfg(test)]
mod tests {
    use super::*;

    // `QueryOrder::HeadGroupRows` holds for Qwen4: the step graphs' query block
    // `qb {dh, qsa_qb_rows(gq, t), nkv}` puts query head `h` of kv head `g`, step row `r`, at
    // flat row `g * qsa_qb_rows(gq, t) + qsa_qb_row(t, 0, h, r)`, the row the radar's firmware
    // reads (`rd_q_row`), for the model's own shape and every step width the graphs build
    #[test]
    fn the_query_block_rows_are_the_radars_order() {
        use crate::core::qwen4::{qsa_qb_row, qsa_qb_rows};
        let spec = super::super::tests::spec_35b();
        let m = tap_model(&spec);
        assert_eq!(m.query_order, tapl::QueryOrder::HeadGroupRows);
        for (nkv, gq) in [(m.nkv, m.gq), (1, 1), (2, 8), (4, 3)] {
            for t in [1u64, 2, 3, 8, 16, 32] {
                let mut seen = std::collections::BTreeSet::new();
                for g in 0..nkv {
                    for h in 0..gq {
                        for r in 0..t {
                            let graph = g * qsa_qb_rows(gq, t) + qsa_qb_row(t, 0, h, r);
                            assert_eq!(graph, v::rd_q_row(g, h, r, gq, t), "nkv {nkv} gq {gq} t {t}: g {g} h {h} r {r}");
                            assert!(seen.insert(graph));
                        }
                    }
                }
                assert_eq!(seen.len() as u64, nkv * gq * t);
            }
        }
    }

    #[test]
    fn the_35b_taps_read_layer_31_and_the_full_residual() {
        let spec = super::super::tests::spec_35b();
        let m = tap_model(&spec);
        assert!(m.check().is_ok());
        assert_eq!(m.default_radar_unit, Some(31));
        assert!(spec.is_full_attention_layer(31));
        assert_eq!((m.nkv, m.gq, m.dh), (2, 8, 256));
        // four streams of 2,048: the firmware's hidden limit exactly
        assert_eq!((m.hidden, m.hidden_stride), (8192, 2 * 8192));
        assert_eq!(tapl::hidden_width(&spec), m.hidden);
        assert!(m.hidden <= crate::nic::layout::MAX_HIDDEN);
        assert_eq!(m.watchdog_unit, 39);
        assert_eq!((m.hidden_name)(39), "L39_R_out");
        assert_eq!((m.query_name)(31), "L31_qb");
        assert_eq!((m.kcache_name)(31), "L31_kcache");
    }

    fn hidden_and_query_want() -> tapl::Want {
        tapl::Want {
            tensors: vec!["L31_qb".into(), "L39_R_out".into()],
            radar: None,
            probes: None,
            calibrate: None,
            steer: None,
            watchdog: Some(39),
            capture: None,
            lanes: 1,
        }
    }

    fn persistent(g: &crate::synapse::graph::GraphBuilder) -> Vec<String> {
        g.persistent_tensor_specs().into_iter().map(|s| s.0).collect()
    }

    /// With taps, the decode step holds the tapped tensors as persistent buffers the plan sizes
    /// (and only the step: no prefill graph changes); without, the step is main's.
    #[test]
    fn a_tapped_load_exposes_the_step_tensors_and_plans_their_buffers() {
        use super::super::{validated_ple_layers, Q4LoadGraphs, Q4LoadMode};
        let spec = super::super::tests::spec_35b();
        let ple_layers = validated_ple_layers(&spec).unwrap();
        let m = tap_model(&spec);
        let want = hidden_and_query_want();
        let kv = crate::engine::shared::kv::KV_CHUNK;
        let build = |tapped: &[String]| {
            Q4LoadGraphs::build(
                &spec,
                &ple_layers,
                Some((&ple_layers[..], 2048)),
                64,
                kv,
                1,
                true,
                false,
                false,
                false,
                false,
                Q4LoadMode::Plain,
                &[],
                tapped,
            )
            .unwrap()
        };
        let plain = build(&[]);
        let tapped = build(&exposed(Some(&want), &[]));
        assert_ne!(plain.step_g.fingerprint("d"), tapped.step_g.fingerprint("d"));
        for t in &want.tensors {
            assert!(!persistent(&plain.step_g).contains(t), "{t} persistent without taps");
            assert!(persistent(&tapped.step_g).contains(t), "{t} not exposed");
            assert!(!plain.plan.scratch.contains_key(t));
        }
        for (a, b) in plain.tile_g.graphs().zip(tapped.tile_g.graphs()) {
            assert_eq!(a.fingerprint("d"), b.fingerprint("d"), "a prefill graph changed with taps");
        }
        assert_eq!(plain.head_g.fingerprint("d"), tapped.head_g.fingerprint("d"));
        let mut plan = tapped.plan;
        let lens = tapl::plan(&want, &m, &mut plan.scratch, true).unwrap();
        // one row of the full residual: 8,192 BF16 values
        assert_eq!(lens["L39_R_out"], 2 * 8192);
        // the query block of one row: 8 query heads of 256 values per kv head, 2 kv heads
        assert_eq!(lens["L31_qb"], 2 * 256 * 8 * 2);
        for t in &want.tensors {
            for slot in 1..tapl::tap_slots() {
                assert!(plan.scratch.contains_key(&tapl::alt_name(t, slot)));
            }
        }
        // the plan refuses a scratch name the step does not have
        let mut no = plain.plan.scratch.clone();
        assert!(tapl::plan(&want, &m, &mut no, true).is_err());
    }

    /// The batched steps of the lanes expose every slot's query block and the shared hidden rows.
    #[test]
    fn a_tapped_batched_step_exposes_every_slots_tensors() {
        use super::super::lanes::{tap_prefixes, Q4LaneFamily, Q4StepKind};
        let spec = super::super::tests::spec_35b();
        let want = hidden_and_query_want();
        let mut fam = Q4LaneFamily { fp8: false, fp8_moe: false, lm_head: crate::engine::lm_head::LmHeadPrecision::Bf16, gdn_fast: true, replay: false, mme_wave: false, ks: Vec::new(), draft: None, tapped: Vec::new() };
        let key = (Q4StepKind::K0 { b: 2, sampled: false }, 1);
        let kv = crate::engine::shared::kv::KV_CHUNK;
        let plain = fam.graph(&spec, kv, &key, &[]);
        fam.tapped = exposed(Some(&want), &tap_prefixes(2));
        let tapped = fam.graph(&spec, kv, &key, &[]);
        assert_ne!(plain.fingerprint("d"), tapped.fingerprint("d"));
        let names = persistent(&tapped);
        for t in ["s0_L31_qb", "s1_L31_qb", "L39_R_out"] {
            assert!(names.contains(&t.to_string()), "{t} not exposed");
            assert!(!persistent(&plain).contains(&t.to_string()));
        }
    }

    #[test]
    fn nothing_is_exposed_without_taps() {
        assert!(exposed(None, &["s0_".into()]).is_empty());
    }
}
