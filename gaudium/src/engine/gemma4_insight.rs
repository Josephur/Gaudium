//! The Gemma 4 engine's side of the shared step taps (`engine/insight/`): the description of its
//! step tensors, and the hooks its decode loops call. A child module of `engine::gemma4`.
//!
//! The engine's taps are a layer's output rows (`L<l>_out`, BF16 `[hidden, rows]`) and a global
//! layer's query block (`L<l>_qb`, `rd_q_row` order: row `hl T + t` of batch `ch NKV + g` holds
//! query head `GQ g + hl`; the radar reads chunk 0's copy). Only the global layers attend over
//! the whole context: a sliding layer's keys are a ring of its window, so the radar reads a global
//! layer. A layer without keys of its own (`kv_source`) reads its source layer's cache, and so
//! does the radar at such a layer. Every decode loop reports its collected steps: the plain loop,
//! the enqueue-ahead loop, the chain verify of both drafters (greedy and sampled) and the batched
//! steps of the lanes.

use super::*;
use crate::engine::insight::{self as tapl, TapModel, Unit};
pub(super) use crate::engine::insight::{chain_out, Handing, Launch, Path, SlotStep, Want};
use crate::core::kv_cache::KvDtype;
use crate::verified as v;

/// The description of this engine's step tensors for a model.
pub(super) fn tap_model(d: &G4Dims) -> TapModel {
    let units = d.n_layers as u64;
    let attention: Vec<u64> = (0..d.n_layers).filter(|&l| d.is_global(l)).map(|l| l as u64).collect();
    let (nkv, dh) = d.heads(true);
    TapModel {
        family: "Gemma 4",
        unit: Unit::Layer,
        units,
        hidden: d.hid,
        hidden_stride: v::nc_bf16_row(d.hid),
        hidden_bf16: true,
        default_radar_unit: tapl::default_radar_unit(units, &attention),
        attention_units: attention,
        nkv,
        gq: d.nh / nkv.max(1),
        dh,
        query_order: tapl::QueryOrder::HeadGroupRows,
        kv_dtype: if d.kv8 { KvDtype::KvFp8 } else { KvDtype::KvBf16 },
        kv_chunk: G4_CHUNK,
        // the hidden state the final norm reads (a NaN or an infinity any layer makes reaches it)
        watchdog_unit: units.saturating_sub(1),
        hidden_name: |l| format!("L{l}_out"),
        query_name: |l| format!("L{l}_qb"),
        kcache_name: |l| format!("L{l}_kcache"),
        kstep_name: None,
    }
}

/// The name of the key cache a global layer's attention reads (its source layer's).
pub(super) fn kcache_of(d: &G4Dims, unit: u64) -> String {
    format!("L{}_kcache", d.kv_source(unit as usize))
}

/// A key-cache map in which every global layer is found under its own name
/// (`TapModel::kcache_name`), also one that reads its source layer's cache.
fn kcache_view(d: &G4Dims, kv: &BTreeMap<String, (u64, u64)>) -> BTreeMap<String, (u64, u64)> {
    let mut out = kv.clone();
    for l in (0..d.n_layers).filter(|&l| d.is_global(l)) {
        if let Some(&e) = kv.get(&kcache_of(d, l as u64)) {
            out.entry(format!("L{l}_kcache")).or_insert(e);
        }
    }
    out
}

/// Counts a decode-step launch of the single stream, before it is submitted (`Taps::launch`).
/// Without taps: the tensors' own buffers, nothing counted.
pub(super) fn launch(eng: &mut Gemma4Engine, ahead: bool, parity: usize) -> Launch {
    match eng.insight.as_mut() {
        Some(t) => t.launch(ahead, parity),
        None => Launch { n: 0, slot: 0, second: false, ahead },
    }
}

/// Counts a launch of the lanes, before it is submitted. A speculative group may queue its next
/// launch ahead at any step, so every lane launch takes its buffer from the ring of four in turn
/// (`Taps::launch_turn`, `it_turn_slot`). Without taps: the tensors' own buffers.
pub(super) fn launch_lanes(eng: &mut Gemma4Engine) -> Launch {
    match eng.insight.as_mut() {
        Some(t) => t.launch_turn(true),
        None => Launch { n: 0, slot: 0, second: false, ahead: true },
    }
}

/// The first prompt row of an image or an audio clip (`u64::MAX`: none). Its rows' keys depend
/// on the media, not on the placeholder ids, so the radar keeps no summary from there on.
fn first_media(eng: &Gemma4Engine, ids: &[i32]) -> u64 {
    let image_pads = eng.vision.as_ref().map_or([-1; 2], |v| v.spec().pads());
    let audio_pad = eng.audio.as_ref().and_then(|_| eng.spec.gemma4.as_ref()).map(|g| g.audio_token_id);
    audio::media_runs(ids, &image_pads, audio_pad).iter().map(|r| r.start as u64).min().unwrap_or(u64::MAX)
}

/// A request begins on `lane` (`Taps::begin_request`), before its prefill writes the lane's
/// caches.
pub(super) fn begin_request_on(
    eng: &mut Gemma4Engine,
    lane: usize,
    prompt_ids: &[i32],
    tap: Option<crate::nic::insight::InsightTap>,
    ask: Option<crate::steer::Ask>,
    breaker: Option<Arc<crate::circuit_breaker::Breaker>>,
) -> Result<(), String> {
    if eng.insight.is_none() {
        return Ok(());
    }
    let fm = first_media(eng, prompt_ids);
    eng.insight.as_mut().expect("taps").begin_request(lane, prompt_ids, fm, tap, ask, breaker)
}

/// The lane whose caches the engine's own buffers hold: lane 0 without lanes, else the active
/// lane. The single-stream path runs on it as it is, and a lane's prefill runs with its lane
/// active, so every single-stream hook and the prefill take their lane from here.
pub(super) fn active_lane(eng: &Gemma4Engine) -> usize {
    eng.lanes.as_ref().map_or(0, |rt| rt.active)
}

/// The prefill of the active lane (the single stream's, or a lane's, which runs the same prefill
/// with its lane active) has written the key rows `[0, rows)`.
pub(super) fn prefill_rows(eng: &Gemma4Engine, rows: u64) {
    let lane = active_lane(eng);
    if let Some(t) = eng.insight.as_ref() {
        t.prefill_rows(lane, rows);
    }
}

/// Steering armed at the boundary of a prompt of several tiles: the prefill of the active lane
/// starts again from the prompt's first row (its key rows are written anew).
pub(super) fn prefill_restart(eng: &Gemma4Engine) {
    let lane = active_lane(eng);
    if let Some(t) = eng.insight.as_ref() {
        t.prefill_restart(lane);
    }
}

/// One collected chain step of the single stream (on `active_lane`), launched as `tl`: `trows`
/// rows at `cursor`, which read `tok` and emitted `em`, of which the loop handed the first
/// `handed` over (`chain_out`: only those give readouts).
#[allow(clippy::too_many_arguments)]
pub(super) fn step(eng: &mut Gemma4Engine, path: Path, tl: Launch, trows: u64, cursor: u64, tok: i32, em: &[i32], handed: usize) -> Result<(), String> {
    if eng.insight.is_none() {
        return Ok(());
    }
    let slot = SlotStep { lane: active_lane(eng), trows, out: (handed > 0).then(|| chain_out(cursor, tok, em, handed)) };
    step_slots(eng, path, tl, &[slot])
}

/// One collected launch of the lanes on `path` (`Taps::step_slots`), `slots` in the launch's
/// slot order (slot `j`'s query block `s<j>_L<l>_qb`).
pub(super) fn step_slots(eng: &mut Gemma4Engine, path: Path, tl: Launch, slots: &[SlotStep]) -> Result<(), String> {
    let Some(t) = eng.insight.as_mut() else {
        return Ok(());
    };
    let pfx = |j: u64| if path == Path::Batched { lanes_rt::slot_pfx(j) } else { String::new() };
    t.step_slots(&eng.dev, path, tl, slots, &pfx)
}

/// Whether the taps want lane `lane`'s steps (a readout or the watchdog asked for them).
pub(super) fn reads(eng: &Gemma4Engine, lane: usize) -> bool {
    eng.insight.as_ref().is_some_and(|t| t.reads(lane))
}

/// The request of lane `lane` ends (the lane is active: its caches are the engine's).
pub(super) fn end_request_on(eng: &mut Gemma4Engine, lane: usize) -> Result<(), String> {
    if eng.insight.is_none() {
        return Ok(());
    }
    let kv = kcache_view(&eng.dims, &eng.kv_addr);
    eng.insight.as_mut().expect("taps").end_request(lane, &eng.dev, &kv)
}

/// The key caches the radar reads, one per lane (lane 0's are the engine's own at load, the
/// others' the lane sessions').
pub(super) fn radar_kcaches(d: &G4Dims, w: &Want, kv_addr: &BTreeMap<String, (u64, u64)>, lanes: Option<&lanes_rt::G4LaneRt>) -> Result<Vec<(u64, u64)>, String> {
    let Some(r) = w.radar else {
        return Ok(Vec::new());
    };
    let name = kcache_of(d, r.unit);
    (0..r.lanes as usize)
        .map(|lane| {
            let kv = match lanes {
                Some(rt) if lane != rt.active => &rt.bufs[lane].kv_addr,
                _ => kv_addr,
            };
            kv.get(&name).copied().ok_or_else(|| format!("no key cache {name} of lane {lane}"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dims(spec: &ModelSpec) -> G4Dims {
        G4Dims::from_spec(spec, 64, G4NormMode::Row).expect("dims")
    }

    #[test]
    fn the_radar_reads_a_global_layer_and_its_source_cache() {
        let d = dims(&super::super::tests::e2b());
        let m = tap_model(&d);
        m.check().expect("described");
        let u = m.default_radar_unit.expect("a global layer");
        assert!(d.is_global(u as usize));
        assert!(m.attention_units.iter().all(|&l| d.is_global(l as usize)));
        assert_eq!(m.attention_units.len(), (0..d.n_layers).filter(|&l| d.is_global(l)).count());
        assert_eq!((m.nkv, m.dh), d.heads(true));
        assert_eq!(m.gq * m.nkv, d.nh);
        // a layer without keys of its own reads its source layer's cache
        assert_eq!(kcache_of(&d, u), format!("L{}_kcache", d.kv_source(u as usize)));
        let mut kv = BTreeMap::new();
        kv.insert(kcache_of(&d, u), (4096u64, 8192u64));
        assert_eq!(kcache_view(&d, &kv).get(&format!("L{u}_kcache")), Some(&(4096, 8192)));
    }

    /// The radar's answer for each Gemma 4 model, with its real dims (layer layout, shared
    /// layers, global heads): the default layer, the cache it reads, and whether the firmware
    /// takes it.
    #[test]
    fn the_radar_answer_of_each_gemma_4_model() {
        use super::super::tests::{b12, b31, e2b, e4b};
        // (model, layers, default layer, its key cache's layer, the radar's verdict)
        let cases: [(&str, ModelSpec, usize, u64, u64, Option<&str>); 4] = [
            ("E2B", e2b(), 35, 29, 14, None),
            ("E4B", e4b(), 42, 35, 23, None),
            ("12B", b12(), 48, 35, 35, None),
            (
                "31B",
                b31(),
                60,
                47,
                47,
                Some("the firmware takes at most 8 kv heads, 1024 elements per position (in groups of four) and 16 query heads per kv head; the model has 4 x 512 and 8"),
            ),
        ];
        for (name, spec, layers, unit, source, refusal) in cases {
            let d = dims(&spec);
            assert_eq!(d.n_layers, layers, "{name}");
            // the engine's description is the one the load reads
            let m = super::super::tap_model(&spec).expect(name);
            m.check().expect(name);
            assert_eq!(m.default_radar_unit, Some(unit), "{name}: the attention layer nearest four fifths of the depth");
            assert_eq!(kcache_of(&d, unit), format!("L{source}_kcache"), "{name}");
            match (crate::engine::insight::radar_reads(&m, 0), refusal) {
                (Ok(()), None) => {}
                (Err(e), Some(why)) => assert!(e.ends_with(why), "{name}: {e}"),
                (got, want) => panic!("{name}: the radar's verdict is {got:?}, expected refusal {want:?}"),
            }
        }
    }

    /// The capture takes a tensor by the model's own name (`--tap-capture-tensors`): Gemma 4's
    /// names parse back to their layer and kind, and another family's do not name its tensors.
    #[test]
    fn the_capture_names_of_gemma_4_are_its_own() {
        use crate::nic::options::{parse_tensor, TapKind};
        for spec in [super::super::tests::e2b(), super::super::tests::b12()] {
            let m = super::super::tap_model(&spec).expect("described");
            for u in 0..m.units {
                let name = m.tensor_name(u, TapKind::Hidden);
                assert_eq!(parse_tensor(&name), Some((u, TapKind::Hidden)), "{name}");
            }
            for &u in &m.attention_units {
                let name = m.tensor_name(u, TapKind::Query);
                assert_eq!(parse_tensor(&name), Some((u, TapKind::Query)), "{name}");
            }
            // a looped block's name parses to the same unit, but is not this model's
            let u = m.attention_units[0];
            let (pu, kind) = parse_tensor(&format!("A{u}_qb")).expect("parses");
            assert_ne!(m.tensor_name(pu, kind), format!("A{u}_qb"));
        }
    }

    #[test]
    fn every_tapped_tensor_is_a_step_tensor() {
        let d = dims(&super::super::tests::e2b());
        let m = tap_model(&d);
        let g = build_step_graph(&d, 8192, 2, &[]);
        let names: Vec<String> = g.persistent_tensor_specs().into_iter().map(|s| s.0).collect();
        for &u in &m.attention_units {
            assert!(names.contains(&(m.query_name)(u)), "{}", (m.query_name)(u));
        }
        for u in 0..m.units {
            assert!(names.contains(&(m.hidden_name)(u)), "{}", (m.hidden_name)(u));
        }
    }
}
