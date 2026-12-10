//! The Qwen3 engine's side of the shared step taps (`engine/insight/`): the description of its
//! step tensors, and the hooks its decode loops call. A child module of `engine::qwen3`.
//!
//! The engine's taps are a layer's output rows (`L<l>_out`, BF16 `[hidden, rows]`) and a
//! full-attention layer's query block (`L<l>_qb`, `rd_q_row` order). Every decode loop reports
//! its collected steps: the non-speculative loops (host-sampled, on the card's sampler, and the
//! enqueue-ahead loop), the chain verify loop of every drafter, the tree loops and the batched
//! loops of several lanes; a step a loop cannot give a readout for says why on the request's
//! tap.

use super::*;
use crate::engine::insight::{self as tapl, TapModel, Unit};
pub(super) use crate::engine::insight::{bind, bind_slot, place, CoreRead, Launch, Path, SlotOut, SlotStep, Want};
use crate::verified as v;

/// The description of this engine's step tensors for a model.
pub(super) fn tap_model(spec: &ModelSpec, kv_dtype: crate::core::kv_cache::KvDtype) -> TapModel {
    let attention: Vec<u64> = (0..spec.n_layers).filter(|&l| spec.is_full_attention_layer(l as usize)).collect();
    TapModel {
        family: "Qwen3",
        unit: Unit::Layer,
        units: spec.n_layers,
        hidden: spec.hidden,
        hidden_stride: v::nc_bf16_row(spec.hidden),
        hidden_bf16: true,
        default_radar_unit: tapl::default_radar_unit(spec.n_layers, &attention),
        attention_units: attention,
        nkv: spec.n_kv_heads,
        gq: spec.n_heads / spec.n_kv_heads.max(1),
        dh: spec.head_dim,
        query_order: tapl::QueryOrder::HeadGroupRows,
        kv_dtype,
        kv_chunk: KV_CHUNK,
        // the hidden state the head reads (a NaN or an infinity any layer makes reaches it)
        watchdog_unit: spec.n_layers.saturating_sub(1),
        hidden_name: |l| format!("L{l}_out"),
        query_name: |l| format!("L{l}_qb"),
        kcache_name: |l| format!("L{l}_kcache"),
    }
}

/// Counts a decode-step launch, before it is submitted (`Taps::launch`). Without taps: the first
/// pair, nothing counted.
pub(super) fn launch(eng: &mut Qwen3Engine, ahead: bool, parity: usize) -> Launch {
    match eng.insight.as_mut() {
        Some(t) => t.launch(ahead, parity),
        None => Launch { n: 0, slot: parity as u64 & 1, second: false, ahead },
    }
}

/// Counts a launch of the lanes (a batched step, or a lane's single-row step), before it is
/// submitted. A lane's launches interleave with the other lanes' and a speculative group may
/// queue its next launch ahead at any step, so every lane launch takes its buffer from the ring
/// of four in turn (`Taps::launch_turn`, `it_turn_slot`): no four launches in a row write one.
/// Without taps: the tensors' own buffers, nothing counted.
pub(super) fn launch_lanes(eng: &mut Qwen3Engine) -> Launch {
    match eng.insight.as_mut() {
        Some(t) => t.launch_turn(true),
        None => Launch { n: 0, slot: 0, second: false, ahead: true },
    }
}

/// One collected launch of the lanes on `path` (`Taps::step_slots`): `slots` in the launch's
/// slot order, slot `j`'s own tensors named with `prefix(j)`.
pub(super) fn step_slots(eng: &mut Qwen3Engine, path: Path, tl: Launch, slots: &[tapl::SlotStep], prefix: &dyn Fn(u64) -> String) -> Result<(), String> {
    let Some(t) = eng.insight.as_mut() else {
        return Ok(());
    };
    t.step_slots(&eng.dev, path, tl, slots, prefix)
}

/// Whether the taps want lane `lane`'s steps (a readout or the watchdog asked for them).
pub(super) fn reads(eng: &Qwen3Engine, lane: usize) -> bool {
    eng.insight.as_ref().is_some_and(|t| t.reads(lane))
}

/// The request of lane `lane` ends (the lane is active: its caches are the engine's).
pub(super) fn end_request_on(eng: &mut Qwen3Engine, lane: usize) -> Result<(), String> {
    let Some(t) = eng.insight.as_mut() else {
        return Ok(());
    };
    t.end_request(lane, &eng.dev, &eng.kv_addr)
}

/// A launch that writes tapped tensors without being reported (`Taps::stray`).
pub(super) fn stray(eng: &mut Qwen3Engine) {
    if let Some(t) = eng.insight.as_mut() {
        t.stray();
    }
}

fn first_image(eng: &Qwen3Engine, ids: &[i32]) -> u64 {
    let Some(vt) = eng.vision.as_ref() else {
        return u64::MAX;
    };
    let (img, vid) = (vt.spec().image_token_id, vt.spec().video_token_id);
    ids.iter().position(|&t| t == img || t == vid).map_or(u64::MAX, |p| p as u64)
}

/// A request begins on `lane` (`Taps::begin_request`).
pub(super) fn begin_request_on(eng: &mut Qwen3Engine, lane: usize, prompt_ids: &[i32], tap: Option<crate::nic::insight::InsightTap>, breaker: Option<Arc<crate::circuit_breaker::Breaker>>) -> Result<(), String> {
    if eng.insight.is_none() {
        return Ok(());
    }
    let fi = first_image(eng, prompt_ids);
    eng.insight.as_mut().expect("taps").begin_request(lane, prompt_ids, fi, tap, breaker)
}

/// The single stream's request begins.
pub(super) fn begin_request(eng: &mut Qwen3Engine, prompt_ids: &[i32], params: &Qwen3GenParams) -> Result<(), String> {
    let breaker = eng.breaker.clone();
    begin_request_on(eng, 0, prompt_ids, params.insight.clone(), breaker)
}

/// The prefill of the active lane (the single stream's, or a lane's, which runs the same
/// prefill with its lane active) has written the key rows `[0, rows)`.
pub(super) fn prefill_rows(eng: &mut Qwen3Engine, rows: u64) {
    let lane = lanes_rt::active_lane(eng);
    if let Some(t) = eng.insight.as_ref() {
        t.prefill_rows(lane, rows);
    }
}

/// One collected decode step of the single stream, launched as `tl`: `trows` rows per query
/// head at `cursor`; `rows` the accepted ones in token order (row `i` of `rows` read token
/// `toks_in[i]` and gave `toks_out[i]`), of which `final_rows` hold final keys
/// (`it_final_rows`).
#[allow(clippy::too_many_arguments)]
pub(super) fn step(
    eng: &mut Qwen3Engine,
    path: Path,
    tl: Launch,
    trows: u64,
    rows: &[u32],
    cursor: u64,
    final_rows: u64,
    toks_in: &[i32],
    toks_out: &[i32],
    top1: &[f32],
) -> Result<(), String> {
    let Some(t) = eng.insight.as_mut() else {
        return Ok(());
    };
    let part = tapl::LaneStep { lane: 0, prefix: "", row0: 0, trows, rows, cursor, valid: cursor + final_rows, toks_in, toks_out, top1 };
    t.step(&eng.dev, path, tl, &[part])
}

/// The rows of a tree step from its root to row `a`, root first.
pub(super) fn tree_path(shape: &crate::tree::TreeShape, a: usize) -> Vec<usize> {
    let mut path = vec![a];
    let mut n = a;
    while let Some(p) = shape.nodes.get(n).map(|x| x.parent).filter(|&p| p >= 0) {
        n = p as usize;
        path.push(n);
        if path.len() > shape.nodes.len() {
            break;
        }
    }
    path.reverse();
    path
}

/// Of a step's accepted rows (`rows[i]` = the row of the token at position `cursor + i`), how
/// many hold final keys once the step is collected (`it_final_rows`): the ones up to the first
/// row that does not lie at its own position (a tree slot, which the next step moves).
pub(super) fn final_rows(rows: &[u32]) -> u64 {
    let in_place = rows.iter().enumerate().take_while(|&(i, &r)| r as usize == i).count() as u64;
    v::it_final_rows(rows.len() as u64, in_place)
}

/// The rows `0..n` (a chain's accepted rows).
pub(super) fn first_rows(n: usize) -> Vec<u32> {
    (0..n as u32).collect()
}

/// The single stream's request ends (`prompt_len` positions of prompt).
pub(super) fn end_request_of(eng: &mut Qwen3Engine, _prompt_len: usize) -> Result<(), String> {
    let Some(t) = eng.insight.as_mut() else {
        return Ok(());
    };
    t.end_request(0, &eng.dev, &eng.kv_addr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_27b_taps_read_layer_51_by_default() {
        let spec = ModelSpec::from_config_json(crate::vision::test_util::QWEN38_27B_CONFIG).unwrap();
        let m = tap_model(&spec, crate::core::kv_cache::KvDtype::KvFp8);
        assert!(m.check().is_ok());
        assert_eq!(m.default_radar_unit, Some(51));
        assert!(spec.is_full_attention_layer(51));
        assert_eq!((m.nkv, m.gq, m.dh, m.hidden_stride), (4, 6, 256, 2 * 5120));
    }
}
