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
pub(super) use crate::engine::insight::Want;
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
#[cfg(test)]
pub(super) fn kcache_of(d: &G4Dims, unit: u64) -> String {
    format!("L{}_kcache", d.kv_source(unit as usize))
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
