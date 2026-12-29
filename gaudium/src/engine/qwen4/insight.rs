//! The description of the Qwen4-MoE step tensors the shared step taps read (`engine/insight/`).
//!
//! They are a layer's output rows (`L<l>_R_out`, BF16 `[hc * hidden, rows]`: the residual of all four
//! hyper-connection streams, 8,192 values a row on the 35B-A3B, which is the firmware's hidden limit)
//! and a full-attention layer's query block (`L<l>_qb`, `rd_q_row` order).
//!
//! The mind reader's row is the full residual width, not one stream or the stream mean: a linear
//! probe over the four streams can weigh them as it likes (one stream and the mean are two of its
//! choices), so it separates at least as well as either, at the cost of a row 8,192 values long.

use crate::engine::insight::{self as tapl, TapModel, Unit};
use crate::model_spec::ModelSpec;
use crate::verified as v;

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
}
