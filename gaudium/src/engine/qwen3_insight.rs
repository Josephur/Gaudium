//! The step tensors of a Qwen3-family model as the shared step taps (`engine/insight/`) describe them: a
//! layer's output rows (`L<l>_out`, BF16 `[hidden, rows]`) and a full-attention layer's query block
//! (`L<l>_qb`, `rd_q_row` order).

use super::*;
use crate::engine::insight::{self as tapl, TapModel, Unit};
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
        kstep_name: None,
    }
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
