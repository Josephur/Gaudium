//! The Inkling 2 side of the shared step taps (`engine/insight/`): the description of its step tensors.
//! A child module of `engine::inkling2`.
//!
//! The unit of a readout is an application of the looped trunk (`Unit::Application`): the
//! Mini's 24 layers run as 48 applications, and each application has its own step tensors. The
//! taps are an application's output rows (`A<a>_out`, BF16 `[hidden, rows]`) and a global
//! application's query block (`A<a>_qb`). The query block holds a copy of the query rows for
//! every cache chunk it reads; the qprep kernel writes row `hl * T + t` of batch `ch * NKV + g`
//! with query head `GQ * g + hl` (`kernels/tpc/ik_qprep_gaudi2.c`), so the first chunk's copy,
//! from the buffer's start, is in the `rd_q_row` order the radar's firmware reads. The key cache
//! `A<a>_kcache` is chunk-major with batch `ch * NKV + g`, as `kv_batch_off` reads it.
//!
//! What the radar's score means on this model: the radar sums the query rows of a step and the
//! keys of a chunk, and ranks the chunks by the product (`nic::twin`). On Inkling 2 that is the
//! content term `q . k` of the pre-softmax score. The query has its length scale `tau(position)`
//! applied (one positive factor per row, common to every key, so no chunk's rank changes), and
//! the keys are the cache's keys after the short convolution (the keys attention reads). The
//! score leaves out the relative-position bias (which only reaches the last `rel_extent`
//! positions) and the softmax sink (one logit common to every key). There is no rotary embedding
//! to rotate keys and queries apart, so the content term is the whole score past the bias's
//! reach. With FP8 K / V the cache's codes are E4M3 of `k * k_mul` and the query's of
//! `q * q_mul_g`: both multipliers are powers of two common to every head
//! (`fp8::kv8_multipliers`), so the radar's code table (`selftest::fp8_lut`) and one product
//! exponent per head give every chunk the same scale.

use super::*;
use crate::core::kv_cache::KvDtype;
use crate::engine::insight::{self as tapl, TapModel, Unit};
use crate::verified as v;

/// The description of this engine's step tensors for a configuration.
pub(super) fn tap_model(d: &IkDims) -> TapModel {
    let attention: Vec<u64> = d.run_apps().iter().filter(|a| !a.sliding).map(|a| a.index as u64).collect();
    let units = d.n_apps as u64;
    TapModel {
        family: "Inkling 2",
        unit: Unit::Application,
        units,
        hidden: d.hid,
        hidden_stride: v::nc_bf16_row(d.hid),
        hidden_bf16: true,
        default_radar_unit: tapl::default_radar_unit(units, &attention),
        attention_units: attention,
        nkv: d.nkv,
        gq: d.gq,
        dh: d.head_dim,
        query_order: tapl::QueryOrder::HeadGroupRows,
        kv_dtype: if d.kv_fp8 { KvDtype::KvFp8 } else { KvDtype::KvBf16 },
        kv_chunk: IK_CHUNK,
        // the hidden state the final mix and the head read last (a NaN or an infinity any
        // application makes reaches it)
        watchdog_unit: units.saturating_sub(1),
        hidden_name: |a| format!("A{a}_out"),
        query_name: |a| format!("A{a}_qb"),
        kcache_name: |a| format!("A{a}_kcache"),
        kstep_name: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mini_taps_read_application_35_by_default() {
        let d = IkDims::from_spec(&super::super::tests::mini(), 1).unwrap();
        let m = tap_model(&d);
        assert!(m.check().is_ok());
        assert_eq!(m.units, 48);
        // the global applications: layers 5, 11, 17, 23 of the stack, the looped span's three passes
        assert_eq!(m.attention_units, vec![5, 11, 17, 23, 29, 35, 41, 47]);
        assert_eq!(m.default_radar_unit, Some(35));
        assert_eq!((m.nkv, m.gq, m.dh, m.hidden_stride, m.watchdog_unit), (8, 3, 128, 2 * 2304, 47));
        assert_eq!(m.kv_dtype, KvDtype::KvBf16);
        assert_eq!(m.tensor_name(35, crate::nic::options::TapKind::Query), "A35_qb");
    }
}
