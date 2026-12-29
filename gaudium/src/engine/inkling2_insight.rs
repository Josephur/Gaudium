//! The Inkling 2 engine's side of the shared step taps (`engine/insight/`): the description of its
//! step tensors, and the hooks its decode loops call. A child module of `engine::inkling2`.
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
//!
//! Every decode loop reports its collected steps: the plain loop (the card's token, the card's
//! sampler or the host's), the enqueue-ahead loop (two launches in flight), the speculative loop
//! (the verify step; the drafter's block reads none of the tapped tensors and its context pass
//! reads the slot the verify step wrote), and the batched steps of several lanes.

use super::*;
use crate::core::kv_cache::KvDtype;
use crate::engine::insight::{self as tapl, TapModel, Unit};
pub(super) use crate::engine::insight::Want;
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

/// What the options ask of a load of `d` with `lanes` lanes (build-cache plans the buffers
/// as if the NIC cores answered).
pub(super) fn want(
    d: &IkDims,
    max_ctx: u64,
    lanes: usize,
    probes_file: Option<&std::path::Path>,
    steer_file: Option<&crate::steer::Source>,
) -> Result<Option<Want>, String> {
    tapl::want(&tap_model(d), max_ctx, lanes as u64, tapl::Cores::all(), probes_file, steer_file)
}

/// The name prefixes of a batched step's tensors: none for the tensors the slots share (the
/// output rows), `s<j>_` for slot `j`'s own (its query block).
pub(super) fn batched_prefixes(lanes: usize) -> Vec<String> {
    std::iter::once(String::new()).chain((0..lanes).map(lanes::slot_pfx)).collect()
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

    fn tapped(d: &IkDims, lanes: u64) -> IkDims {
        let mut t = d.clone();
        t.insight = Some(Want {
            tensors: vec!["A35_qb".into(), "A47_out".into()],
            radar: None,
            probes: None,
            calibrate: None,
            steer: None,
            watchdog: Some(47),
            capture: None,
            lanes,
        });
        t
    }

    #[test]
    fn the_taps_plan_their_buffers_in_the_step_the_lanes_and_the_memory_report() {
        let d = IkDims::from_spec(&super::super::tests::mini(), 64).unwrap();
        let plain = IkPlan::try_build(&d, 8192, 2, 64, 8).unwrap();
        assert!(plain.tap_lens.is_empty());
        assert!(!plain.step_acts.keys().any(|n| n.starts_with("nc_")));
        let t = tapped(&d, 2);
        let p = IkPlan::try_build(&t, 8192, 2, 64, 8).unwrap();
        for name in ["A35_qb", "A47_out"] {
            assert!(p.tap_lens.contains_key(name), "{name}");
            for slot in 1..tapl::tap_slots() {
                assert!(p.step_acts.contains_key(&tapl::alt_name(name, slot)), "{name} slot {slot}");
            }
        }
        // the one-stream plan: the extra buffers are the step taps' part, and the report adds up
        let ws = MIN_SHARED_WORKSPACE_BYTES;
        let ledger = try_load_ledger(&p, ws, None, None, true).unwrap();
        let r = build_mem_report(&p, ws, None, None, true, "Inkling-2-Mini", &t, 8192, 64, 8);
        assert_eq!(r.total_bytes(), ledger.total_bytes());
        assert!(r.unclassified().is_empty(), "{:?}", r.unclassified());
        assert!(r.part_bytes("step-taps") > 0);
        // the lanes: the batched step keeps the tapped tensors, each slot's query block its own
        let lp = lanes::IkLanePlan::try_build(&t, &p, 8192, 2, ws, None, None, true, 8, 2, true).unwrap();
        for name in ["A47_out", "s0_A35_qb", "s1_A35_qb"] {
            assert!(lp.tap_lens.contains_key(name), "{name}");
            assert!(lp.batched_shared_acts.contains_key(&tapl::alt_name(name, 3)), "{name}");
        }
        let lp_plain = lanes::IkLanePlan::try_build(&d, &plain, 8192, 2, ws, None, None, true, 8, 2, true).unwrap();
        assert!(lp_plain.tap_lens.is_empty());
        assert!(!lp_plain.batched_shared_acts.contains_key("s0_A35_qb"));
        // a plan for verify steps of 8 rows still holds the `K = 0` steps' kept rows (logprobs)
        assert_eq!(lp_plain.batched_shared_acts.get("logits"), Some(&(d.vocab_pad * 2 * 2)));
        let rl = build_mem_report_with_lanes(&p, ws, None, None, true, "Inkling-2-Mini", &t, 8192, 64, 8, Some(&lp));
        assert!(rl.unclassified().is_empty(), "{:?}", rl.unclassified());
        assert_eq!(rl.total_bytes(), lp.record_ledger(&p, ws, None, None).total_bytes());
    }

    #[test]
    fn without_taps_the_batched_recipe_names_are_unchanged() {
        let d = IkDims::from_spec(&super::super::tests::mini(), 1).unwrap();
        assert_eq!(d.tap_tag(), "");
        let plain = lanes::batched_step_name(&d, &[1, 1], 4, false, false);
        assert!(!plain.contains("_NC"), "{plain}");
        let mut t = d.clone();
        t.insight = Some(Want { tensors: vec!["A35_qb".into(), "A47_out".into()], radar: None, probes: None, calibrate: None, steer: None, watchdog: None, capture: None, lanes: 2 });
        assert_eq!(t.tap_tag(), "_NCq35o47");
        assert!(t.tapped("A35_qb") && t.tapped("A47_out") && !t.tapped("A41_qb"));
        assert_ne!(lanes::batched_step_name(&t, &[1, 1], 4, false, false), plain);
    }
}
