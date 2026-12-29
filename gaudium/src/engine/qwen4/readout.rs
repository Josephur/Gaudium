//! Byte model of the Qwen4-MoE step for the live record's `profile` block.
//!
//! Charges the nodes of the pure graph description (no device) with `live_profile::Traffic`. The
//! reporter caches the result by key, so it is built once.

use super::graphs::build_q4_direct_decode_step_graph;
use super::{classify, BufKind};
use crate::engine::shared::kv::KV_CHUNK;
use crate::live_profile::{Kind, Traffic, TrafficRules};
use crate::model_spec::ModelSpec;

/// The data kind of a tensor, by where the engine plans it.
fn kind(name: &str) -> Kind {
    match classify(crate::engine::mme_moe::mme_wave_sentinel_base(name).unwrap_or(name)) {
        BufKind::Weight => Kind::Weight,
        BufKind::Kv => Kind::Kv,
        BufKind::Pair { .. } | BufKind::Ckpt | BufKind::State => Kind::State,
        BufKind::Scratch => Kind::Act,
    }
}

/// Key of a decode launch of `rows` rows: the `K = 0` step or a speculative step's width.
pub(super) fn step_key(rows: u64, speculative: bool) -> u64 {
    (rows << 1) | u64::from(speculative)
}

/// One `K = 0` decode launch.
pub(super) fn step(spec: &ModelSpec, lmax: u64, nch: u64) -> Traffic {
    let rules = TrafficRules {
        rows: 1,
        kv_positions: KV_CHUNK * nch,
        experts_per_row: if spec.moe_routed { spec.experts_per_tok } else { 0 },
    };
    Traffic::from_graph_kinds(&build_q4_direct_decode_step_graph(spec, lmax, nch), rules, &kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The products name one expert's matrix. The model charges every expert a row selects, no more.
    #[test]
    fn byte_model_charges_the_selected_experts() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let (k0, half) = (step(&spec, 2 * KV_CHUNK, 2), {
            let mut s = spec.clone();
            s.experts_per_tok /= 2;
            step(&s, 2 * KV_CHUNK, 2)
        });
        let weights = |t: &Traffic| t.by_kind(Kind::Weight as usize);
        // 35B parameters in BF16 are ~70 GB; the active ones and the head a few GB
        assert!(weights(&k0) > 2e9 && weights(&k0) < 15e9, "weights {}", weights(&k0));
        let expert = (3 * spec.hidden * spec.moe_intermediate * 2 * spec.n_layers) as f64;
        let four = weights(&k0) - weights(&half);
        assert!(four > 3.9 * expert && four < 4.2 * expert, "four experts a layer {four}, one {expert}");
        assert_ne!(step_key(1, false), step_key(1, true));
    }
}
