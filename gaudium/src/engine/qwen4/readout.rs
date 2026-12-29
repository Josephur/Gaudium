//! Byte model of the Qwen4-MoE K=0 step for the live record's `profile` block.
//!
//! Rebuilds the pure graph description (no compile, no device) and charges its nodes with
//! `live_profile::Traffic`. The reporter caches the result by key.

use super::graphs::build_q4_decode_step_graph;
use super::{classify, BufKind};
use crate::engine::shared::kv::KV_CHUNK;
use crate::live_profile::{Kind, Traffic, TrafficRules};
use crate::model_spec::ModelSpec;
use crate::synapse::graph::GraphBuilder;

fn kind(name: &str) -> Kind {
    let base = crate::engine::mme_moe::mme_wave_sentinel_base(name).unwrap_or(name);
    let generic = base.strip_prefix("L_").map(|sfx| format!("L0_{sfx}"));
    match classify(generic.as_deref().unwrap_or(base)) {
        BufKind::Weight => Kind::Weight,
        BufKind::Kv => Kind::Kv,
        BufKind::Pair { .. } | BufKind::Ckpt | BufKind::State => Kind::State,
        BufKind::Scratch => Kind::Act,
    }
}

fn rules(spec: &ModelSpec, rows: u64, nch: u64) -> TrafficRules {
    TrafficRules {
        rows,
        kv_positions: KV_CHUNK * nch,
        experts_per_row: if spec.moe_routed {
            spec.experts_per_tok
        } else {
            0
        },
    }
}

fn traffic(spec: &ModelSpec, gb: &GraphBuilder, rows: u64, nch: u64) -> Traffic {
    Traffic::from_graph_kinds(gb, rules(spec, rows, nch), &kind)
}

/// Key of a decode launch of `rows` rows: the `K = 0` step or a speculative step's width.
pub(super) fn step_key(rows: u64, speculative: bool) -> u64 {
    (rows << 1) | u64::from(speculative)
}

/// One `K = 0` decode launch.
pub(super) fn step(spec: &ModelSpec, lmax: u64, nch: u64) -> Traffic {
    traffic(spec, &build_q4_decode_step_graph(spec, lmax, nch, &[]), 1, nch)
}

#[cfg(test)]
mod tests {
    use super::super::tests::spec_35b;
    use super::*;

    #[test]
    fn step_byte_model_charges_selected_experts() {
        let spec = spec_35b();
        let k0 = step(&spec, 2 * KV_CHUNK, 2).by_kind(Kind::Weight as usize);
        assert!(k0 > 2e9 && k0 < 15e9, "K=0 step weights {k0}");
        assert_ne!(step_key(1, false), step_key(1, true));
    }
}
