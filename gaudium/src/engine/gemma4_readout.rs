//! Byte model of the Gemma 4 decode step and prefill tiles for the live record's `profile` block.
//!
//! A child module of `engine::gemma4`, so it reads that module's private name rules. Host-only
//! bookkeeping: the step's graph description is rebuilt with the builder its recipe was compiled
//! from and is never compiled, launched or fingerprinted.

use super::*;
use crate::live_profile::{Traffic, TrafficRules};

/// One launch of the monolithic decode step recipe whose global caches hold `bucket` chunks.
pub(super) fn decode_step(d: &G4Dims, lmax: u64, bucket: u64) -> Traffic {
    let gb = build_step_graph(d, lmax, bucket, &[]);
    Traffic::from_graph(
        &gb,
        TrafficRules {
            rows: 1,
            kv_positions: G4_CHUNK * bucket,
            experts_per_row: 0,
        },
        &is_weight_name,
    )
}

/// One launch of a batched lane step (`gb`: its graph description) whose slots run `slot_rows`
/// rows each, their global caches over `nch` chunks of their own lanes
/// ([`Traffic::from_batched_graph`]).
pub(super) fn lane_step(gb: &GraphBuilder, slot_rows: &[u64], nch: u64) -> Traffic {
    Traffic::from_batched_graph(gb, slot_rows, G4_CHUNK * nch, 0, &|n| {
        crate::live_profile::kind_of(n, is_weight_name(n))
    })
}

/// Positions one attention state tensor of a layer recipe holds (`{dh, positions, kv heads}`):
/// a sliding ring holds the window, a global cache the tile's chunks.
fn positions(_name: &str, dims: &[u64]) -> Option<u64> {
    (dims.len() == 3).then(|| dims[1]).filter(|&p| p > 0)
}

/// Launches of one text prefill tile: the embedding and one launch per layer.
pub(super) fn prefill_tile_launches(d: &G4Dims) -> u64 {
    1 + d.n_layers as u64
}

/// Key of a text prefill tile of `t` rows whose global layers read `nch` chunks.
pub(super) fn tile_key(t: u64, nch: u64) -> u64 {
    (nch << 24) | t
}

/// All launches of one text prefill tile of `t` rows whose global layers read `nch` chunks
/// ([`prefill_tile_launches`]): the embedding gather and each layer's recipe of its kind.
pub(super) fn prefill_tile(d: &G4Dims, lmax: u64, t: u64, nch: u64) -> Traffic {
    let rules = TrafficRules {
        rows: t,
        kv_positions: G4_CHUNK * nch,
        experts_per_row: 0,
    };
    let of = |gb: &GraphBuilder| {
        Traffic::from_graph_positions(
            gb,
            rules,
            &|n| crate::live_profile::kind_of(n, is_weight_name(n)),
            &positions,
        )
    };
    let mut total = of(&build_embed_graph(d, t, &[]));
    for k in d.kinds() {
        let n = (0..d.n_layers).filter(|&l| d.kind(l) == k).count() as f64;
        total.add(&of(&build_layer_graph(d, k, t, lmax, nch, &[])), n);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live_profile::{Kind, Phase};

    fn b31() -> ModelSpec {
        let types: Vec<&str> = (0..60)
            .map(|l| {
                if (l + 1) % 6 == 0 {
                    "\"full_attention\""
                } else {
                    "\"sliding_attention\""
                }
            })
            .collect();
        ModelSpec::from_config_json(&format!(
            r#"{{
              "architectures": ["Gemma4ForConditionalGeneration"],
              "model_type": "gemma4",
              "tie_word_embeddings": true,
              "eos_token_id": [1, 106],
              "text_config": {{
                "model_type": "gemma4_text",
                "vocab_size": 262144, "num_hidden_layers": 60,
                "head_dim": 256, "global_head_dim": 512, "final_logit_softcapping": 30.0,
                "rms_norm_eps": 1e-06,
                "layer_types": [{}],
                "rope_parameters": {{
                    "sliding_attention": {{"rope_theta": 10000.0, "rope_type": "default"}},
                    "full_attention": {{"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}}
                }},
                "hidden_size": 5376, "intermediate_size": 21504, "num_attention_heads": 32,
                "num_key_value_heads": 16, "num_global_key_value_heads": 4, "sliding_window": 1024,
                "attention_k_eq_v": true, "hidden_size_per_layer_input": 0,
                "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 0,
                "use_double_wide_mlp": false
              }}
            }}"#,
            types.join(", ")
        ))
        .unwrap()
    }

    #[test]
    fn a_lane_step_reads_the_weights_once_and_every_slots_caches() {
        use super::super::lanes_rt::build_batched_step_graph;
        let d = G4Dims::from_spec(&b31(), 256, G4NormMode::Tile).unwrap();
        let near = |a: f64, b: f64, tol: f64| (a - b).abs() <= tol * b.abs().max(1.0);
        let (w, kv) = (Kind::Weight as usize, Kind::Kv as usize);
        for nch in [1u64, 2] {
            let solo = decode_step(&d, 8192, nch);
            let lane = |b: u64| {
                lane_step(&build_batched_step_graph(&d, 8192, nch, b, &[], false), &vec![1; b as usize], nch)
            };
            let (one, two) = (lane(1), lane(2));
            assert!(near(one.by_kind(w), solo.by_kind(w), 0.01), "one slot reads the step's weights");
            assert!(near(one.by_kind(kv), solo.by_kind(kv), 0.01));
            assert!(near(two.by_kind(w), one.by_kind(w), 0.01), "weights once per launch");
            assert!(near(two.by_kind(kv), 2.0 * one.by_kind(kv), 0.01));
            assert!(two.by_phase(Phase::Other as usize) < 0.01 * two.total());
        }
    }

    #[test]
    fn the_31b_step_streams_its_mlp_weights_and_reads_caches_and_rings() {
        let d = G4Dims::from_spec(&b31(), 256, G4NormMode::Tile).unwrap();
        let tr = decode_step(&d, 8192, 1);
        // gate + up + down of 60 layers, BF16, are the bulk of the weights a step streams
        let mlp = 60.0 * 3.0 * 5376.0 * 21504.0 * 2.0;
        let w = tr.by_kind(Kind::Weight as usize);
        assert!(w > mlp && w < 1.6 * mlp, "weights {w} vs MLP {mlp}");
        assert!(
            tr.by_kind(Kind::Kv as usize) > 0.0,
            "caches and rings are read"
        );
        assert_eq!(tr.by_kind(Kind::State as usize), 0.0);
        assert!(
            tr.by_phase(Phase::Readout as usize) > 0.0,
            "the readout reads the embedding table"
        );
        assert!(tr.by_phase(Phase::Verify as usize) > tr.by_phase(Phase::Readout as usize));
        assert_eq!(tr.by_phase(Phase::Draft as usize), 0.0);
        // a second chunk grows the global caches' read, not the weights
        let tr2 = decode_step(&d, 8192, 2);
        assert!(tr2.by_kind(Kind::Kv as usize) > tr.by_kind(Kind::Kv as usize));
        assert!((tr2.by_kind(Kind::Weight as usize) - w).abs() < 1.0);
    }

    /// A prefill tile reads the layer weights once for all its rows, writes its rows' keys and
    /// values, and reads the global caches over the chunks it fills.
    #[test]
    fn a_prefill_tile_reads_the_weights_once_and_the_caches_it_fills() {
        let d = G4Dims::from_spec(&b31(), 256, G4NormMode::Tile).unwrap();
        let step = decode_step(&d, 8192, 1);
        let tile = prefill_tile(&d, 8192, 256, 1);
        let w_step = step.by_kind(Kind::Weight as usize)
            - step.bytes[Phase::Readout as usize][Kind::Weight as usize];
        let w_tile = tile.by_kind(Kind::Weight as usize);
        // the step reads the same layer weights; the tile's embedding gather reads only its rows
        assert!((w_tile / w_step - 1.0).abs() < 0.05, "tile {w_tile} step {w_step}");
        assert!(tile.by_kind(Kind::Kv as usize) > 0.0);
        assert_eq!(tile.by_kind(Kind::State as usize), 0.0);
        assert!(tile.by_kind(Kind::Act as usize) > 0.0);
        let tile2 = prefill_tile(&d, 8192, 256, 2);
        assert!(tile2.by_kind(Kind::Kv as usize) > tile.by_kind(Kind::Kv as usize));
        assert!((tile2.by_kind(Kind::Weight as usize) - w_tile).abs() < 1.0);
        assert_eq!(prefill_tile_launches(&d), 61);
        assert_ne!(tile_key(256, 1), tile_key(256, 2));
        assert_ne!(tile_key(256, 1), tile_key(128, 1));
    }
}
