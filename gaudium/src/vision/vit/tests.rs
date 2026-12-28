use crate::synapse::graph::GraphBuilder;

use super::graphs::generic_block_weight;
use super::*;

use crate::vision::test_util::qwen38_vision_spec;

fn bytes_of(gb: &GraphBuilder, name: &str) -> u64 {
    gb.persistent_tensor_specs()
        .into_iter()
        .find(|t| t.0 == name)
        .unwrap_or_else(|| panic!("no tensor {name}"))
        .3
}

#[test]
fn tower_graphs_have_the_expected_io_shapes() {
    let vs = qwen38_vision_spec();
    let n = 256u64;
    let patch = build_vit_patch_graph(&vs, n);
    assert_eq!(bytes_of(&patch, "v_pix"), 1536 * n * 2);
    assert_eq!(bytes_of(&patch, "V_patch_W"), 1536 * 1152 * 2);
    assert_eq!(bytes_of(&patch, "v_x0"), 1152 * n * 2);

    let block = build_vit_block_graph(&vs, n);
    assert_eq!(bytes_of(&block, "vb_scores"), n * n * 16 * 4);
    assert_eq!(bytes_of(&block, "vb_q_W"), 1152 * 1152 * 2);
    assert_eq!(bytes_of(&block, "vb_fc1_W"), 1152 * 4304 * 2);
    assert_eq!(bytes_of(&block, "vb_n1_w"), 1152 * 4);
    assert_eq!(bytes_of(&block, "v_cq"), 1152 * n * 4);
    // every generic weight kind appears exactly once
    let specs = block.persistent_tensor_specs();
    for kind in BLOCK_WEIGHTS {
        let name = format!("vb_{kind}");
        assert_eq!(specs.iter().filter(|t| t.0 == name).count(), 1, "{name}");
    }
    // no activation is mistaken for a weight
    for t in &specs {
        if generic_block_weight(&t.0).is_none() {
            assert!(!t.0.starts_with("V_"), "{}", t.0);
        }
    }

    let merge = build_vit_merge_graph(&vs, n);
    assert_eq!(bytes_of(&merge, "v_merged"), 5120 * (n / 4) * 2);
    assert_eq!(bytes_of(&merge, "V_m_fc2_W"), 4608 * 5120 * 2);
    assert_eq!(bytes_of(&merge, "vm_r"), 4608 * (n / 4) * 2);

    // the BF16 GELU variant is a different graph (and recipe)
    let mut vb = vs.clone();
    vb.gelu_bf16 = true;
    assert_ne!(
        block.fingerprint("1.24.2"),
        build_vit_block_graph(&vb, n).fingerprint("1.24.2")
    );
    assert_eq!(
        bytes_of(&build_vit_block_graph(&vb, n), "vb_g_aux"),
        4304 * n * 2
    );

    // fingerprints are deterministic and depend on the patch count
    assert_eq!(
        block.fingerprint("1.24.2"),
        build_vit_block_graph(&vs, n).fingerprint("1.24.2")
    );
    assert_ne!(
        block.fingerprint("1.24.2"),
        build_vit_block_graph(&vs, 560).fingerprint("1.24.2")
    );
}

#[test]
fn memory_plan_counts_every_block_weight_and_scales_with_patches() {
    let vs = qwen38_vision_spec();
    let plan = VisionMemoryPlan::new(&vs, 1176, 294);
    // 20 weights per block x 27 blocks + patch (2) + merger (6)
    assert_eq!(plan.weights.len(), 20 * 27 + 2 + 6);
    let block_w: u64 = 5 * (1152 * 1152 * 2 + 1152 * 2)       // q, k, v, qr, kr
        + (1152 * 1152 * 2 + 1152 * 2)                         // o
        + (1152 * 4304 * 2 + 4304 * 2)                         // fc1
        + (4304 * 1152 * 2 + 1152 * 2)                         // fc2
        + 4 * 1152 * 4; // two LayerNorms, F32
    let other: u64 = 1536 * 1152 * 2 + 1152 * 2                // patch
        + 2 * 1152 * 4                                         // merger norm
        + 4608 * 4608 * 2 + 4608 * 2
        + 4608 * 5120 * 2 + 5120 * 2;
    let raw: u64 = plan.weights.values().sum();
    assert_eq!(raw, 27 * block_w + other);
    assert_eq!(plan.xbuf_bytes, 1152 * 1176 * 2);
    assert_eq!(plan.emb_bytes, 5120 * 294 * 2);
    assert_eq!(plan.acts["vb_scores"], 1176 * 1176 * 16 * 4);
    for chain in CHAIN_TENSORS {
        assert!(!plan.acts.contains_key(*chain));
    }
    // a smaller cap needs strictly less activation memory, the same weights
    let small = VisionMemoryPlan::new(&vs, 256, 64);
    assert_eq!(small.weights, plan.weights);
    assert!(small.act_bytes() < plan.act_bytes());
    // every buffer of a smaller image fits the buffers planned for the larger one
    for (name, bytes) in &small.acts {
        assert!(plan.acts[name] >= *bytes, "{name}");
    }
}

#[test]
fn plan_refuses_bad_caps() {
    let vs = qwen38_vision_spec();
    assert!(VisionTower::plan(vs.clone(), 5120, 0, 0, &[]).is_err());
    assert!(VisionTower::plan(vs.clone(), 5120, 258, 0, &[]).is_err());
    assert!(VisionTower::plan(vs.clone(), 4096, 256, 0, &[]).is_err());
    assert!(VisionTower::plan(vs.clone(), 5120, 256, 0, &[560]).is_err());
    let t = VisionTower::plan(vs, 5120, 1176, 0, &[256, 1176, 256]).unwrap();
    assert_eq!(t.max_tokens(), 294);
    assert_eq!(t.precompile, vec![256, 1176]);
}
