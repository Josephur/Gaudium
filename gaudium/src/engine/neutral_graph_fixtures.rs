//! Host parity for actual model graph producers and Direct lowering.
//!
//! The expectations come from 6d5b63c0e, before the graph extraction, using the
//! original Synapse builders and the same model specs and arguments. The
//! recipe fingerprints assume default environment compiler settings.

use crate::engine::{inkling2, mme_moe, qwen3, qwen4, shared::drafts};
use crate::graph::{GraphBuilder, NodeId};
use crate::synapse::{graph::GraphBuilder as SynapseGraph, recipe_cache::sha256_hex};
use std::fmt::Debug;

// The views and lowering outputs use ordered sequences and BTreeMaps. Hash their
// Debug representation to keep full coverage without storing a graph or plan dump.
fn check_snapshot(label: &str, kind: &str, value: impl Debug, expected: &str) {
    let actual = sha256_hex(format!("{value:?}").as_bytes());
    assert_eq!(actual, expected, "{label}: {kind}");
}

fn check_graph(graph: &GraphBuilder, label: &str, views: &str, recipe: &str) {
    graph
        .validate()
        .unwrap_or_else(|err| panic!("{label}: {err}"));
    let nodes = graph.checked_node_io_views().unwrap();
    let params: Vec<_> = (0..nodes.len())
        .map(|i| graph.node_attributes(NodeId(i)))
        .collect();
    check_snapshot(
        label,
        "graph views",
        (
            graph.recipe_name(),
            graph.all_tensor_specs(),
            graph.persistent_tensor_specs(),
            graph.persistent_places(),
            graph.kept_names(),
            nodes,
            params,
            graph.direct_dependencies().unwrap(),
            graph.dep_groups(),
            graph.chunk_slots(),
            graph.mme_wave(),
            graph.fp8_weights(),
        ),
        views,
    );
    assert_eq!(
        SynapseGraph::from_graph(graph.clone()).fingerprint("fixture-driver"),
        recipe,
        "{label}: Synapse recipe fingerprint"
    );
}

fn check_first_failure(graph: &mut GraphBuilder, expected: &str) {
    graph.fail("first fixture failure");
    graph.fail("second fixture failure");
    assert_eq!(graph.validate().unwrap_err(), expected);
    assert_eq!(graph.checked_node_io_views().unwrap_err(), expected);
    assert_eq!(graph.direct_dependencies().unwrap_err(), expected);
}

#[test]
fn inkling2_direct_producers_lower_and_preserve_first_failure() {
    let d = inkling2::IkDims::from_spec(&inkling2::tests::mini(), 1024)
        .unwrap()
        .with_pieces();

    let mut step = inkling2::try_build_step_graph_ir(&d, 4096, 1, 1, &[]).unwrap();
    check_graph(
        &step,
        "inkling2 step",
        "feb97e1d4e2d6bfd009d1aa19c830e74707409650317872193a2390ffd3d99bd",
        "d88963321a5a50895f5b7c1e639ead2ec52a83a21984a6f8baa193c77dbb4ea5",
    );
    check_graph(
        &inkling2::build_embed_graph_ir(&d, 16, &[]),
        "inkling2 embed",
        "c80b90611ceb990de0347e7fc1a172c4b3c2a4679535c3a61115f5b204c59a6f",
        "42e894530361cdd03dd7329ef5b0a9efa8e2cb3880694a0efeb3db79bc8d89f6",
    );
    check_graph(
        &inkling2::build_final_graph_ir(&d, 16, &[]),
        "inkling2 final",
        "2b47837788c8677795fcf9e592586ac2925320318ab60f731c9dd84b085e8814",
        "958699caf5c34cc963a0bd9898191d2a75000aae5a632c2da4d721a3678903fe",
    );
    check_graph(
        &inkling2::build_head_graph_ir(&d, &[]),
        "inkling2 head",
        "057e996669d70f8f426f35fcaebb85ed77d205bdd2468bcbe8d328d4ede79c8d",
        "65037a40f6453114e23c4fb4b9c19c51da130ef0b349a8cabee7e0d0112875e0",
    );

    let lowered = inkling2::direct::lower::lower(&step).unwrap();
    check_snapshot(
        "inkling2 step",
        "Direct lowering",
        lowered,
        "7c5afeaaba6c599049df6a891f78f029c8d1f472946e85d34f5edd0fc0f1231a",
    );

    let expected = "g_ik_step_T1_C1_A48: first fixture failure";
    check_first_failure(&mut step, expected);
    assert_eq!(inkling2::direct::lower::lower(&step).unwrap_err(), expected);
}

#[test]
fn qwen3_and_shared_drafter_producers_preserve_graphs_and_first_failure() {
    let spec = drafts::dspine::tests::target_8b();
    let mut ds_cfg = drafts::dspine::DSpineCfg::from_json(drafts::dspine::tests::CFG_8B).unwrap();
    ds_cfg.plan_context(4096, 16, true);
    ds_cfg.check_target(&spec).unwrap();

    check_graph(
        &qwen3::build_decode_step_graph_ir(&spec, 4096, 1, &[]),
        "qwen3 decode step",
        "fc0cf4109c5068d8cb981cc0a3cc3bb5513665542bd6f65c01a0d528b0076441",
        "0b1092c8fa424177d3280b6e6c1b66fc9a41cbd132a535ba246acbaaedbc2093",
    );
    let mut ds_step =
        qwen3::spec::build_spec_step_graph_ir(&spec, 4096, 1, 8, 16, Some(&ds_cfg), &[]);
    check_graph(
        &ds_step,
        "qwen3 dspine verify",
        "b8b26e354c86f0a126136696b5d3e36a1b22cffa371aa2501e6ee480decb6f5f",
        "59087f4224de9b7516f5c55ea32460e510a031c078797dd709e78091ee2e49d5",
    );
    check_first_failure(&mut ds_step, "g_spec_ds_T8_C1: first fixture failure");

    check_graph(
        &drafts::dspine::build_ctx_graph_ir(&spec, &ds_cfg, 8, 4096, &[]),
        "dspine context",
        "d8e9c3af7d122dd9b275b024dbde5d7fbd6ce871fc2d5502580146ce14903a03",
        "72e0df6487cb731bcb2501781cc79c3b544fe0b4792e16b02bd1ef7d3c641259",
    );
    check_graph(
        &drafts::dspine::build_block0_graph_ir(&spec, &ds_cfg, 4096, &[], false),
        "dspine block0",
        "c241b7bd8538d2fadc5cb457d3033b4bdaaad9373571d53ab8bfb4d314ccec5f",
        "93d4b0046579e2a96f9f33190c1a2af7695d3e3bb643fad17bc0d9ab140f0a85",
    );

    let target_27b = drafts::dspine::tests::target_27b();
    let mut df_cfg =
        drafts::dflash2::DFlash2Cfg::from_json(drafts::dflash2::tests::CFG_27B).unwrap();
    df_cfg.plan_context(4096, 16, true);
    df_cfg.check_target(&target_27b).unwrap();

    check_graph(
        &drafts::dflash2::build_ctx_graph_ir(&target_27b, &df_cfg, 8, 4096, &[]),
        "dflash2 context",
        "2ecbb6f3f32c0c49903467f592d059fc9d1d610905742a62365bd9ae77a59c45",
        "eccdc5e9bd9480b5a4e7fe3afd38be657ee6529bdb05272109123c447a9eda58",
    );
    check_graph(
        &drafts::dflash2::build_block0_graph_ir(&target_27b, &df_cfg, 4096, &[]),
        "dflash2 block0",
        "8f06cf8f7edda63601717cdc9f208eb46cb29308f5737f167029ab0e98e10b3b",
        "844fdb826dbd22ac9f003ac458ec49d5eeaee94f54a0bc1336ecd73d80fd19d9",
    );
}

#[test]
fn qwen4_direct_producers_preserve_wave_sentinels_planning_and_failures() {
    let spec = qwen4::tests::spec_35b();
    let decode = qwen4::graphs::build_q4_direct_decode_step_graph(&spec, 4096, 1);
    check_graph(
        &decode,
        "qwen4 direct decode",
        "2d1f801da2435e0e192d6e66867bcf04ee40e7fed241fad4834e496b54604364",
        "dc7a27a4b7e604578e1bab814da3c45e1f2a1f296c48bb6023e4d9436bc0d4a3",
    );

    assert!(decode.uses_mme_wave_rtr());
    let places = decode.persistent_places();
    assert!(
        places
            .iter()
            .any(|p| mme_moe::is_mme_wave_ctrl_tensor(&p.name)),
        "Wave MME control tensors must be preserved"
    );
    assert!(
        places
            .iter()
            .any(|p| mme_moe::mme_wave_sentinel_base(&p.name).is_some()),
        "Wave MME sentinel tensors must be preserved"
    );

    check_graph(
        &qwen4::graphs::build_q4_direct_batched_decode_step_graph(&spec, 4096, 1, 2),
        "qwen4 direct batched decode",
        "914247e70a7f6953ca3b4f3e0449d3ff927f78aa075d034123db8364db24fd8d",
        "e01273413d3121a571fcc7d5014d285a6f6ee0fb4ad15d026a3e649c4ee39b2e",
    );
    check_graph(
        &qwen4::graphs::build_q4_direct_prompt_step_graph(&spec, 4096, 1, 128).unwrap(),
        "qwen4 direct prompt",
        "d1e70e5cf1a996cd7efd537113e23f1310cd2ce30050892f4ecea48063663f5c",
        "339023e29da3c5ebafcf7651e256d3ffd1e547d63c8ec276c84eda6e391299f0",
    );
    let mode = qwen4::graphs::build_q4_decode_step_graph_mode(&spec, 4096, 1, true, true, &[]);
    check_graph(
        mode.as_graph(),
        "qwen4 synapse mode step",
        "a1eb144d17ec37a6b97ac5ae2529ffe6ef8185526905e7d1b8db0419bacd5636",
        "b06982af7d7b693f535081ebaa4cad14b85760df06034205ea97de7c9f1f9646",
    );

    let mut unrouted = spec.clone();
    unrouted.moe_routed = false;
    assert_eq!(
        qwen4::graphs::build_q4_direct_prompt_step_graph(&unrouted, 4096, 1, 128).unwrap_err(),
        "direct wide prompt step requires routed Qwen4 experts (got T=128)",
    );
    assert_eq!(
        qwen4::graphs::build_q4_direct_prompt_step_graph(&spec, 4096, 1, 64).unwrap_err(),
        "direct grouped MoE requires a power of two above 64 rows whose slots fit 1024, K=8, NE=256 (got T=64, K=8, NE=256)",
    );

    let plan = qwen4::direct::planner::DecodePlan::build(&spec).unwrap();
    assert_eq!(plan.views, 1520);
    assert_eq!(plan.tiles.len(), 1427);
    assert_eq!(
        plan.tiles
            .iter()
            .filter(|t| t.routed_slot.is_some())
            .count(),
        640
    );
    assert_eq!(plan.attention.len(), 30);
    assert!(plan.unsupported.is_empty());
    check_snapshot(
        "qwen4 direct decode",
        "Direct plan",
        plan,
        "74294ee3d1556a0806e2e2312fd51ae268b03e981bc0f9e876369fd392c4c461",
    );
}
