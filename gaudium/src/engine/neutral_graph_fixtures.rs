//! Host fixtures comparing neutral `crate::graph::GraphBuilder` producers, Direct lowering,
//! Synapse wrapper compatibility, and first-failure propagation across Inkling 2, Qwen3, Qwen4,
//! and shared DFlash2/DSpine drafters.

use crate::engine::{inkling2, mme_moe, qwen3, qwen4, shared::drafts};
use crate::graph::GraphBuilder;
use crate::synapse::graph::GraphBuilder as SynapseGraph;

fn assert_wrapper_equivalence(neutral: &GraphBuilder, wrapped: &SynapseGraph, label: &str) {
    assert!(
        neutral.validate().is_ok(),
        "{label}: neutral graph failed structural validation: {:?}",
        neutral.validate()
    );
    assert_eq!(neutral.recipe_name(), wrapped.recipe_name(), "{label}: recipe_name");
    assert_eq!(
        neutral.persistent_places(),
        wrapped.persistent_places(),
        "{label}: persistent_places"
    );
    assert_eq!(
        neutral.persistent_tensor_specs(),
        wrapped.persistent_tensor_specs(),
        "{label}: persistent_tensor_specs"
    );
    assert_eq!(
        neutral.all_tensor_specs(),
        wrapped.all_tensor_specs(),
        "{label}: all_tensor_specs"
    );
    assert_eq!(
        neutral.node_io_views(),
        wrapped.node_io_views(),
        "{label}: node_io_views"
    );
    assert_eq!(neutral.deps(), wrapped.deps(), "{label}: deps");
    assert_eq!(neutral.dep_groups(), wrapped.dep_groups(), "{label}: dep_groups");
    assert_eq!(neutral.kept_names(), wrapped.kept_names(), "{label}: kept_names");
    assert_eq!(
        SynapseGraph::from_graph(neutral.clone()).fingerprint("fixture-driver"),
        wrapped.fingerprint("fixture-driver"),
        "{label}: synapse fingerprint"
    );
}

#[test]
fn inkling2_direct_producers_lower_and_preserve_first_failure() {
    let d = inkling2::IkDims::from_spec(&inkling2::tests::mini(), 1024)
        .unwrap()
        .with_pieces();

    let step_ir = inkling2::try_build_step_graph_ir(&d, 4096, 1, 1, &[]).unwrap();
    let step_syn = inkling2::try_build_step_graph(&d, 4096, 1, 1, &[]).unwrap();
    assert_wrapper_equivalence(&step_ir, &step_syn, "inkling2 step");

    let embed_ir = inkling2::build_embed_graph_ir(&d, 16, &[]);
    let embed_syn = inkling2::build_embed_graph(&d, 16, &[]);
    assert_wrapper_equivalence(&embed_ir, &embed_syn, "inkling2 embed");

    let final_ir = inkling2::build_final_graph_ir(&d, 16, &[]);
    let final_syn = inkling2::build_final_graph(&d, 16, &[]);
    assert_wrapper_equivalence(&final_ir, &final_syn, "inkling2 final");

    let head_ir = inkling2::build_head_graph_ir(&d, &[]);
    let head_syn = inkling2::build_head_graph(&d, &[]);
    assert_wrapper_equivalence(&head_ir, &head_syn, "inkling2 head");

    // Actual Direct lowering consumes the neutral graph directly.
    let lowered = inkling2::direct::lower::lower(&step_ir).unwrap();
    let lowered_syn = inkling2::direct::lower::lower(step_syn.as_graph()).unwrap();
    assert!(!lowered.ops.is_empty());
    assert!(!lowered.buffers.is_empty());
    assert_eq!(lowered.buffers, lowered_syn.buffers);
    assert_eq!(lowered.control, lowered_syn.control);
    assert_eq!(lowered.transposed, lowered_syn.transposed);
    assert_eq!(lowered.ops.len(), lowered_syn.ops.len());
    for (a, b) in lowered.ops.iter().zip(&lowered_syn.ops) {
        assert_eq!((&a.node, &a.work), (&b.node, &b.work));
        assert_eq!(format!("{:?}", a.inputs), format!("{:?}", b.inputs));
        assert_eq!(format!("{:?}", a.outputs), format!("{:?}", b.outputs));
    }

    // First-failure refusal propagates cleanly through Direct lowering without panicking.
    let mut broken = step_ir.clone();
    broken.fail("first inkling failure");
    broken.fail("second inkling failure");
    let err = inkling2::direct::lower::lower(&broken).unwrap_err();
    assert_eq!(err, format!("{}: first inkling failure", broken.recipe_name()));
}

#[test]
fn qwen3_and_shared_drafter_producers_preserve_views_fingerprints_and_failures() {
    let spec = drafts::dspine::tests::target_8b();
    let mut ds_cfg = drafts::dspine::DSpineCfg::from_json(drafts::dspine::tests::CFG_8B).unwrap();
    ds_cfg.plan_context(4096, 16, true);
    ds_cfg.check_target(&spec).unwrap();

    // Qwen3 decode step neutral producer vs Synapse compatibility wrapper.
    let step_ir = qwen3::build_decode_step_graph_ir(&spec, 4096, 1, &[]);
    let step_syn = qwen3::build_decode_step_graph(&spec, 4096, 1, &[]);
    assert_wrapper_equivalence(&step_ir, &step_syn, "qwen3 decode step");

    // Qwen3 speculative DSpine verify step neutral producer vs Synapse compatibility wrapper.
    let ds_step_ir = qwen3::spec::build_spec_step_graph_ir(&spec, 4096, 1, 8, 16, Some(&ds_cfg), &[]);
    let ds_step_syn = qwen3::spec::build_spec_step_graph(&spec, 4096, 1, 8, 16, Some(&ds_cfg), &[]);
    assert_wrapper_equivalence(&ds_step_ir, &ds_step_syn, "qwen3 dspine step");

    // Shared DSpine context and block0 graphs.
    let ds_ctx_ir = drafts::dspine::build_ctx_graph_ir(&spec, &ds_cfg, 8, 4096, &[]);
    let ds_ctx_syn = drafts::dspine::build_ctx_graph(&spec, &ds_cfg, 8, 4096, &[]);
    assert_wrapper_equivalence(&ds_ctx_ir, &ds_ctx_syn, "shared dspine ctx");

    let ds_blk_ir = drafts::dspine::build_block0_graph_ir(&spec, &ds_cfg, 4096, &[], false);
    let ds_blk_syn = drafts::dspine::build_block0_graph(&spec, &ds_cfg, 4096, &[], false);
    assert_wrapper_equivalence(&ds_blk_ir, &ds_blk_syn, "shared dspine block0");

    // Shared DFlash2 context and block0 graphs (27B config).
    let target_27b = drafts::dspine::tests::target_27b();
    let mut df_cfg = drafts::dflash2::DFlash2Cfg::from_json(drafts::dflash2::tests::CFG_27B).unwrap();
    df_cfg.plan_context(4096, 16, true);
    df_cfg.check_target(&target_27b).unwrap();

    let df_ctx_ir = drafts::dflash2::build_ctx_graph_ir(&target_27b, &df_cfg, 8, 4096, &[]);
    let df_ctx_syn = drafts::dflash2::build_ctx_graph(&target_27b, &df_cfg, 8, 4096, &[]);
    assert_wrapper_equivalence(&df_ctx_ir, &df_ctx_syn, "shared dflash2 ctx");

    let df_blk_ir = drafts::dflash2::build_block0_graph_ir(&target_27b, &df_cfg, 4096, &[]);
    let df_blk_syn = drafts::dflash2::build_block0_graph(&target_27b, &df_cfg, 4096, &[]);
    assert_wrapper_equivalence(&df_blk_ir, &df_blk_syn, "shared dflash2 block0");

    // First-failure preservation on Qwen3 verify graph.
    let mut broken = ds_step_ir.clone();
    broken.fail("first qwen3 fault");
    broken.fail("second qwen3 fault");
    assert_eq!(
        broken.checked_node_io_views().unwrap_err(),
        format!("{}: first qwen3 fault", broken.recipe_name())
    );
    assert_eq!(
        broken.direct_dependencies().unwrap_err(),
        format!("{}: first qwen3 fault", broken.recipe_name())
    );
}

#[test]
fn qwen4_direct_producers_preserve_wave_sentinels_planning_and_failures() {
    let spec = qwen4::tests::spec_35b();

    // Direct one-row and batched decode step producers use the neutral graph owner.
    let decode_ir = qwen4::graphs::build_q4_direct_decode_step_graph(&spec, 4096, 1);
    assert!(decode_ir.validate().is_ok());
    assert!(decode_ir.uses_mme_wave_rtr());

    // Preserve Wave MME control tensors, sentinel names, and shared section offsets.
    let places = decode_ir.persistent_places();
    let ctrl_count = places
        .iter()
        .filter(|p| mme_moe::is_mme_wave_ctrl_tensor(&p.name))
        .count();
    let sentinel_count = places
        .iter()
        .filter(|p| mme_moe::mme_wave_sentinel_base(&p.name).is_some())
        .count();
    assert!(ctrl_count > 0, "Wave MME control tensors must be preserved");
    assert!(sentinel_count > 0, "Wave MME sentinel tensors must be preserved");

    // Batched Direct step and wide prompt step producers also validate cleanly.
    let batched_ir = qwen4::graphs::build_q4_direct_batched_decode_step_graph(&spec, 4096, 1, 2);
    assert!(batched_ir.validate().is_ok());

    let mut unrouted = spec.clone();
    unrouted.moe_routed = false;
    let prompt_ir =
        qwen4::graphs::build_q4_direct_prompt_step_graph(&spec, 4096, 1, 128).unwrap();
    assert!(prompt_ir.validate().is_ok());
    assert!(
        qwen4::graphs::build_q4_direct_prompt_step_graph(&unrouted, 4096, 1, 128).is_err(),
        "non-routed spec must fail before building a wide prompt graph"
    );
    assert!(
        qwen4::graphs::build_q4_direct_prompt_step_graph(&spec, 4096, 1, 64).is_err(),
        "unsupported wide prompt width must fail before building a graph"
    );

    // Synapse wrapper equivalence for mode step graph.
    let mode_syn =
        qwen4::graphs::build_q4_decode_step_graph_mode(&spec, 4096, 1, true, true, &[]);
    assert_wrapper_equivalence(mode_syn.as_graph(), &mode_syn, "qwen4 mode step");

    // Actual Qwen4 Direct planner matches exact released fixture counts.
    let plan = qwen4::direct::planner::DecodePlan::build(&spec).unwrap();
    assert_eq!(plan.views, 1520);
    assert_eq!(plan.tiles.len(), 1427);
    assert_eq!(plan.tiles.iter().filter(|t| t.routed_slot.is_some()).count(), 640);
    assert_eq!(plan.attention.len(), 30);
    assert!(plan.unsupported.is_empty());
}
