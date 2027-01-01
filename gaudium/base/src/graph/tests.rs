//! Tests of the neutral graph: its validation, its dependencies and the reordering of its nodes.

use super::*;

#[test]
fn failed_graph_keeps_first_error_across_validation_and_views() {
    let mut g = GraphBuilder::new("broken");
    assert!(g.build_error().is_none());
    assert!(g.validate().is_ok());
    assert!(g.checked_node_io_views().is_ok());
    assert!(g.direct_dependencies().is_ok());
    g.fail("first");
    g.fail("second");
    assert_eq!(g.build_error(), Some("first"));
    assert_eq!(g.validate_build().unwrap_err(), "broken: first");
    assert_eq!(g.validate().unwrap_err(), "broken: first");
    assert_eq!(g.checked_node_io_views().unwrap_err(), "broken: first");
    assert_eq!(g.direct_dependencies().unwrap_err(), "broken: first");
}

#[test]
fn validate_rejects_bad_ranks_and_out_of_bounds_references() {
    let mut empty_rank = GraphBuilder::new("rank0");
    empty_rank.add_persistent_tensor("bad", DataType::Bf16, &[]);
    assert_eq!(empty_rank.validate().unwrap_err(), "tensor bad invalid rank 0");

    let mut tall_rank = GraphBuilder::new("rank26");
    tall_rank.add_persistent_tensor("bad", DataType::Bf16, &[1; GRAPH_DIM_MAX + 1]);
    assert_eq!(
        tall_rank.validate().unwrap_err(),
        format!("tensor bad invalid rank {}", GRAPH_DIM_MAX + 1)
    );

    let mut bad_sec = GraphBuilder::new("sec");
    bad_sec.add_tensor_in_section("t", DataType::Bf16, &[128], SectionId(3), 0);
    assert!(bad_sec.validate().unwrap_err().contains("out-of-bounds section 3"));

    let mut bad_tensor = GraphBuilder::new("node_tensor");
    let a = bad_tensor.add_persistent_tensor("a", DataType::Bf16, &[128]);
    bad_tensor.add_node("abs", "n0", &[a], &[TensorId(9)], &[]);
    assert!(bad_tensor.validate().unwrap_err().contains("out-of-bounds tensor 9"));

    let mut bad_dep = GraphBuilder::new("dep");
    let a = bad_dep.add_persistent_tensor("a", DataType::Bf16, &[128]);
    let b = bad_dep.add_persistent_tensor("b", DataType::Bf16, &[128]);
    let n0 = bad_dep.add_node("abs", "n0", &[a], &[b], &[]);
    bad_dep.add_dependency(n0, NodeId(4));
    assert!(bad_dep.validate().unwrap_err().contains("out-of-bounds node"));

    let mut bad_group = GraphBuilder::new("dep_group");
    let a = bad_group.add_persistent_tensor("a", DataType::Bf16, &[128]);
    let b = bad_group.add_persistent_tensor("b", DataType::Bf16, &[128]);
    let n0 = bad_group.add_node("abs", "n0", &[a], &[b], &[]);
    bad_group.add_dependencies(&[n0], &[NodeId(2)]);
    assert!(bad_group.validate().unwrap_err().contains("out-of-bounds node 2"));

    let mut bad_order = GraphBuilder::new("exec_order");
    bad_order.set_node_exec_order(NodeId(0), 1, 0);
    assert!(bad_order.validate().unwrap_err().contains("out-of-bounds node 0"));
}

#[test]
fn direct_dependencies_refuses_explicit_execution_groups() {
    let mut g = GraphBuilder::new("ordered");
    let a = g.add_persistent_tensor("a", DataType::Bf16, &[128]);
    let b = g.add_persistent_tensor("b", DataType::Bf16, &[128]);
    let n0 = g.add_node("abs", "n0", &[a], &[b], &[]);
    assert_eq!(g.direct_dependencies().unwrap(), &[]);

    g.set_user_exec_order(Some(1));
    assert!(g.direct_dependencies().is_err());
    g.set_user_exec_order(None);
    assert!(g.direct_dependencies().is_ok());

    g.set_node_exec_order(n0, 1, 0);
    assert!(g.direct_dependencies().is_err());
}

#[test]
fn retained_nodes_keep_every_producer_and_predecessor() {
    let mut g = GraphBuilder::new("dead");
    let a = g.add_persistent_tensor("a", DataType::Bf16, &[128]);
    let state = g.add_persistent_tensor("state", DataType::Bf16, &[128]);
    let [x, y, z, tap, gate] =
        ["x", "y", "z", "tap", "gate"].map(|n| g.add_intermediate(n, DataType::Bf16, &[128]));
    let mut node = |name: &str, i: TensorId, o: TensorId| g.add_node("abs", name, &[i], &[o], &[]);
    node("dead_first", a, z);
    node("feeds", a, x);
    let barrier = node("barrier", a, gate);
    let write = node("write", x, state);
    node("dead_last", x, y);
    node("tapped", x, tap);
    g.add_dependency(barrier, write);
    g.retain_leading_to(|name, persistent| persistent || name == "tap");
    let names: Vec<&str> = g.node_io_views().iter().map(|n| n.name).collect();
    assert_eq!(names, ["feeds", "barrier", "write", "tapped"]);
    assert!(g.node_names().eq(names.iter().copied()));
    for n in g.node_io_views() {
        assert_eq!(g.node_io_view(n.name).unwrap(), n);
    }
    assert!(g.node_io_view("dead_last").is_none());
    assert_eq!(g.deps(), [(NodeId(1), NodeId(2))]);
    assert!(g.validate().is_ok());
    g.retain_leading_to(|_, _| false);
    assert!(g.node_io_views().is_empty() && g.deps().is_empty());
}

#[test]
fn reordering_nodes_keeps_dependencies_and_groups_on_their_nodes() {
    let mut g = GraphBuilder::new("three");
    let a = g.add_persistent_tensor("a", DataType::Bf16, &[128]);
    let b = g.add_persistent_tensor("b", DataType::Bf16, &[128]);
    let c = g.add_persistent_tensor("c", DataType::Bf16, &[128]);
    let d = g.add_persistent_tensor("d", DataType::Bf16, &[128]);
    let n0 = g.add_node("add_fwd_bf16", "n0", &[a, a], &[b], &[]);
    let n1 = g.add_node("add_fwd_bf16", "n1", &[a, a], &[c], &[]);
    let n2 = g.add_node("add_fwd_bf16", "n2", &[a, a], &[d], &[]);
    g.add_dependency(n0, n2);
    g.add_dependencies(&[n0], &[n1, n2]);
    assert_eq!(g.node_count(), 3);
    assert!(!g.reorder_nodes(&[0, 1]), "not a permutation of the nodes");
    assert!(!g.reorder_nodes(&[0, 0, 1]));
    assert!(g.reorder_nodes(&[2, 0, 1]));
    let names: Vec<String> = g.node_io_views().iter().map(|n| n.name.to_string()).collect();
    assert_eq!(names, ["n2", "n0", "n1"]);
    assert_eq!(g.deps(), &[(NodeId(1), NodeId(0))]);
    assert_eq!(g.dep_groups(), &[(vec![NodeId(1)], vec![NodeId(2), NodeId(0)])]);
    assert!(g.validate().is_ok());
}

#[test]
fn mme_wave_sections_and_fp8_policy_preserve_layout_and_sentinels() {
    let mut g = GraphBuilder::new("wave_fp8");
    let (rtr_sec, meta_sec) = g.mme_wave_sections();
    assert_eq!(g.mme_wave_sections(), (rtr_sec, meta_sec));
    let (r0_in, r0_out) = g.mme_wave_rtr_pair("L0_mme_rtr".into(), 32768);
    let (r1_in, r1_out) = g.mme_wave_rtr_pair("L1_mme_rtr".into(), 32768);
    assert_eq!(g.tensor_name(r0_in), "mme_rtr_in");
    assert_eq!(r1_in, r0_out);
    assert_eq!(g.tensor_name(r1_out), "L1_mme_rtr");
    assert!(g.uses_mme_wave_rtr());
    assert_eq!(g.kept_tensors(), 3);
    assert!(g.persistent_reuse_off());

    let m0 = g.add_tensor_in_section("L0_mme_meta", DataType::Int32, &[8], meta_sec, 0);
    let m1 = g.add_tensor_in_section("L1_mme_meta", DataType::Int32, &[8], meta_sec, 128);
    assert_eq!(g.tensor_dims(m0), &[8]);
    assert_eq!(g.tensor_dtype(m1), DataType::Int32);

    let places = g.persistent_places();
    assert_eq!(places.len(), 5);
    assert_eq!((places[0].name.as_str(), places[0].section, places[0].offset), ("mme_rtr_in", rtr_sec, 0));
    assert_eq!((places[1].name.as_str(), places[1].section, places[1].offset), ("L0_mme_rtr", rtr_sec, 0));
    assert_eq!((places[2].name.as_str(), places[2].section, places[2].offset), ("L1_mme_rtr", rtr_sec, 0));
    assert_eq!((places[3].name.as_str(), places[3].section, places[3].offset), ("L0_mme_meta", meta_sec, 0));
    assert_eq!((places[4].name.as_str(), places[4].section, places[4].offset), ("L1_mme_meta", meta_sec, 128));

    g.set_fp8_weights(true);
    assert!(g.fp8_matrix("L3_W_o"));
    assert!(!g.fp8_matrix("embed_table"));
    let kept = std::collections::BTreeSet::from(["L3_core".to_string()]);
    g.keep_bf16_sites(&kept);
    assert!(!g.fp8_matrix("L3_W_o"));
    assert!(g.fp8_matrix("L3_W_gate"));
    assert!(g.validate().is_ok());
}

#[test]
fn graph_fingerprint_captures_every_knob_and_intermediate_bytes() {
    let mut g1 = GraphBuilder::new("add_bf16");
    let a = g1.add_persistent_tensor("a", DataType::Bf16, &[128]);
    let b = g1.add_persistent_tensor("b", DataType::Bf16, &[128]);
    let tmp = g1.add_intermediate("tmp", DataType::Bf16, &[128]);
    let out = g1.add_persistent_tensor("out", DataType::Bf16, &[128]);
    g1.add_node("add_fwd_bf16", "n0", &[a, b], &[tmp], &[]);
    g1.add_node("add_fwd_bf16", "n1", &[tmp, b], &[out], &[]);
    assert_eq!(g1.declared_intermediate_bytes(), 256);

    let fp1 = g1.fingerprint("1.24.2");
    let fp1_same = g1.fingerprint("1.24.2");
    assert_eq!(fp1, fp1_same);

    // Changing set_noreuse MUST change the fingerprint!
    let mut g2 = g1.clone();
    g2.set_noreuse(true);
    assert_ne!(fp1, g2.fingerprint("1.24.2"));

    // Changing a kernel ELF hash MUST change the fingerprint!
    let mut g3 = g1.clone();
    g3.record_kernel_elf_hash("gdn_f32", "deadbeef");
    assert_ne!(fp1, g3.fingerprint("1.24.2"));
}

#[test]
fn an_exposed_intermediate_is_another_recipe_and_nothing_exposed_is_the_same() {
    let graph = || {
        let mut g = GraphBuilder::new("expose");
        let a = g.add_persistent_tensor("a", DataType::Bf16, &[128]);
        let tmp = g.add_intermediate("tmp", DataType::Bf16, &[128]);
        let out = g.add_persistent_tensor("out", DataType::Bf16, &[128]);
        g.add_node("relu_fwd_bf16", "n0", &[a], &[tmp], &[]);
        g.add_node("relu_fwd_bf16", "n1", &[tmp], &[out], &[]);
        g
    };
    let fp = graph().fingerprint("d");
    // a name it does not have, or one already persistent: the same recipe
    let mut same = graph();
    assert!(same.expose(&["nope".to_string(), "out".to_string()]).is_empty());
    assert_eq!(same.fingerprint("d"), fp);
    let mut g = graph();
    assert_eq!(g.expose(&["tmp".to_string()]), vec!["tmp".to_string()]);
    assert_ne!(g.fingerprint("d"), fp);
    assert!(g.persistent_tensor_specs().iter().any(|s| s.0 == "tmp"));
    assert_eq!(g.declared_intermediate_bytes(), 0);
    // exposing again changes nothing
    let fp2 = g.fingerprint("d");
    assert!(g.expose(&["tmp".to_string()]).is_empty());
    assert_eq!(g.fingerprint("d"), fp2);
}

#[test]
fn compiler_settings_are_part_of_the_fingerprint() {
    let build = || {
        let mut g = GraphBuilder::new("add_bf16");
        let a = g.add_persistent_tensor("a", DataType::Bf16, &[128]);
        let b = g.add_persistent_tensor("b", DataType::Bf16, &[128]);
        let out = g.add_persistent_tensor("out", DataType::Bf16, &[128]);
        g.add_node("add_fwd_bf16", "n0", &[a, b], &[out], &[]);
        g
    };
    let plain = build().fingerprint("1.24.2");
    let mut g = build();
    g.set_gc_setting("DEFAULT_PIPELINE_DEPTH", "1");
    let one = g.fingerprint("1.24.2");
    assert_ne!(plain, one, "a compiler setting changes what is compiled");
    let mut g = build();
    g.set_gc_setting("DEFAULT_PIPELINE_DEPTH", "2");
    assert_ne!(one, g.fingerprint("1.24.2"), "so does its value");
    let mut g = build();
    g.set_gc_setting("DEFAULT_PIPELINE_DEPTH", "1");
    assert_eq!(one, g.fingerprint("1.24.2"));
}
