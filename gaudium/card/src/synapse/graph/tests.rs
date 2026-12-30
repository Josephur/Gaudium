//! Tests of the recipe fingerprint and of the checks before a graph is compiled.

use super::*;
use crate::synapse::ffi::SynDataType;

#[test]
fn a_graph_whose_builder_failed_is_refused_with_the_first_error() {
    let mut g = GraphBuilder::new("broken");
    assert!(g.build_error().is_none());
    assert!(g.checked_node_io_views().is_ok());
    g.fail("first");
    g.fail("second");
    assert_eq!(g.build_error(), Some("first"));
    assert_eq!(g.checked_node_io_views().unwrap_err(), "broken: first");
    match g.refuse_failed_build() {
        Err(SynapseError::InvalidArg(e)) => assert_eq!(e, "broken: first"),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn retained_nodes_keep_every_producer_and_predecessor() {
    let mut g = GraphBuilder::new("dead");
    let a = g.add_persistent_tensor("a", SynDataType::Bf16, &[128]);
    let state = g.add_persistent_tensor("state", SynDataType::Bf16, &[128]);
    let [x, y, z, tap, gate] = ["x", "y", "z", "tap", "gate"].map(|n| g.add_intermediate(n, SynDataType::Bf16, &[128]));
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
    // One node by name is the node of the whole list.
    assert!(g.node_names().eq(names.iter().copied()));
    for n in g.node_io_views() {
        assert_eq!(format!("{:?}", g.node_io_view(n.name).unwrap()), format!("{n:?}"));
    }
    assert!(g.node_io_view("dead_last").is_none());
    // The dependency follows its nodes to their new places.
    assert_eq!(g.deps(), [(NodeId(1), NodeId(2))]);
    g.retain_leading_to(|_, _| false);
    assert!(g.node_io_views().is_empty() && g.deps().is_empty());
}

#[test]
fn graph_fingerprint_captures_every_knob_and_intermediate_bytes() {
    let mut g1 = GraphBuilder::new("add_bf16");
    let a = g1.add_persistent_tensor("a", SynDataType::Bf16, &[128]);
    let b = g1.add_persistent_tensor("b", SynDataType::Bf16, &[128]);
    let tmp = g1.add_intermediate("tmp", SynDataType::Bf16, &[128]);
    let out = g1.add_persistent_tensor("out", SynDataType::Bf16, &[128]);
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
        let a = g.add_persistent_tensor("a", SynDataType::Bf16, &[128]);
        let tmp = g.add_intermediate("tmp", SynDataType::Bf16, &[128]);
        let out = g.add_persistent_tensor("out", SynDataType::Bf16, &[128]);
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
fn prepared_recipe_reuses_the_foreground_graph_identity() {
    let graph = |columns: u64| {
        let mut g = GraphBuilder::new("identity_test");
        let input = g.add_persistent_tensor("input", SynDataType::Bf16, &[columns]);
        let out = g.add_persistent_tensor("out", SynDataType::Bf16, &[columns]);
        g.add_node("relu_fwd_bf16", "relu", &[input], &[out], &[]);
        g
    };
    let name = "identity_test";
    let cache_root = std::env::temp_dir().join(format!("gaudium-fp-reuse-{}", std::process::id()));
    let prepare_cache = RecipeCache::at_dir(&cache_root);
    let active_cache = RecipeCache::at_dir(&cache_root);
    let fp = graph(128).fingerprint("driver-a");
    let writer = prepare_cache.test_compile_lock(&fp);
    prepare_cache.publish(&writer, name, &fp, |path| std::fs::write(path, b"compiled graph")).unwrap();
    let for_request = graph(128).fingerprint("driver-a");
    assert!(prepare_cache.contains_verified(name, &for_request));
    assert!(active_cache.lookup_verified(name, &for_request).is_some());
    let different_driver = graph(128).fingerprint("driver-b");
    let different_shape = graph(256).fingerprint("driver-a");
    assert!(!prepare_cache.contains_verified(name, &different_driver));
    assert!(active_cache.lookup_verified(name, &different_shape).is_none());
    drop(writer);
    std::fs::remove_dir_all(cache_root).unwrap();
}

#[test]
fn compiler_settings_are_part_of_the_fingerprint() {
    let build = || {
        let mut g = GraphBuilder::new("add_bf16");
        let a = g.add_persistent_tensor("a", SynDataType::Bf16, &[128]);
        let b = g.add_persistent_tensor("b", SynDataType::Bf16, &[128]);
        let out = g.add_persistent_tensor("out", SynDataType::Bf16, &[128]);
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

#[test]
fn reordering_nodes_keeps_dependencies_on_their_nodes() {
    let mut g = GraphBuilder::new("three");
    let a = g.add_persistent_tensor("a", SynDataType::Bf16, &[128]);
    let b = g.add_persistent_tensor("b", SynDataType::Bf16, &[128]);
    let c = g.add_persistent_tensor("c", SynDataType::Bf16, &[128]);
    let d = g.add_persistent_tensor("d", SynDataType::Bf16, &[128]);
    let n0 = g.add_node("add_fwd_bf16", "n0", &[a, a], &[b], &[]);
    let _n1 = g.add_node("add_fwd_bf16", "n1", &[a, a], &[c], &[]);
    let n2 = g.add_node("add_fwd_bf16", "n2", &[a, a], &[d], &[]);
    g.add_dependency(n0, n2);
    assert_eq!(g.node_count(), 3);
    assert!(!g.reorder_nodes(&[0, 1]), "not a permutation of the nodes");
    assert!(!g.reorder_nodes(&[0, 0, 1]));
    assert!(g.reorder_nodes(&[2, 0, 1]));
    let names: Vec<String> = g.node_io_views().iter().map(|n| n.name.to_string()).collect();
    assert_eq!(names, ["n2", "n0", "n1"]);
    // the dependency still runs from n0 to n2, at their new places
    assert_eq!(g.deps(), vec![(NodeId(1), NodeId(0))]);
}

#[test]
fn compiled_recipe_skips_destroy_after_device_fails_drain_and_refuses_relaunch() {
    use crate::synapse::device::tests::{mock_api, mock_device, MockLog, MOCK};
    use crate::synapse::ffi::SYN_FAIL;

    let api = mock_api();
    let make_recipe = |name: &str| {
        let mut guard = RecipeGuard::new();
        guard.compile();
        CompiledRecipe::from_handle(
            Arc::clone(&api),
            1usize as SynRecipeHandle,
            guard,
            name.into(),
            "fp".into(),
            false,
        )
        .unwrap()
    };
    MOCK.with(|m| *m.borrow_mut() = MockLog::default());

    // 1. Unlaunched recipe destroys normally on drop even if a device isn't attached.
    let unlaunched = make_recipe("unlaunched");
    drop(unlaunched);
    MOCK.with(|m| assert_eq!(m.borrow().recipe_destroys, 1));

    // 2. Healthy launched recipe destroys normally on drop.
    let mut dev_ok = mock_device(Arc::clone(&api), 0);
    dev_ok.seal_with_shared_workspace(0).unwrap();
    let mut r_ok = make_recipe("healthy");
    r_ok.bind_shared_workspace(&dev_ok).unwrap();
    let prep_ok = r_ok.prepare_launch(&BTreeMap::new()).unwrap();
    r_ok.launch_prepared(&dev_ok, &prep_ok).unwrap();
    drop(r_ok);
    MOCK.with(|m| assert_eq!(m.borrow().recipe_destroys, 2));
    drop(dev_ok);

    // 3. Launched recipe whose device subsequently fails `sync_stream` refuses further
    // launches and skips `synRecipeDestroy` on drop.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(1, SYN_FAIL)];
        *m.borrow_mut() = st;
    });
    let mut dev_bad = mock_device(Arc::clone(&api), 0);
    dev_bad.seal_with_shared_workspace(0).unwrap();
    let mut r_bad = make_recipe("undrained");
    r_bad.bind_shared_workspace(&dev_bad).unwrap();
    let prep_bad = r_bad.prepare_launch(&BTreeMap::new()).unwrap();
    r_bad.launch_prepared(&dev_bad, &prep_bad).unwrap();
    assert!(unsafe { dev_bad.sync_stream(dev_bad.compute_stream()) }.is_err());
    assert!(dev_bad.is_undrained());
    assert!(matches!(
        r_bad.launch_prepared(&dev_bad, &prep_bad),
        Err(SynapseError::Guard(_))
    ));
    drop(r_bad);
    MOCK.with(|m| assert_eq!(m.borrow().recipe_destroys, 0));
    drop(dev_bad);
}
