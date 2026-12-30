//! Tests of the recipe cache and of the launch bindings.

use std::collections::BTreeMap;
use std::fs;

use super::*;

#[test]
fn launch_binding_guard_catches_unbound_workspace_and_section_aliasing() {
    let t1 = RetrievedTensorDesc {
        name: "in_a".into(),
        tensor_id: 1,
        section_id: 10,
        offset_in_section: 0,
        is_input: true,
        dtype: 2,
        dims: vec![128],
    };
    let t2 = RetrievedTensorDesc {
        name: "in_b".into(),
        tensor_id: 2,
        section_id: 11,
        offset_in_section: 0,
        is_input: true,
        dtype: 2,
        dims: vec![128],
    };
    let t3 = RetrievedTensorDesc {
        name: "arena_slice".into(),
        tensor_id: 3,
        section_id: 10, // same section as t1 at different offset => valid!
        offset_in_section: 4096,
        is_input: true,
        dtype: 2,
        dims: vec![128],
    };

    let mut ok_map = BTreeMap::new();
    ok_map.insert("in_a".into(), 0x1000_0000);
    ok_map.insert("in_b".into(), 0x2000_0000);
    ok_map.insert("arena_slice".into(), 0x1000_1000);
    verify_launch_bindings(
        &[t1.clone(), t2.clone(), t3.clone()],
        &ok_map,
        4096,
        0x9000_0000,
    )
    .unwrap();

    // Missing workspace fails
    assert_eq!(
        verify_launch_bindings(&[t1.clone(), t2.clone(), t3.clone()], &ok_map, 4096, 0),
        Err(BindingViolation::MissingWorkspace { needed: 4096 })
    );

    // Unbound tensor fails
    let mut missing = ok_map.clone();
    missing.remove("in_b");
    assert_eq!(
        verify_launch_bindings(&[t1.clone(), t2.clone(), t3.clone()], &missing, 0, 0),
        Err(BindingViolation::UnboundTensor("in_b".into()))
    );

    // Two distinct persistent sections pointing at the same HBM base fails (synLaunch status 30 guard!)
    let mut aliased = ok_map.clone();
    aliased.insert("in_b".into(), 0x1000_0000);
    assert!(matches!(
        verify_launch_bindings(&[t1.clone(), t2.clone(), t3.clone()], &aliased, 0, 0),
        Err(BindingViolation::DuplicatePersistentSectionAddress { .. })
    ));

    // Address smaller than offset_in_section is rejected instead of underflowing
    let mut underflow = ok_map.clone();
    underflow.insert("arena_slice".into(), 2048);
    assert_eq!(
        verify_launch_bindings(&[t1.clone(), t2.clone(), t3.clone()], &underflow, 0, 0),
        Err(BindingViolation::AddressBeforeSectionOffset {
            tensor_name: "arena_slice".into(),
            addr: 2048,
            offset_in_section: 4096,
        })
    );

    // Same persistent section resolving to two different base addresses is rejected
    let mut split_section = ok_map;
    split_section.insert("arena_slice".into(), 0x3000_1000);
    assert_eq!(
        verify_launch_bindings(&[t1, t2, t3], &split_section, 0, 0),
        Err(BindingViolation::MismatchedSectionBase {
            section: 10,
            first_base: 0x1000_0000,
            second_base: 0x3000_0000,
            tensor_name: "arena_slice".into(),
        })
    );
}

#[test]
fn concurrent_recipe_writers_publish_only_complete_entries() {
    let root = std::env::temp_dir().join(format!("gaudium-publish-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let cache = RecipeCache::at_dir(&root);
    let fp = "0123456789abcdef0123456789abcdef";
    let other = "fedcba9876543210fedcba9876543210";
    let writer = cache.test_compile_lock(fp);

    // A concurrent writer can lock another shard while this one is in use.
    std::thread::scope(|scope| {
        scope.spawn(|| {
            assert!(cache.try_compile_lock(fp).unwrap().is_none());
            let _other_writer = cache.test_compile_lock(other);
        }).join().unwrap();
    });

    // Seed an interrupted publication in this shard. The next publication clears it.
    let stage = root.join(".compile-locks/01.stage");
    fs::create_dir(&stage).unwrap();
    let orphan = stage.join("interrupted");
    fs::write(&orphan, b"partial").unwrap();
    cache.publish(&writer, "step", fp, |path| {
        assert!(!orphan.exists());
        fs::write(path, b"complete")?;
        assert!(cache.lookup_verified("step", fp).is_none());
        Ok(())
    }).unwrap();
    assert!(!stage.exists());

    let published = cache.lookup_verified("step", fp).unwrap();
    assert_eq!(fs::read(&published).unwrap(), b"complete");
    assert!(!cache.contains_verified("step", other));
    let failed = cache.publish(&writer, "step", fp, |path| {
        fs::write(path, b"partial")?;
        Err(std::io::Error::other("interrupted serialization"))
    });
    assert!(failed.is_err());
    assert!(!stage.exists());
    assert!(cache.contains_verified("step", fp));
    assert_eq!(fs::read(&published).unwrap(), b"complete");

    fs::write(&published, b"corrupt").unwrap();
    assert!(!cache.contains_verified("step", fp));
    drop(writer);
    fs::remove_dir_all(root).unwrap();
}
