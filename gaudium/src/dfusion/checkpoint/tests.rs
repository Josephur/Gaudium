//! Tests of the DFusion checkpoints: resuming, exporting and locking them.

use super::store::suffix;
use super::*;
use crate::dfusion::{
    config::{Arguments, Lock, Source},
    curriculum::LabelCheck,
    model::{Backend, Model},
};
use std::{fs, sync::Arc};
pub(crate) fn binding() -> Binding {
    Binding {
        kind: Backend::DSpine,
        vocab: 200,
        digest: [31; 32],
        needs: None,
    }
}
#[test]
fn a_file_keeps_the_words_of_what_it_needs_and_only_its_digest_decides() {
    let needs = |weights: &str, drafter: &str| Needs { weights: weights.into(), keys: "bf16".into(), drafter: drafter.into() };
    let named = Binding { needs: Some(needs("fp8", "assistant")), ..binding() };
    let old = State::new(binding(), 8).unwrap().encode(false).unwrap();
    let new = State::new(named.clone(), 8).unwrap().encode(false).unwrap();
    assert_eq!((&old[..8], &new[..8]), (&MAGIC[..], &MAGIC_NEEDS[..]));
    // a file of the first versions is still read
    assert_eq!(State::decode(&old).unwrap().binding, binding());
    let read = State::decode(&new).unwrap().binding;
    assert_eq!(read, named);
    assert!(read.fits(&binding()) && !read.fits(&Binding { digest: [32; 32], ..named.clone() }));
    assert!(new.len() - old.len() <= Needs::MAX_BYTES);
    // a name too long to keep leaves the words out
    let long = Binding { needs: Some(needs("fp8", &"x".repeat(200))), ..binding() };
    assert_eq!(State::decode(&State::new(long, 8).unwrap().encode(false).unwrap()).unwrap().binding, binding());

    let (a, b) = (needs("fp8", "assistant"), needs("bf16", ""));
    assert_eq!(a.beside(Some(&b)), "FP8 weights, the drafter assistant");
    assert_eq!(b.beside(Some(&a)), "BF16 weights, no drafter");
    assert_eq!(b.beside(None), "BF16 weights, BF16 cache keys, no drafter");
}
#[test]
fn a_file_whose_drafter_was_moved_gets_the_new_name() {
    let dir = std::env::temp_dir().join(format!("gaudium-dfusion-moved-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let mut a = Arguments::default();
    a.set("--dfusion-file", dir.join("a.dfusion").to_string_lossy().into()).unwrap();
    let o = a.finish().unwrap().unwrap();
    let named = |drafter: &str| Binding {
        needs: Some(Needs { weights: "bf16".into(), keys: "bf16".into(), drafter: drafter.into() }), ..binding()
    };
    for drafter in ["assistant", "moved"] {
        drop(Store::open(&o, named(drafter)).unwrap());
        assert_eq!(read_file(&o.file, o.ram / 2).unwrap().unwrap().binding, named(drafter));
    }
    fs::remove_dir_all(&dir).unwrap();
}
#[test]
fn saved_lock_stops_a_different_shape_and_freeze_stops_all_updates() {
    let mut s = State::new(binding(), 8).unwrap();
    s.pending = Some(s.learner.clone());
    s.promote().unwrap();
    let mut s = State::decode(&s.encode(false).unwrap()).unwrap();
    assert_eq!(s.lock, Lock::Fixed);
    s.pending = Some(Arc::new(Model::new(Backend::DSpine, 16).unwrap()));
    assert!(s.promote().is_err());
    assert_eq!(s.active.as_ref().unwrap().adapter.rank(), 8);
    s.lock = Lock::Open;
    s.promote().unwrap();
    s.lock = Lock::Fixed;
    let mut s = State::decode(&s.encode(false).unwrap()).unwrap();
    assert!(s.rollback_changes_locked_rank());
    assert!(s.rollback(16).is_err());
    assert!(s.rollback);
    assert_eq!(s.active.as_ref().unwrap().adapter.rank(), 16);
    assert_eq!(s.backup.as_ref().unwrap().adapter.rank(), 8);
    s.lock = Lock::Open;
    s.rollback(8).unwrap();
    assert_eq!(s.active.as_ref().unwrap().adapter.rank(), 8);
    s.lock = Lock::Frozen;
    s.pending = s.active.clone();
    assert!(s.promote().is_err());
}
#[test]
fn block_corrections_survive_resume_and_export_without_changing_backend() {
    use super::super::model::{Example, History, Row};
    let mut s = State::new(
        Binding {
            kind: Backend::DFlash2,
            ..binding()
        },
        4,
    )
    .unwrap();
    let mut history = History::default();
    for id in 1..=8 {
        history.push(id);
    }
    let mut row = Row {
        len: 1,
        ..Row::default()
    };
    row.ids[0] = 17;
    let ex = Example {
        history,
        row,
        target: 19,
        position: 2,
        group: 0,
    };
    for _ in 0..24 {
        Arc::make_mut(&mut s.learner).learn(&ex, 0.003).unwrap();
    }
    s.pending = Some(s.learner.clone());
    s.promote().unwrap();
    let full = s.encode(false).unwrap();
    let mut resumed = State::decode(&full).unwrap();
    let exported = State::decode(&s.encode(true).unwrap()).unwrap();
    assert!(exported.readonly && !resumed.readonly);
    assert!(!exported.learner.adapter.has_optimizer());
    assert!(resumed.learner.adapter.has_optimizer());
    assert!(Arc::ptr_eq(
        &resumed.learner,
        resumed.active.as_ref().unwrap()
    ));
    for state in [&resumed, &exported] {
        assert_eq!(state.binding.kind, Backend::DFlash2);
        assert_eq!(
            state
                .active
                .as_ref()
                .unwrap()
                .refine(history, 2, 17)
                .unwrap(),
            19
        );
    }
    for state in [&mut resumed, &mut s] {
        Arc::make_mut(&mut state.learner).learn(&ex, 0.003).unwrap();
    }
    assert_eq!(resumed.encode(false).unwrap(), s.encode(false).unwrap());
}
#[test]
fn full_state_and_inference_only_are_distinct() {
    let mut s = State::new(binding(), 8).unwrap();
    s.pending = Some(s.learner.clone());
    s.promote().unwrap();
    s.metrics.insert(
        "code".into(),
        Stats {
            proposed: 7,
            accepted: 5,
            validation: Some(0.7),
            labels: LabelCheck {
                source: Some(Source::Both),
                matched: 2,
                other: 1,
                unassigned: 1,
            },
            ..Stats::default()
        },
    );
    s.auto_rollbacks = 1;
    s.labelled = 5;
    s.detected = 2;
    s.unassigned = 11;
    s.steps = 117;
    s.evaluated = 33;
    s.lessons = 3;
    let bytes = s.encode(false).unwrap();
    assert_eq!(State::decode(&bytes).unwrap().encode(false).unwrap(), bytes);
    let small = s.encode(true).unwrap();
    assert!(small.len() < bytes.len());
    // (the size that is admitted has room for the words of what the file needs; this one has none)
    assert_eq!(small.len() + Needs::MAX_BYTES, s.learner.size());
    let loaded = State::decode(&small).unwrap();
    assert!(loaded.readonly && loaded.metrics.is_empty() && loaded.steps == 0);
    assert_eq!(
        (
            loaded.auto_rollbacks,
            loaded.labelled,
            loaded.detected,
            loaded.unassigned
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(small, loaded.encode(true).unwrap());
    for n in [0, 1, 9, 50, 70, bytes.len() / 2, bytes.len() - 1] {
        assert!(State::decode(&bytes[..n]).is_err());
    }
    let mut bad = bytes;
    bad[60] ^= 1;
    assert!(State::decode(&bad).is_err());
}
/// A process started by another thread shares the lock's open file until it runs its program.
/// A closed checkpoint must not stay locked for that long.
#[test]
fn a_copy_of_the_lock_in_a_child_process_does_not_outlive_the_store() {
    let dir = std::env::temp_dir().join(format!("gaudium-dfusion-lock-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir(&dir).unwrap();
    let mut a = Arguments::default();
    a.set("--dfusion-file", dir.join("learned.gdf").to_string_lossy().into()).unwrap();
    let o = a.finish().unwrap().unwrap();
    let (store, _) = Store::open(&o, binding()).unwrap();
    let store = store.unwrap();
    let inherited = store.lock.try_clone().unwrap();
    assert!(Store::open(&o, binding()).is_err(), "one writer at a time");
    drop(store);
    let again = Store::open(&o, binding()).expect("the lock ends with its store");
    assert!(Store::open(&o, binding()).is_err(), "the new writer holds it");
    drop((inherited, again));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn atomic_private_exclusive_and_reject_mismatch() {
    let path = std::env::temp_dir().join(format!(
        "dfusion-test-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let mut a = Arguments::default();
    a.set("--dfusion-file", path.to_string_lossy().into())
        .unwrap();
    let o = a.finish().unwrap().unwrap();
    let (file, mut state) = Store::open(&o, binding()).unwrap();
    assert!(Store::open(&o, binding()).is_err());
    state.steps = 27;
    state.pending = Some(state.learner.clone());
    state.promote().unwrap();
    file.as_ref().unwrap().save(&state).unwrap();
    drop(file);
    let mut b = binding();
    b.digest[0] = 1;
    assert!(Store::open(&o, b).is_err());
    let (f, loaded) = Store::open(&o, binding()).unwrap();
    assert_eq!(loaded.steps, 27);
    drop(f);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o077, 0);
    }
    let out = suffix(&path, ".head");
    export(&path, &out).unwrap();
    assert!(export(&path, &out).is_err());
    assert!(inspect(&out).unwrap().contains("\"inference_only\":true"));
    for p in [out, suffix(&path, ".lock"), path] {
        fs::remove_file(p).unwrap()
    }
}

#[cfg(unix)]
#[test]
fn published_checkpoints_stay_successful_after_cleanup_or_directory_sync_fails() {
    use super::store::publication_faults;

    let dir = std::env::temp_dir().join(format!("gaudium-dfusion-publication-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir(&dir).unwrap();
    let path = dir.join("checkpoint.dfusion");
    let out = dir.join("export.dfusion");
    let mut args = Arguments::default();
    args.set("--dfusion-file", path.display().to_string()).unwrap();
    let o = args.finish().unwrap().unwrap();

    let assert_warnings = |warnings: &[String], file: &std::path::Path| {
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        for warning in warnings {
            assert!(warning.contains(&file.display().to_string()) && warning.contains("was published"), "{warning}");
        }
        assert!(warnings[0].contains("temporary cleanup failed: injected failure"), "{warnings:?}");
        assert!(warnings[1].contains("may not survive power loss: injected failure"), "{warnings:?}");
    };

    let (opened, warnings) = publication_faults::run(|| Store::open(&o, binding()));
    let (store, mut state) = opened.unwrap();
    assert_warnings(&warnings, &path);
    assert_eq!(read_file(&path, o.ram / 2).unwrap().unwrap().binding, binding());
    state.steps = 27;
    state.pending = Some(state.learner.clone());
    state.promote().unwrap();
    let (saved, warnings) = publication_faults::run(|| store.unwrap().save(&state));
    saved.unwrap();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("may not survive power loss: injected failure"), "{warnings:?}");
    assert_eq!(read_file(&path, o.ram / 2).unwrap().unwrap().steps, 27);

    let (exported, warnings) = publication_faults::run(|| export(&path, &out));
    exported.unwrap();
    assert_warnings(&warnings, &out);
    assert!(read_file(&out, o.ram / 2).unwrap().unwrap().readonly);

    let bytes = fs::read(&out).unwrap();
    let (duplicate, warnings) = publication_faults::run(|| export(&path, &out));
    assert!(duplicate.unwrap_err().contains("DFusion write"));
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(fs::read(&out).unwrap(), bytes);
    fs::remove_dir_all(dir).unwrap();
}
