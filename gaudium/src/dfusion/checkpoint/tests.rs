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
    }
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
    assert_eq!(small.len(), s.learner.size());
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
