//! Load plans a process remembers. A server plans an entry when it starts, again for every context
//! the model screen offers, and once more when it loads the entry; the same question has the same
//! answer as long as nothing the plan reads has changed. Nothing is kept on disk, so another release
//! starts without plans. The worker always plans for itself, and a load whose worker plans another
//! memory is refused.
use super::EngineConfig;
use std::{fmt::Write, path::{Path, PathBuf}, sync::Mutex};

/// The last plans made, newest first, each under everything it was made of, and how many are kept.
pub(crate) struct Plans<T>(Mutex<Vec<(String, T)>>, usize);

impl<T: Clone> Plans<T> {
    /// `kept`: a screen tries about twenty contexts for an entry of a server.
    pub(crate) const fn new(kept: usize) -> Self {
        Self(Mutex::new(Vec::new()), kept)
    }

    /// The plan made of `key` before, or the one `make` gives now. A refusal is not remembered:
    /// what it read may be there the next time. Others may plan while `make` runs.
    // TODO(rusty-bends-overhaul): a plan handed out again was made of an equal key.
    pub(crate) fn get<E>(&self, key: String, make: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
        let last = || self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, plan)) = last().iter().find(|(k, _)| *k == key) {
            return Ok(plan.clone());
        }
        let plan = make()?;
        let mut last = last();
        last.retain(|(k, _)| *k != key);
        last.truncate(self.1.saturating_sub(1));
        last.insert(0, (key, plan.clone()));
        Ok(plan)
    }
}

/// What a plan of `cfg` is made of: the configuration without what belongs to one load of it (its
/// stop, its teardown error, the host memory other prompts hold then), the features on the NIC
/// cores, whether the process serves other models too (a feature this one lacks is left off beside
/// them and refused alone), the size of the card's memory, and the state of every file of the checkpoint, the drafter
/// and the kernels, of the probes and of `files`. The memory that is free on the card is no part of
/// a plan: each load asks for it when it opens the card (`direct_hbm::check_free`).
// TODO(rusty-bends-overhaul): a plan made beside other models is never handed to a load that is alone.
pub(crate) fn made_of(cfg: &EngineConfig, files: &[PathBuf]) -> String {
    use crate::nic::options;
    made_on(cfg, files, &format!("{:?} {} {:?}", options::get(), options::several_models(), super::direct_hbm::limit_opt_for(cfg)))
}

// TODO(rusty-bends-overhaul): no field left out here changes a plan.
fn made_on(cfg: &EngineConfig, files: &[PathBuf], site: &str) -> String {
    let cfg = EngineConfig {
        teardown_err: None,
        load_stop: Default::default(),
        host_cache: None,
        cache_ram_asked: false,
        prefix_ram_reservation: None,
        ple_prefix_reserve: None,
        ..cfg.clone()
    };
    let mut key = format!("{site} {cfg:?}");
    let draft = cfg.spec.as_ref().and_then(|s| s.draft_model());
    for dir in [Some(cfg.model_dir.as_path()), draft, Some(cfg.kernels_dir.as_path())].into_iter().flatten() {
        let _ = write!(key, " {dir:?}");
        if dir.is_file() {
            state(&mut key, dir);
        } else {
            let mut held: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).collect();
            held.sort();
            held.iter().for_each(|f| state(&mut key, f));
        }
    }
    cfg.probes_file
        .iter()
        .chain(cfg.steer_file.iter().map(|s| &s.path))
        .chain(files)
        .for_each(|f| state(&mut key, f));
    key
}

/// A file that changes gets another size or time (a link: the file it leads to).
fn state(key: &mut String, f: &Path) {
    let of = std::fs::metadata(f).map(|m| (m.len(), m.modified().ok())).ok();
    let _ = write!(key, " {:?} {of:?}", f.file_name());
}

#[test]
fn a_plan_is_made_once_for_what_it_was_made_of() {
    let (plans, made) = (Plans::new(64), std::cell::Cell::new(0));
    let get = |key: &str, plan: Result<u64, &'static str>| {
        plans.get(key.into(), || {
            made.set(made.get() + 1);
            plan
        })
    };
    assert_eq!(get("a", Err("no card")), Err("no card"));
    assert_eq!((get("a", Ok(1)), get("a", Ok(9)), get("b", Ok(2))), (Ok(1), Ok(1), Ok(2)));
    assert_eq!(made.get(), 3, "a refusal is asked again, a plan is not");
    for n in 0..64 {
        get(&n.to_string(), Ok(n)).unwrap();
    }
    assert_eq!((get("a", Ok(7)), get("63", Ok(0))), (Ok(7), Ok(63)), "the oldest goes first");
}

#[test]
fn a_load_asks_for_the_plan_of_the_start() {
    let start = EngineConfig::new("/m".into(), "/k".into());
    let load = EngineConfig { teardown_err: Some(Default::default()), ple_prefix_reserve: Some(1), cache_ram_asked: true, ..start.clone() };
    assert_eq!(made_of(&load, &[]), made_of(&start, &[]));
}

#[test]
fn a_plan_made_beside_other_models_is_not_the_plan_of_a_model_alone() {
    use crate::nic::options;
    let cfg = EngineConfig::new("/m".into(), "/k".into());
    let of = |several| options::planned_apart(|| {
        options::set_several_models(several);
        made_of(&cfg, &[])
    });
    assert_ne!(of(true), of(false));
    assert_eq!(of(true), of(true));
}

/// A plan is never handed out after the settings, a file of the checkpoint, the kernels of the
/// release, the features or the card's memory have changed.
#[test]
fn a_change_of_anything_a_plan_reads_asks_for_a_new_one() {
    let root = std::env::temp_dir().join(format!("gaudium-plans-{}", std::process::id()));
    let [model, kernels, tower, steer] = ["model", "kernels", "tower.json", "steer.json"].map(|n| root.join(n));
    for d in [&model, &kernels] {
        std::fs::create_dir_all(d).unwrap();
    }
    let files = [model.join("config.json"), model.join("model-1.safetensors"), model.join("act_scales.txt"), kernels.join("k.o"), tower.clone(), steer.clone()];
    files.iter().for_each(|f| std::fs::write(f, "1").unwrap());
    let mut cfg = EngineConfig::new(model.clone(), kernels.clone());
    cfg.steer_file = Some(crate::steer::Source::new(&steer, None));
    let key = |cfg: &EngineConfig, site: &str| made_on(cfg, std::slice::from_ref(&tower), site);
    let mut seen = vec![key(&cfg, "card")];
    assert_eq!(key(&cfg, "card"), seen[0]);
    // (settings, and the card or the features)
    for other in [
        EngineConfig { max_ctx: 2 * cfg.max_ctx, ..cfg.clone() },
        EngineConfig { prefix_slots: cfg.prefix_slots + 1, ..cfg.clone() },
        EngineConfig { lanes: cfg.lanes + 1, ..cfg.clone() },
        EngineConfig { kernels_dir: model.clone(), ..cfg.clone() },
    ] {
        seen.push(key(&other, "card"));
    }
    seen.push(key(&cfg, "another card"));
    // each file: another size, then the same size written at another time, then a new file
    for f in &files {
        std::fs::write(f, "22").unwrap();
        seen.push(key(&cfg, "card"));
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
        std::fs::File::options().write(true).open(f).unwrap().set_modified(later).unwrap();
        seen.push(key(&cfg, "card"));
    }
    std::fs::write(model.join("model-2.safetensors"), "1").unwrap();
    seen.push(key(&cfg, "card"));
    std::fs::remove_dir_all(&root).unwrap();
    seen.push(key(&cfg, "card"));
    let count = seen.len();
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), count, "two of them share a plan");
}
