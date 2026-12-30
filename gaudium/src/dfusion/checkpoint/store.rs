//! The checkpoint's file: a lock beside it and its atomic replacement.

use super::{binding::Binding, state::State};
use crate::dfusion::config::{Lock, Options, MAX_FILE};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

/// Keep a stable side-file locked across atomic replacement of the data file.
pub(crate) struct Store {
    path: PathBuf,
    pub(super) lock: File,
}

impl Drop for Store {
    // TODO(rusty-bends-overhaul): a checkpoint is locked exactly as long as its store lives.
    fn drop(&mut self) {
        // The lock belongs to the open file, which a process started by another thread shares
        // until it runs its program: closing ours would leave the checkpoint locked until then.
        let _ = self.lock.unlock();
    }
}

fn private() -> OpenOptions {
    let mut o = OpenOptions::new();
    o.write(true);
    #[cfg(unix)]
    o.mode(0o600);
    o
}
pub(super) fn suffix(p: &Path, extra: &str) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(extra);
    s.into()
}
fn parent(p: &Path) -> &Path {
    p.parent()
        .filter(|v| !v.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

pub(in crate::dfusion) fn read_file(path: &Path, max: usize) -> Result<Option<State>, String> {
    let max = max.min(MAX_FILE);
    match fs::symlink_metadata(path) {
        Ok(m) if m.is_file() && m.len() <= max as u64 => (),
        Ok(_) => return Err("expected a regular DFusion file within the memory budget".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    }
    let mut bytes = Vec::new();
    let mut f = File::open(path)
        .map_err(|e| e.to_string())?
        .take(max as u64 + 1);
    f.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    if bytes.len() > max {
        return Err("DFusion file grew during read".into());
    }
    State::decode(&bytes).map(Some)
}

fn persist(path: &Path, bytes: &[u8], exclusive: bool) -> Result<(), String> {
    let tmp = suffix(
        path,
        &format!(
            ".tmp.{}.{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ),
    );
    let mut f = private()
        .create_new(true)
        .open(&tmp)
        .map_err(|e| format!("DFusion create temporary checkpoint: {e}"))?;
    let publish = (|| -> io::Result<()> {
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        if exclusive {
            fs::hard_link(&tmp, path)
        } else {
            fs::rename(&tmp, path)
        }
    })();
    if let Err(e) = publish {
        let _ = fs::remove_file(tmp);
        return Err(format!("DFusion write {}: {e}", path.display()));
    }

    // TODO(rusty-bends-overhaul): once the destination is published, cleanup cannot undo it.
    if exclusive {
        after_publish(path, "temporary cleanup failed", || fs::remove_file(&tmp));
    }
    #[cfg(unix)]
    after_publish(path, "directory sync failed and it may not survive power loss", || {
        File::open(parent(path))?.sync_all()
    });
    Ok(())
}

fn after_publish(path: &Path, why: &str, run: impl FnOnce() -> io::Result<()>) {
    #[cfg(test)]
    let run = || publication_faults::inject().and_then(|()| run());
    if let Err(e) = run() {
        let name = path.display();
        let warning = format_args!("DFusion checkpoint {name} was published, but {why}: {e}");
        #[cfg(test)]
        if publication_faults::capture(&warning) {
            return;
        }
        let _ = writeln!(io::stderr(), "{warning}");
    }
}

#[cfg(test)]
pub(super) mod publication_faults {
    use std::cell::RefCell;

    thread_local! {
        static WARNINGS: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
    }

    pub(super) fn inject() -> std::io::Result<()> {
        if WARNINGS.with(|slot| slot.borrow().is_some()) {
            return Err(std::io::Error::other("injected failure"));
        }
        Ok(())
    }

    pub(super) fn capture(message: &std::fmt::Arguments<'_>) -> bool {
        WARNINGS.with(|slot| {
            let mut slot = slot.borrow_mut();
            let Some(warnings) = slot.as_mut() else { return false };
            warnings.push(message.to_string());
            true
        })
    }

    #[cfg(unix)]
    pub(in crate::dfusion::checkpoint) fn run<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                WARNINGS.with(|slot| slot.borrow_mut().take());
            }
        }

        assert!(WARNINGS.with(|slot| slot.borrow_mut().replace(Vec::new()).is_none()));
        let _reset = Reset;
        let result = f();
        let warnings = WARNINGS.with(|slot| slot.borrow_mut().take().unwrap());
        (result, warnings)
    }
}

impl Store {
    pub fn open(o: &Options, binding: Binding) -> Result<(Option<Self>, State), String> {
        let path = &o.file;
        let limit = (o.ram / 2).min(MAX_FILE);
        if let Some(state) = read_file(path, limit)?.filter(|s| s.readonly) {
            state.check(&binding, o)?;
            if o.lock.is_some_and(|l| l != Lock::Frozen) {
                return Err("an inference-only DFusion export cannot be unlocked".into());
            }
            return Ok((None, state));
        }
        let lock = suffix(path, ".lock");
        if fs::symlink_metadata(&lock).is_ok_and(|s| !s.is_file()) {
            return Err("invalid DFusion lock file".into());
        }
        let file = private()
            .create(true)
            .truncate(false)
            .open(lock)
            .map_err(|e| format!("DFusion lock: {e}"))?;
        file.try_lock()
            .map_err(|e| format!("cannot lock DFusion checkpoint (another writer?): {e}"))?;
        let this = Self {
            path: path.clone(),
            lock: file,
        };
        let state = match read_file(path, limit)? {
            Some(mut s) => {
                s.check(&binding, o)?;
                // (a file of the first versions gets the words at once, and one whose drafter was moved gets
                // the new name: other formats are told from them)
                if !s.readonly && binding.needs.is_some() && s.binding.needs != binding.needs {
                    s.binding.needs = binding.needs;
                    persist(path, &s.encode(false)?, false)?;
                }
                if s.readonly {
                    return Err("DFusion file changed while opening".into());
                }
                s
            }
            None => {
                let mut s = State::new(binding, o.rank)?;
                s.goals = o.goals.clone();
                s.learner.fits(o)?;
                persist(path, &s.encode(false)?, true)?;
                s
            }
        };
        Ok((Some(this), state))
    }
    pub fn save(&self, state: &State) -> Result<(), String> {
        if state.readonly {
            return Err("inference-only DFusion checkpoint".into());
        }
        persist(&self.path, &state.encode(false)?, false)
    }
}
pub fn export(source: &Path, destination: &Path) -> Result<(), String> {
    let s = read_file(source, MAX_FILE)?.ok_or("missing DFusion checkpoint")?;
    let bytes = s.encode(true)?;
    persist(destination, &bytes, true)
}
pub fn inspect(path: &Path) -> Result<String, String> {
    let s = read_file(path, MAX_FILE)?.ok_or("missing DFusion checkpoint")?;
    Ok(format!(
        concat!(
            r#"{{"backend":"{}","inference_only":{},"lock":"{}","rank":{},"#,
            r#""steps":{},"learned":{},"misses":{},"lessons":{},"active":{},"#,
            r#""pending":{},"rollback":{},"promotions":{},"auto_rollbacks":{},"#,
            r#""phase":"{}","active_rank":{},"pending_rank":{},"trials":{},"#,
            r#""head_bytes":{},"trainable_parameters":{},"goals":[{}],"needs":{}}}"#
        ),
        s.binding.kind.id(),
        s.readonly,
        s.lock.name(),
        s.learner.adapter.rank(),
        s.steps,
        s.learned,
        s.misses,
        s.lessons,
        s.active.is_some(),
        s.pending.is_some(),
        s.rollback,
        s.promotions,
        s.auto_rollbacks,
        s.phase(),
        s.active.as_ref().map_or(0, |m| m.adapter.rank()),
        s.pending.as_ref().map_or(0, |m| m.adapter.rank()),
        s.trials,
        s.learner.size(),
        s.learner.adapter.parameters(),
        s.goals_json(),
        s.binding.needs.as_ref().map_or("null".into(), |n| crate::json::quote_json(&n.beside(None)))
    ))
}
