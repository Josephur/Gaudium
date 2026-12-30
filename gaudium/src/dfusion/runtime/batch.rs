//! DFusion for the standalone batch commands.
//!
//! The standalone Direct batch commands own their session until final drain.
//! Collect the same verified labels as HTTP without opening a second device.
use super::*;
use crate::dfusion::Arguments;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

pub(crate) struct BatchTeacher {
    pub(super) runtime: Runtime,
    pub(super) max_ctx: u64,
}

impl BatchTeacher {
    pub(crate) fn open(
        args: Arguments,
        cfg: &EngineConfig,
        tokenizer: Option<Arc<Tokenizer>>,
    ) -> Result<Option<Self>, String> {
        let Some(mut options) = args.finish()? else {
            return Ok(None);
        };
        if options.model.is_some() {
            return Err("--dfusion-model selects a served model and requires --serve".into());
        }
        let backend = crate::dfusion::direct::admit_lanes(&mut options, cfg)?;
        let tok = match tokenizer {
            Some(tok) => tok,
            None => Arc::new(Tokenizer::from_model_dir(&cfg.model_dir).map_err(|e| e.to_string())?),
        };
        let runtime = Runtime::bind(options, cfg, tok, backend, true)?;
        Ok(Some(Self {
            runtime,
            max_ctx: cfg.max_ctx,
        }))
    }

    pub(crate) fn foreground(&self) -> Foreground<'_> {
        self.runtime.foreground()
    }

    // TODO(rusty-bends-overhaul): a batch completion only references its own
    // prompt tail. Never copy unpermitted prompt IDs or retain a long input.
    pub(crate) fn prompt<T: Copy>(&self, ids: &[T], convert: impl Fn(T) -> i32) -> Vec<i32> {
        if self.runtime.shared.options.source.prompts() {
            ids[ids.len().saturating_sub(4096)..]
                .iter()
                .copied()
                .map(convert)
                .collect()
        } else {
            Vec::new()
        }
    }

    pub(crate) fn observe(&self, prompt: &[i32], reply: &[i32]) {
        if let Some(capture) = self.runtime.lane_capture(prompt, Request::text(None)) {
            capture.replies(prompt, std::iter::once(reply));
        }
    }

    pub(crate) fn finish(
        &self,
        mut generate: impl FnMut(Vec<i32>, GenParams) -> Result<GenReport, String>,
    ) -> Result<(), String> {
        self.runtime.finish(&mut Target::Batch {
            max_ctx: self.max_ctx,
            generate: &mut generate,
        })?;
        eprintln!("[DFusion] {}", self.runtime.status());
        Ok(())
    }

    /// Qwen's two batch owners expose the same single-step contract.
    /// Run a lesson in the now-empty first lane, after the input queue drains.
    pub(crate) fn finish_steps(
        &self,
        mut step: impl FnMut(Option<(Vec<i32>, GenParams)>) -> Result<Vec<(usize, GenReport)>, String>,
    ) -> Result<(), String> {
        self.finish(|prompt, params| {
            let mut first = Some((prompt, params));
            loop {
                if crate::signals::term_requested() {
                    return Err("stop requested during DFusion lesson".into());
                }
                let mut done = step(first.take())?;
                match done.as_slice() {
                    [] => continue,
                    [(0, _)] => return Ok(done.pop().unwrap().1),
                    _ => return Err("unexpected Direct batch lesson completion".into()),
                }
            }
        })
    }

    pub(crate) fn output(teacher: Option<&Self>, path: &Path) -> Result<File, String> {
        match teacher {
            Some(t) => checked_output(&t.runtime.shared.options.file, path),
            None => File::create(path).map_err(|e| format!("create {}: {e}", path.display())),
        }
    }
}

// TODO(rusty-bends-overhaul): compare the open descriptor with both
// checkpoint files before truncating, including aliases through links.
fn checked_output(checkpoint: &Path, path: &Path) -> Result<File, String> {
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|e| format!("create {}: {e}", path.display()))?;
    let out = file.metadata().map_err(|e| e.to_string())?;
    let mut lock = checkpoint.as_os_str().to_owned();
    lock.push(".lock");
    for private in [checkpoint, Path::new(&lock)] {
        let meta = match private.metadata() {
            Ok(m) => m,
            Err(e) if private != checkpoint && e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.to_string()),
        };
        if (meta.dev(), meta.ino()) == (out.dev(), out.ino()) {
            return Err(
                "batch output must be separate from the DFusion checkpoint and lock".into(),
            );
        }
    }
    if out.is_file() {
        file.set_len(0).map_err(|e| e.to_string())?;
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn output_cannot_clobber_a_checkpoint_or_lock_via_an_alias() {
        let dir = std::env::temp_dir().join(format!("dfusion-batch-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let checkpoint = dir.join("demo");
        let lock = dir.join("demo.lock");
        let alias = dir.join("alias");
        for p in [&checkpoint, &lock] {
            fs::write(p, b"keep").unwrap();
            fs::hard_link(p, &alias).unwrap();
            assert!(checked_output(&checkpoint, &alias).is_err());
            assert_eq!(fs::read(p).unwrap(), b"keep");
            fs::remove_file(&alias).unwrap();
        }
        fs::write(&alias, b"old").unwrap();
        drop(checked_output(&checkpoint, &alias).unwrap());
        assert_eq!(fs::metadata(&alias).unwrap().len(), 0);
        fs::remove_dir_all(dir).unwrap();
    }
}
