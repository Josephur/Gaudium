//! The prompt rows of `--tap-capture`, written the same way for every family.
//!
//! | tensor | file | written by |
//! |---|---|---|
//! | `steer_prompt` | `steer-<n>.json` | the verdict steering mode auto takes on a prompt (`engine::direct_steer::eval_prompt_verdict`), in the process that has the row |
//! | `prompt_logits` | `logits-<n>.bf16` | the log-probability readout of a request's first token ([`crate::logprobs::LogprobTap`]) |
//!
//! Both rows are on the host already: a capture reads nothing more from a card and moves no engine to
//! another path. Without the option the cost is one look at it per verdict and per request.
//!
//! A file appears complete, under the next free number. One that cannot be written is told in the log
//! and changes no reply, so the reader has to miss it (`tools/steer/dimmer.py` ends there).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::engine::direct_steer::AutoVerdict;
use crate::nic::options::{self, CAPTURE_FLAG};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::steer::SteerPatch;

/// How the process of a Direct engine, which starts with none of the server's options, learns the
/// directory of `steer_prompt`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const DIR: &str = "GAUDIUM_STEER_PROMPT_DIR";

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn steer_dir() -> Option<PathBuf> {
    match &options::get().prompt_capture {
        Some(c) => c.steer.then(|| c.dir.clone()),
        None => std::env::var_os(DIR).filter(|d| !d.is_empty()).map(PathBuf::from),
    }
}

/// Gives the process of a Direct engine the directory, or makes sure it has none.
// TODO(rusty-bends-overhaul): a worker captures prompt rows exactly when its server was asked to.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn hand_to(cmd: &mut gaudium_base::process::Command) {
    match &options::get().prompt_capture {
        Some(c) if c.steer => {
            cmd.env(DIR, &c.dir);
        }
        // (a worker that would not get it anyway keeps its environment as it is)
        _ if std::env::var_os(DIR).is_some() || cmd.get_envs().any(|(k, _)| k == DIR) => {
            cmd.env_remove(DIR);
        }
        _ => {}
    }
}

/// Makes the directory of the capture before anything is loaded, and its path one that every process
/// reads the same way.
pub fn prepare(dir: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir)
        .and_then(|()| dir.canonicalize())
        .map_err(|e| format!("{CAPTURE_FLAG} {}: {e}", dir.display()))
}

/// Writes `bytes` to `<dir>/<stem>-<n>.<ext>`, `n` one above the highest there. Returns `n`.
// TODO(rusty-bends-overhaul): a published file is complete, and none that exists is replaced.
fn publish(dir: &Path, stem: &str, ext: &str, bytes: &[u8]) -> std::io::Result<u64> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let part = dir.join(format!(".{stem}-{}-{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    std::fs::write(&part, bytes)?;
    let number = |name: &str| name.strip_prefix(stem)?.strip_prefix('-')?.strip_suffix(ext)?.strip_suffix('.')?.parse::<u64>().ok();
    let place = || {
        let mut n = 0;
        for entry in std::fs::read_dir(dir)? {
            n = n.max(entry?.file_name().to_str().and_then(number).map_or(0, |n| n + 1));
        }
        loop {
            match std::fs::hard_link(&part, dir.join(format!("{stem}-{n}.{ext}"))) {
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => n += 1,
                done => return done.map(|()| n),
            }
        }
    };
    let placed = place();
    let _ = std::fs::remove_file(&part);
    placed
}

fn tell(what: &str, dir: &Path, done: std::io::Result<u64>) {
    if let Err(e) = done {
        eprintln!("[capture] FAIL {what}: {}: {e}", dir.display());
    }
}

/// The row a verdict was taken on, before any projection, and what was read from it. `norm`: the word of
/// the twin's sum of squares.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn record(patch: &SteerPatch, reading: Option<usize>, row: &[u8], norm: u32, v: &AutoVerdict) -> String {
    format!(
        concat!(
            r#"{{"format":"gaudium-steer-prompt-1","patch":{},"layer":{},"hidden":{},"reading":{},"x":{},"#,
            r#""threshold":{},"norm":{},"armed":{},"dose":{},"row":"{}"}}"#,
        ),
        crate::json::quote_json(&patch.name),
        patch.layers[patch.trigger].layer,
        patch.hidden,
        reading.map_or("null".to_string(), |i| i.to_string()),
        patch.prompt_reading(reading, v.raw_dot),
        patch.prompt_dir(reading).threshold,
        patch.norm(norm),
        v.armed,
        v.dose,
        crate::vision::media::base64_encode(row),
    )
}

/// Writes the row of one verdict, where a capture asks for it.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn steer_prompt(patch: &SteerPatch, reading: Option<usize>, row: &[u8], norm: u32, v: &AutoVerdict) {
    if let Some(dir) = steer_dir() {
        tell(options::STEER_PROMPT, &dir, publish(&dir, "steer", "json", record(patch, reading, row, norm, v).as_bytes()));
    }
}

/// Takes the logits row of a request's first token, and none after it: the readout of one request is
/// shared by all of its runs (a reply resumed after its thinking budget).
#[derive(Clone)]
pub struct FirstRow {
    dir: PathBuf,
    taken: Arc<AtomicBool>,
}

impl FirstRow {
    fn new(dir: PathBuf) -> Self {
        Self { dir, taken: Arc::new(AtomicBool::new(false)) }
    }

    /// For one more request, where a capture asks for it.
    pub(crate) fn asked() -> Option<Self> {
        options::get().prompt_capture.as_ref().filter(|c| c.logits).map(|c| Self::new(c.dir.clone()))
    }

    // TODO(rusty-bends-overhaul): of all rows of a request exactly the first is written.
    pub(crate) fn write(&self, row: impl Iterator<Item = u16>) {
        if !self.taken.swap(true, Ordering::Relaxed) {
            let bytes: Vec<u8> = row.flat_map(u16::to_le_bytes).collect();
            tell(options::PROMPT_LOGITS, &self.dir, publish(&self.dir, "logits", "bf16", &bytes));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logprobs::LogprobTap;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("gaudium-prompt-capture-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        prepare(&dir).unwrap()
    }

    #[test]
    fn a_file_is_numbered_after_the_newest_and_replaces_none() {
        let dir = scratch("numbers");
        std::fs::write(dir.join("steer-6.json"), "old").unwrap();
        std::fs::write(dir.join("steer-x.json"), "other").unwrap();
        assert_eq!(publish(&dir, "logits", "bf16", b"a").unwrap(), 0);
        let mut numbers: Vec<u64> = std::thread::scope(|s| {
            let all: Vec<_> = (0..8u8).map(|i| { let dir = &dir; s.spawn(move || publish(dir, "steer", "json", &[i; 3]).unwrap()) }).collect();
            all.into_iter().map(|t| t.join().unwrap()).collect()
        });
        numbers.sort_unstable();
        assert_eq!(numbers, (7..15).collect::<Vec<_>>());
        assert_eq!(std::fs::read(dir.join("steer-6.json")).unwrap(), b"old");
        assert!(numbers.iter().all(|n| std::fs::read(dir.join(format!("steer-{n}.json"))).unwrap().len() == 3));
        // nothing is left of the files on their way
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 11);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(publish(&dir, "steer", "json", b"x").is_err());
    }

    #[test]
    fn a_request_writes_the_row_of_its_first_token_alone() {
        let dir = scratch("first");
        let tap = |first| LogprobTap { first, ..LogprobTap::new(0) };
        let dev = crate::sampler::SampleParams::default().to_dev(2);
        let one = tap(Some(FirstRow::new(dir.clone())));
        // (another run of the same request has a copy of its readout)
        let resumed = one.clone();
        one.read_row(&[0x3f80, 0x4000], &dev, 1);
        one.read_row(&[1, 2], &dev, 1);
        resumed.read_row(&[3, 4], &dev, 1);
        tap(Some(FirstRow::new(dir.clone()))).read_row_f32(&[1.0, -2.0], &dev, 0);
        tap(None).read_row(&[5, 6], &dev, 1);
        let row = |n: u64| std::fs::read(dir.join(format!("logits-{n}.bf16"))).unwrap();
        assert_eq!((row(0), row(1)), (vec![0x80, 0x3f, 0, 0x40], vec![0x80, 0x3f, 0, 0xc0]));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn a_worker_gets_the_directory_of_its_server_and_no_other() {
        let mut cmd = gaudium_base::process::Command::new("true");
        cmd.env(DIR, "/left/over");
        hand_to(&mut cmd);
        let given: Vec<_> = cmd.get_envs().filter(|(k, _)| *k == DIR).collect();
        assert!(matches!(given[..], [(_, None)]), "{given:?}");
        let mut plain = gaudium_base::process::Command::new("true");
        hand_to(&mut plain);
        assert_eq!(plain.get_envs().count(), 0);
    }
}
