//! Live-directory and card-lock environment resolution, holder-record metadata updates, and
//! device-open lock refusal checks.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use super::*;

/// The live directory the environment names: `GAUDI_LIVE_DIR`, else
/// `<GAUDIUM_LIVE_ROOT>/.cardlock/live`, whether or not it exists and whatever `GAUDI_LIVE` says.
/// The card lock is found from this name, so turning the records off never turns the device-open
/// check off.
fn named_live_dir(get: &dyn Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    get("GAUDI_LIVE_DIR")
        .map(PathBuf::from)
        .or_else(|| get("GAUDIUM_LIVE_ROOT").map(|r| PathBuf::from(r).join(".cardlock").join("live")))
}

/// The directory the live records go to: the named live directory, if it exists; none with
/// `GAUDI_LIVE=0`. This decides the reporter alone, never the card lock.
pub(super) fn live_dir_in(get: &dyn Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    if get("GAUDI_LIVE").as_deref() == Some(std::ffi::OsStr::new("0")) {
        return None;
    }
    named_live_dir(get).filter(|d| d.is_dir())
}

pub(super) fn live_dir_from_env() -> Option<PathBuf> {
    live_dir_in(&|k| env::var_os(k))
}

/// The process's card-lock directory, the one rule both the reporter's note and the device-open
/// check use: none for a card-queue member (the queue writes the holder record and the server
/// waits for its own grant); otherwise `GAUDI_CARDLOCK_DIR`, else the parent of the named live
/// directory when that is named `live` (the lock tool's layout; the `live` directory itself need
/// not exist, and `GAUDI_LIVE=0` does not change the answer).
pub(super) fn card_lock_dir_in(get: &dyn Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    if QUEUE_MEMBER.load(Ordering::Relaxed) {
        return None;
    }
    get("GAUDI_CARDLOCK_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .or_else(|| {
            let dir = named_live_dir(get)?;
            (dir.file_name().and_then(|s| s.to_str()) == Some("live"))
                .then(|| dir.parent().filter(|p| p.is_dir()).map(Path::to_path_buf))
                .flatten()
        })
}

pub(super) fn card_lock_dir_from_env() -> Option<PathBuf> {
    card_lock_dir_in(&|k| env::var_os(k))
}

/// The owner name this process was given (`GAUDI_CARD_OWNER`), if any.
pub(super) fn given_owner() -> Option<String> {
    owner_in(&|k| env::var_os(k))
}

fn owner_in(get: &dyn Fn(&str) -> Option<OsString>) -> Option<String> {
    get("GAUDI_CARD_OWNER").and_then(|v| v.into_string().ok()).filter(|s| !s.is_empty())
}

/// The holder record as the lock directory holds it.
enum Holder {
    /// No record: the file is absent.
    Absent,
    /// A record that could not be read, or is not valid text; read lossily for the message.
    Unreadable(String),
    /// A record read cleanly, as written.
    Clean(String),
}

fn read_holder(path: &Path) -> Holder {
    match fs::read(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Holder::Absent,
        Err(e) => Holder::Unreadable(format!("owner=(unreadable: {e})\n")),
        Ok(bytes) => match String::from_utf8(bytes) {
            Ok(text) => Holder::Clean(text),
            Err(e) => Holder::Unreadable(String::from_utf8_lossy(e.as_bytes()).into_owned()),
        },
    }
}

/// The value of `key` in a record's `key=value` lines.
fn holder_get<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    text.lines().find_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix('=')))
}

/// What the verified rules are asked about a record: (exists, the engine's own, STUCK).
fn holder_facts(h: &Holder, owner: Option<&str>) -> (bool, bool, bool) {
    let (exists, readable, text) = match h {
        Holder::Absent => (false, false, ""),
        Holder::Unreadable(t) => (true, false, t.as_str()),
        Holder::Clean(t) => (true, true, t.as_str()),
    };
    let matches = owner.is_some_and(|o| holder_get(text, "owner") == Some(o));
    let mine = crate::verified::live_holder_mine(readable, owner.is_some(), matches);
    let stuck = holder_get(text, "stuck").is_some_and(|v| !v.is_empty());
    (exists, mine, stuck)
}

/// Rewrites the `note` and `progress` lines of the card lock's holder record (what the dashboard
/// shows) when the verified rules let this engine: the record exists, is its own (read cleanly,
/// naming the owner the process was given) and is not STUCK. Every other line (`since`,
/// `lease_until`, the tool's own keys) stays byte for byte. It runs under the lock tool's meta
/// lock (`<dir>/.meta`, `flock`), so it never lands between the tool's read and write of the
/// record, and never re-creates a record the tool removed; when the meta lock is busy the next
/// write tries again.
pub(super) fn note_holder(dir: &Path, holder: &Path, tmp: &Path, owner: Option<&str>, note: &str, progress: &str) {
    let Ok(meta) = fs::OpenOptions::new().write(true).open(dir.join(".meta")) else {
        return;
    };
    if meta.try_lock().is_err() {
        return;
    }
    let rec = read_holder(holder);
    let (exists, mine, stuck) = holder_facts(&rec, owner);
    if let (true, Holder::Clean(text)) = (crate::verified::live_holder_may_note(exists, mine, stuck), &rec) {
        let mut body = String::new();
        let (mut has_note, mut has_progress) = (false, false);
        for line in text.lines() {
            if line.starts_with("note=") {
                has_note = true;
                body.push_str(&format!("note={note}\n"));
            } else if line.starts_with("progress=") {
                has_progress = true;
                body.push_str(&format!("progress={progress}\n"));
            } else {
                body.push_str(line);
                body.push('\n');
            }
        }
        if !has_note {
            body.push_str(&format!("note={note}\n"));
        }
        if !has_progress {
            body.push_str(&format!("progress={progress}\n"));
        }
        if let Ok(mut f) = fs::File::create(tmp) {
            let ok = f.write_all(body.as_bytes()).is_ok();
            let _ = fs::set_permissions(tmp, fs::Permissions::from_mode(0o666));
            drop(f);
            if ok {
                let _ = fs::rename(tmp, holder);
            } else {
                let _ = fs::remove_file(tmp);
            }
        }
    }
    let _ = meta.unlock();
}

/// Why this engine must not open the card now, or `None` (the verified `live_lock_may_open`):
/// the card lock's holder record is not its own (another owner, no owner given, or a record
/// that cannot be read), or it is STUCK. A card-queue member (the server waits for its own
/// grant) and a process with no lock directory are never refused here.
pub fn card_lock_refusal() -> Option<String> {
    card_lock_refusal_in(&|k| env::var_os(k))
}

pub(super) fn card_lock_refusal_in(get: &dyn Fn(&str) -> Option<OsString>) -> Option<String> {
    let dir = card_lock_dir_in(get)?;
    lock_refusal_in(&dir, owner_in(get).as_deref())
}

pub(super) fn lock_refusal_in(dir: &Path, owner: Option<&str>) -> Option<String> {
    let rec = read_holder(&dir.join("holder"));
    let (exists, mine, stuck) = holder_facts(&rec, owner);
    if crate::verified::live_lock_may_open(exists, mine, stuck) {
        return None;
    }
    let text = match &rec {
        Holder::Absent => "",
        Holder::Unreadable(t) | Holder::Clean(t) => t.as_str(),
    };
    let holder = holder_get(text, "owner").unwrap_or("?");
    let note = holder_get(text, "note").unwrap_or("");
    let me = owner.unwrap_or("no owner (GAUDI_CARD_OWNER is not set)");
    let why = if stuck {
        "the card is marked STUCK: a person decides"
    } else if matches!(rec, Holder::Unreadable(_)) {
        "the holder record cannot be read cleanly"
    } else {
        "it is not this engine's"
    };
    Some(format!(
        "card lock: the card is held by {holder} ({note}); {why}. This engine runs as {me} and does not open the device (run it under `gaudi-card run`, or wait until the lock is free)"
    ))
}
