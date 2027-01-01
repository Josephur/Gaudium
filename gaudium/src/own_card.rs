//! The card of a machine without a card queue (`--own-card-lock`): this process takes a lock of its own and grants
//! itself the card, where a queue would have done both.
//!
//! Only a person can say that a machine has no queue, so nothing here guesses it: without the option a load without a
//! grant is refused ([`refusal`]). With it, every sign of a queue is still a refusal.
use crate::engine::shared::private_dir::PrivateDir;
use crate::media::probe;
use crate::server::{card_state, CardControl, CardState};
use std::ffi::{OsStr, OsString};
use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

pub const FLAG: &str = "--own-card-lock";
pub const ACCEPT_THUNK_FLAG: &str = "--accept-thunk-sha256";
pub const ACCEPT_THUNK_ENV: &str = "GAUDIUM_ACCEPT_THUNK_SHA256";
pub(crate) const OWNER: &str = "GAUDI_CARD_OWNER";
pub(crate) const LOCK_DIR: &str = "GAUDI_CARDLOCK_DIR";
/// What a card queue, or a job that it started, sets.
const QUEUE: [&str; 5] = [OWNER, LOCK_DIR, "GAUDI_LIVE_DIR", "GAUDIUM_LIVE_ROOT", "GAUDIUM_QUEUE_CONFIG"];
/// Names several cards, of which this lock holds one.
const CARDS: [&str; 2] = [crate::engine::multi_card::pci::CARDS_ENV, "IG_PCI"];
/// How long a card that another process just gave back may take until it is free.
const RELEASE: Duration = Duration::from_secs(60);
const PREFIX: &str = "gaudium-card-";

static HELD: OnceLock<Held> = OnceLock::new();

/// Lives as long as the process: the kernel gives the lock back when the process ends, however it does.
struct Held {
    _card: File,
    _dir: PrivateDir,
}

/// What a load without a grant is refused with. `missing`: the variables of a grant that are not set.
pub(crate) fn refusal(missing: &str) -> String {
    format!(
        "no grant for the card: {missing} not set. On a machine with a card queue, start the program through the queue. \
         On a machine without one, where nothing else hands out the card, add {FLAG} in front of the command"
    )
}

/// [`FLAG`] in front of a command that opens no card.
pub fn no_card_command() -> String {
    format!("{FLAG} goes in front of a command that opens the card: --serve, --generate, --embed, --fp8-calibrate, --kv-calibrate, --vision-suite, --nic-selftest <image> or --doctor --on-card <kernel_dir>")
}

/// [`ACCEPT_THUNK_FLAG`] in front of a command that opens no card.
pub fn no_card_thunk_command() -> String {
    format!("{ACCEPT_THUNK_FLAG} goes in front of a command that opens the card: --serve, --generate, --embed, --fp8-calibrate, --kv-calibrate, --vision-suite or a card self-test")
}

fn is_sha256(digest: &str) -> bool {
    digest.len() == 64 && digest.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Validates and merges caller-accepted `libhl-thunk.so` SHA-256 digests from CLI values and [`ACCEPT_THUNK_ENV`].
// TODO(proof #1217): every accepted digest is 64 lowercase hexadecimal characters; malformed input is refused
// and sets nothing.
pub fn parse_thunk_digests(cli: &[String], env: Option<&OsStr>) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut push_list = |source: &str, raw: &str| -> Result<(), String> {
        for part in raw.split(',') {
            if !is_sha256(part) {
                return Err(format!(
                    "{source}: expected 64 lowercase hexadecimal digits (sha256sum /usr/lib/habanalabs/libhl-thunk.so), got {part:?}"
                ));
            }
            if !out.iter().any(|seen| seen == part) {
                out.push(part.to_owned());
            }
        }
        Ok(())
    };
    for value in cli {
        push_list(ACCEPT_THUNK_FLAG, value)?;
    }
    if let Some(raw) = env {
        let text = raw.to_str().ok_or_else(|| format!("{ACCEPT_THUNK_ENV}: value is not UTF-8"))?;
        if !text.is_empty() {
            push_list(ACCEPT_THUNK_ENV, text)?;
        }
    }
    Ok(out)
}

/// Registers validated `libhl-thunk.so` digests from CLI and [`ACCEPT_THUNK_ENV`] with `g2cf-exec`, and installs the
/// merged list into [`ACCEPT_THUNK_ENV`] so Direct workers and child processes inherit it.
/// Call once while the process has one thread, before any vendor library is loaded.
pub fn install_accepted_thunks(cli: &[String]) -> Result<(), String> {
    let digests = parse_thunk_digests(cli, std::env::var_os(ACCEPT_THUNK_ENV).as_deref())?;
    install_parsed_thunks(&digests)
}

/// Installs already-validated `libhl-thunk.so` digests into [`ACCEPT_THUNK_ENV`] and registers them with `g2cf-exec`.
/// Call once while the process has one thread, before any vendor library is loaded.
pub fn install_parsed_thunks(digests: &[String]) -> Result<(), String> {
    if digests.is_empty() {
        return Ok(());
    }
    let joined = digests.join(",");
    // SAFETY: the caller has one thread and no vendor library is loaded yet.
    unsafe { gaudium_base::environment::install(&[(ACCEPT_THUNK_ENV, OsStr::new(&joined))])? };
    register_accepted_thunks(digests)
}

/// Registers any `libhl-thunk.so` digests from [`ACCEPT_THUNK_ENV`] with `g2cf-exec` in a worker or standalone entry
/// point that does not pass through front-option setup.
pub fn accept_env_thunks() -> Result<(), String> {
    let digests = parse_thunk_digests(&[], std::env::var_os(ACCEPT_THUNK_ENV).as_deref())?;
    if digests.is_empty() {
        return Ok(());
    }
    register_accepted_thunks(&digests)
}

fn register_accepted_thunks(digests: &[String]) -> Result<(), String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let refs: Vec<&str> = digests.iter().map(String::as_str).collect();
        g2cf_exec::runtime::accept_thunk_builds(&refs).map_err(|e| format!("{ACCEPT_THUNK_FLAG}: {e}"))?;
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let _ = digests;
    Ok(())
}

/// Refuses a load that names its cards (`--cards`), before anything is taken.
// TODO(proof #1217): a load never opens a card but the one that is locked.
pub fn one_card(named: bool) -> Result<(), String> {
    if named {
        return Err(format!("{FLAG} holds one card, so it does not go together with --cards. Name the card with {}", probe::CARD_CONTROL_ENV));
    }
    Ok(())
}

/// The first sign that this machine or this job has a card queue.
// TODO(proof #1217): any variable of a queue that is set, even to nothing, any installed link and any answer
// but "not found" is a sign.
fn queue_sign(get: impl Fn(&str) -> Option<OsString>, installed: &Path) -> Option<String> {
    if let Some(name) = QUEUE.into_iter().find(|name| get(name).is_some()) {
        return Some(format!("{name} is set"));
    }
    match installed.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => Some(format!("{} cannot be read: {e}", installed.display())),
        Ok(_) => Some(format!("{} is installed", installed.display())),
    }
}

/// The directory whose lock stands for the card of `control`. The control node itself is not held open, because the
/// driver counts who has it.
fn place(control: &CardControl) -> Result<PathBuf, String> {
    match control {
        CardControl::Card => {
            let node = probe::control_node()?.ok_or("no card's control node is on this machine")?;
            let number = gaudium_base::card_node::control_number(&node.file_name().unwrap_or_default().to_string_lossy())
                .ok_or_else(|| format!("{} is not a card's control node", node.display()))?;
            Ok(PathBuf::from(format!("/sys/class/accel/accel{number}/device")))
        }
        CardControl::Scan(file) => file.parent().map(Path::to_path_buf).ok_or_else(|| format!("{} is in no directory", file.display())),
    }
}

// TODO(proof #1217): one process at a time has the lock of a card, and no child of it inherits the lock.
fn lock(place: &Path) -> Result<File, String> {
    let dir = File::open(place).map_err(|e| format!("open {}: {e}", place.display()))?;
    match dir.try_lock() {
        Ok(()) => Ok(dir),
        Err(TryLockError::WouldBlock) => Err(format!("another program that was started with {FLAG} has the card (the lock of {})", place.display())),
        Err(TryLockError::Error(e)) => Err(format!("lock {}: {e}", place.display())),
    }
}

/// Asks the driver, until nobody has the card open. Only a card that is being given back is waited for.
// TODO(proof #1217): a card with an active context, and one whose driver does not answer, is never taken.
fn free(mut ask: impl FnMut() -> Result<CardState, String>, mut pause: impl FnMut(Duration), wait: Duration) -> Result<(), String> {
    const STEP: Duration = Duration::from_millis(250);
    let mut waited = Duration::ZERO;
    loop {
        let state = ask()?;
        if state.free() {
            return Ok(());
        }
        if state.active {
            return Err("another program has the card open".into());
        }
        if waited >= wait {
            return Err(format!("another program gave the card back, but after {} s it is still not free", wait.as_secs()));
        }
        pause(STEP);
        waited += STEP;
    }
}

/// Asks the SDK whether it knows the driver library of this machine, before anything opens the card.
/// Call this only after every environment variable of this start (`take`, `stock_config::supply`) has been installed,
/// because `load_verified_api` loads the vendor libraries via `dlopen`. Signal dispositions are saved and restored
/// around the call so the vendor logger never leaves its crash handler installed in the parent process.
pub fn check_driver_library() -> Result<(), String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let because = |e: String| format!("{FLAG}: {e}");
        crate::signals::kept(|| match g2cf_exec::runtime::collective::nic_card::load_verified_api() {
            Err(e) => unknown_library(&e.to_string()).map_or(Ok(()), Err),
            Ok(_) => Ok(()),
        })
        .map_err(because)?;
    }
    Ok(())
}

/// What the SDK's refusal `why` of a library means for the person at the machine, if it is one.
fn unknown_library(why: &str) -> Option<String> {
    let rest = &why[why.find("unverified lib")?..];
    let reason = if rest.starts_with("unverified libhl-thunk.so") {
        if rest.contains("not accepted by the caller") {
            let digest = rest
                .split_once("SHA-256 ")
                .and_then(|(_, tail)| tail.get(..64))
                .filter(|d| is_sha256(d))
                .unwrap_or("<sha256>");
            format!(
                "The vendor's package compiles this library on each machine, so a new machine can have a build of its \
                 own. Verify that the file comes from your installed habanalabs-thunk package (the digest is the \
                 trust), then pass {ACCEPT_THUNK_FLAG} {digest} or set {ACCEPT_THUNK_ENV}={digest} (docs/upgrading.md)"
            )
        } else if rest.contains("accepted by the caller") {
            "This digest was accepted, but its version text or exported functions do not match the Intel Gaudi SDK \
             release this version of Gaudium was tested with. Install that release (docs/upgrading.md)"
                .into()
        } else {
            format!(
                "The vendor's package compiles this library on each machine, so a new machine can have a build of its \
                 own. Verify the file and pass {ACCEPT_THUNK_FLAG} <sha256> or set {ACCEPT_THUNK_ENV} (docs/upgrading.md)"
            )
        }
    } else {
        "It belongs to another release of the vendor's SDK than this version of Gaudium was tested with. Install that \
         release (docs/upgrading.md)"
            .into()
    };
    Some(format!("the driver library is a build that this version does not know: {rest}. {reason}"))
}

/// Takes the card for this process and all it starts, for the rest of its life. Call it once, while the process has
/// one thread, before anything asks for a grant.
// TODO(proof #1217): the grant is written only by the process that has the lock, on a machine without a sign
// of a queue, after the driver said that nobody has the card open.
pub fn take() -> Result<(), String> {
    take_at(Path::new(crate::live_report::SITE))
}

fn take_at(site: &Path) -> Result<(), String> {
    let because = |e: String| format!("{FLAG}: {e}");
    if let Some(sign) = queue_sign(|name| std::env::var_os(name), site) {
        return Err(because(format!("this machine has a card queue ({sign}). Start the program through it, without {FLAG}")));
    }
    if let Some(name) = CARDS.into_iter().find(|name| std::env::var_os(name).is_some()) {
        return Err(because(format!("it holds one card, but {name} is set. Unset it, and name one card with {}", probe::CARD_CONTROL_ENV)));
    }
    let control = CardControl::from_env();
    let place = place(&control).map_err(because)?;
    let card = lock(&place).map_err(because)?;
    free(|| card_state(&control), std::thread::sleep, RELEASE).map_err(because)?;
    let dir = PrivateDir::new(PREFIX).map_err(|e| because(format!("a directory for the grant: {e}")))?;
    let owner = format!("own/{}", std::process::id());
    write_grant(dir.path(), &owner).map_err(|e| because(format!("write the grant: {e}")))?;
    // SAFETY: the caller has one thread and no vendor library is loaded yet.
    unsafe { gaudium_base::environment::install(&[(OWNER, OsStr::new(&owner)), (LOCK_DIR, dir.path().as_os_str())])? };
    eprintln!("[gaudium] {FLAG}: no card queue, this process holds the lock of the card itself ({})", place.display());
    HELD.set(Held { _card: card, _dir: dir }).map_err(|_| because("taken twice".into()))
}

/// A grant as a queue writes it, which ends with this process.
fn write_grant(dir: &Path, owner: &str) -> std::io::Result<()> {
    std::fs::write(dir.join("holder"), format!("owner={owner}\npid={}\nlease_until={}\nnote={FLAG}\n", std::process::id(), i64::MAX))
}

#[cfg(test)]
#[path = "own_card_tests.rs"]
mod tests;
