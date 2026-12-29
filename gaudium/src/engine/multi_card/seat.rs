//! Which card an engine of one card runs on, and one such engine per card of an alias.
//!
//! An opener takes the first card its process sees. So the worker of a named card is started through the
//! command `GAUDIUM_CARD_LAUNCH` names, which shows it that card alone. It knows no model.
use super::{pci, rotation::{Door, MAX_CARDS}, users::UsersOverCards, Seat};
use crate::engine::{host_table::Owner, qwen3::Qwen3Config as EngineConfig, GenEngine};
use gaudium_base::process::Command;
use std::{path::{Path, PathBuf}, sync::atomic::{AtomicU64, Ordering}};

/// The command that shows a worker one card: `{pci}` and `{module}` stand for its address and number.
pub const LAUNCH: &str = "GAUDIUM_CARD_LAUNCH";

/// The cards `list` names for a model that runs whole on each: how many copies are served.
// TODO(rusty-bends-overhaul): 1 <= count <= MAX_CARDS, no card twice, and a named card has a launcher.
pub fn count(list: Option<&str>, launch: Option<&str>) -> Result<usize, String> {
    let Some(list) = list else { return Ok(1) };
    let cards = pci::parse_pci_list(list)?;
    if cards.len() > MAX_CARDS {
        return Err(format!("--cards names {} cards, at most {MAX_CARDS} work together", cards.len()));
    }
    match launch.map(str::trim) {
        Some(l) if l.contains("{pci}") || l.contains("{module}") => Ok(cards.len()),
        Some(_) => Err(format!("{LAUNCH} names no card: it needs {{pci}} or {{module}}")),
        None => Err(format!("--cards needs {LAUNCH}, the command that shows a worker one card alone")),
    }
}

/// [`count`] with the launcher of this process.
pub fn served(list: Option<&str>) -> Result<usize, String> {
    count(list, std::env::var(LAUNCH).ok().as_deref())
}

/// [`served`] for a model with the `--cards` list `own`, or none, before its load resolves the same.
pub fn copies(own: Option<&str>) -> Result<usize, String> {
    served(pci::named_cards(own).as_deref()).map_err(|e| match own {
        Some(_) => e,
        None => format!(
            "{e}. The cards are those of {}, which every Direct model without a list of its own takes. To place one model alone, name its cards with --cards <id>=<pci> instead",
            pci::CARDS_ENV
        ),
    })
}

/// `launch` for a card, its words split at blanks.
fn words(launch: &str, pci: &str, module: Option<u8>) -> Result<Vec<String>, String> {
    if launch.contains("{module}") && module.is_none() {
        return Err(format!("card {pci} tells no module number for {LAUNCH}"));
    }
    let module = module.map_or(String::new(), |m| m.to_string());
    Ok(launch.split_whitespace().map(|w| w.replace("{pci}", pci).replace("{module}", &module)).collect())
}

pub(crate) fn launcher_command(launch: &str, pci: &str, module: Option<u8>, own: &Path) -> Result<Command, String> {
    let words = words(launch, pci, module)?;
    let (first, rest) = words.split_first().ok_or_else(|| format!("{LAUNCH} is empty"))?;
    let mut cmd = Command::new(first);
    cmd.args(rest).arg(own);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    cmd.envs(crate::engine::direct_load::packing::child_env());
    Ok(cmd)
}

/// This program as a worker for the load `cfg`, on the card it names.
pub fn program(cfg: &EngineConfig) -> Result<Command, String> {
    program_with(
        cfg,
        std::env::var(LAUNCH).ok().as_deref(),
        |card| {
            let known = pci::resolve_pci_cards(std::slice::from_ref(card))?;
            Ok(known.first().and_then(|c| c.module_id))
        },
        || {
            let mut cmd = crate::child_program::command()?;
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            cmd.envs(crate::engine::direct_load::packing::child_env());
            Ok(cmd)
        },
        crate::child_program::path,
    )
}

fn program_with(
    cfg: &EngineConfig,
    launch: Option<&str>,
    resolve_module: impl FnOnce(&pci::PciAddr) -> Result<Option<u8>, String>,
    own_command: impl FnOnce() -> Result<Command, String>,
    own_path: impl FnOnce() -> Result<PathBuf, String>,
) -> Result<Command, String> {
    let Some(list) = cfg.cards.as_deref() else { return own_command() };
    let of = count(Some(list), launch)?;
    let cards = pci::parse_pci_list(list)?;
    let card = cards
        .get(cfg.card_at.as_ref().map_or(0, |s| s.at))
        .ok_or_else(|| format!("no card {:?} of {of}", cfg.card_at))?;
    let module_id = resolve_module(card)?;
    let launch = launch.ok_or_else(|| format!("{LAUNCH} is not set"))?;
    // (the launcher is a program of its own: /proc/self would be it)
    let own = own_path().map_err(|e| format!("{e} (several cards need the program's file)"))?;
    launcher_command(launch, &card.canonical(), module_id, &own)
}

/// The file in host memory that the cards of a group share. Each card's process gets the same one, with its
/// own number and that of all of them ([`RANK`], [`CARDS`]).
pub const BOARD: &str = "GAUDIUM_CARD_BOARD";
pub const RANK: &str = "GAUDI_CARD_STAGE_RANK";
pub const CARDS: &str = "GAUDI_CARD_WORLD_SIZE";

/// Tells the worker `cmd` of the load `cfg` where it meets the other cards to read prompts with them.
pub fn meet(cmd: &mut Command, cfg: &EngineConfig) {
    if let Some(seat) = &cfg.card_at {
        cmd.env(BOARD, &seat.board).env(RANK, seat.at.to_string()).env(CARDS, cfg.beside().to_string());
    }
}

/// Goes when the cards have it open.
struct BoardFile(PathBuf);

impl BoardFile {
    fn new() -> Self {
        static MADE: AtomicU64 = AtomicU64::new(0);
        let n = MADE.fetch_add(1, Ordering::Relaxed);
        Self(Path::new("/dev/shm").join(format!("gaudium-cards-{}-{n}", std::process::id())))
    }
}

impl Drop for BoardFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Whether `cfg` is to be loaded on more than one card, each with the whole model.
pub fn several(cfg: &EngineConfig) -> Result<bool, String> {
    Ok(cfg.card_at.is_none() && served(cfg.cards.as_deref())? > 1)
}

/// `load` on every card `cfg` names, all at once, as one engine. Fails with the first card that fails,
/// after the others have ended. `host`: what they share in host memory; it goes with their engine.
pub fn on_each(cfg: &EngineConfig, mut host: Option<Box<dyn Owner>>, load: &(dyn Fn(&EngineConfig) -> Result<Box<dyn GenEngine>, String> + Sync)) -> Result<Box<dyn GenEngine>, String> {
    let cards = pci::parse_pci_list(cfg.cards.as_deref().unwrap_or(""))?;
    let board = BoardFile::new();
    let share = host.as_ref().map_or_else(Default::default, |h| h.share());
    let engines: Vec<Result<Box<dyn GenEngine>, String>> = std::thread::scope(|scope| {
        let each: Vec<_> = (0..cards.len())
            .map(|at| {
                let own = EngineConfig { card_at: Some(Seat { at, board: board.0.clone(), host: share.clone() }), ..cfg.clone() };
                scope.spawn(move || load(&own))
            })
            .collect();
        each.into_iter().map(|t| t.join().unwrap_or_else(|_| Err("its load panicked".into()))).collect()
    });
    let engines = engines.into_iter().zip(&cards).map(|(e, card)| e.map_err(|e| format!("card {card}: {e}"))).collect::<Result<Vec<_>, _>>()?;
    let mut all = UsersOverCards::new(engines)?;
    if let Some(mut host) = host.take() {
        host.loaded()?;
        all.keep(host);
    }
    if let Some(door) = Door::open(&board.0)? {
        all = all.with_way(Box::new(move |number| door.make_way(number)));
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    eprintln!(
        "[cards] {} cards, each with the whole model ({:.2} GiB of its memory) and {} of the {} requests at once; a request has the context of one card, {} tokens",
        cards.len(),
        gib(all.hbm_bytes().iter().sum()),
        all.lanes() / cards.len(),
        all.lanes(),
        all.max_ctx(),
    );
    Ok(Box::new(all))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_named_card_needs_a_launcher_that_shows_it_alone() {
        let one = Some("run with m{module} --");
        assert_eq!(count(None, None), Ok(1));
        assert_eq!(count(Some("01:00.0"), one), Ok(1));
        assert_eq!(count(Some("01:00.0,02:00.0"), one), Ok(2));
        assert_eq!(count(Some("01:00.0,02:00.0"), Some("run --only {pci}")), Ok(2));
        assert!(count(Some("01:00.0,02:00.0"), None).unwrap_err().contains(LAUNCH));
        assert!(count(Some("01:00.0"), None).is_err());
        assert!(count(Some("01:00.0"), Some("run")).unwrap_err().contains("names no card"));
        assert!(count(Some("01:00.0,01:00.0"), one).unwrap_err().contains("duplicate"));
        let nine: Vec<String> = (1..10).map(|b| format!("{b:02x}:00.0")).collect();
        assert!(count(Some(&nine.join(",")), one).unwrap_err().contains("at most 8"));
    }

    #[test]
    fn the_launcher_gets_the_card_of_the_worker() {
        let card = pci::PciAddr::parse("01:00.0").unwrap().canonical();
        let at = |launch: &str, module| words(launch, &card, module);
        assert_eq!(at("run  with m{module} --", Some(4)).unwrap(), ["run", "with", "m4", "--"]);
        assert_eq!(at("run {pci}", None).unwrap(), ["run", card.as_str()]);
        assert!(at("run m{module}", None).is_err());
    }

    #[test]
    fn every_card_loads_the_same_and_one_that_fails_fails_all() {
        let seen = std::sync::Mutex::new(Vec::new());
        let cfg = EngineConfig { cards: Some("01:00.0,02:00.0,03:00.0".into()), ..EngineConfig::new(Default::default(), Default::default()) };
        let failed = on_each(&cfg, None, &|own| {
            let seat = own.card_at.clone().unwrap();
            seen.lock().unwrap().push(seat.at);
            match Some(seat.at) {
                _ if own.beside() != 3 => Err("another number of cards".into()),
                Some(1) => Err("no room".into()),
                _ => Ok(super::super::users::tests::echo()),
            }
        });
        assert!(failed.err().unwrap().ends_with(":02:00.0: no room"));
        let mut seen = seen.into_inner().unwrap();
        seen.sort();
        assert_eq!(seen, [0, 1, 2]);
        assert_eq!(on_each(&cfg, None, &|_| Ok(super::super::users::tests::echo())).unwrap().lanes(), 3);
    }

    #[test]
    fn explicit_card_program_passes_card_and_named_child_to_launcher() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("gaudium-seat-program-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let launcher = dir.join("launcher.sh");
        let log = dir.join("launched.txt");
        let worker = dir.join("gaudium-child");
        std::fs::write(&worker, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::write(
            &launcher,
            format!("#!/bin/sh\nprintf '%s\\n' \"$*\" > '{}'\nexit 0\n", log.display()),
        )
        .unwrap();
        std::fs::set_permissions(&launcher, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o755)).unwrap();

        let expected_pci = pci::PciAddr::parse("01:00.0").unwrap().canonical();
        let cfg = EngineConfig {
            cards: Some("01:00.0".into()),
            ..EngineConfig::new(Default::default(), Default::default())
        };
        let template = format!("{} --pci {{pci}} --mod {{module}} --", launcher.display());
        let mut cmd = program_with(
            &cfg,
            Some(&template),
            |card| {
                assert_eq!(card.canonical(), expected_pci);
                Ok(Some(5))
            },
            || unreachable!("explicit card uses launcher"),
            || Ok(worker.clone()),
        )
        .unwrap();
        let status = cmd.arg("--q3-direct-batch-worker").status().unwrap();
        assert!(status.success());
        let got = std::fs::read_to_string(&log).unwrap();
        assert_eq!(
            got.trim(),
            format!("--pci {expected_pci} --mod 5 -- {} --q3-direct-batch-worker", worker.display())
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
