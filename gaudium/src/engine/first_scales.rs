//! The activation scales of a model that starts with FP8 weights and has no table yet: measured once by the
//! shared calibration (`gaudium --fp8-calibrate`) over texts of our own, and kept beside the checkpoint. A
//! published FP8 file brings no such scales, so whoever has only that file gets a table made from it.
use super::direct_target::DirectTarget;
use super::{direct_left::tell, fp8_graph::WeightPrecision, fp8_pack, EngineConfig, ModelSpec};
#[cfg(test)]
use crate::model_spec::ModelFamily;
use crate::own_files::{clear_left_if, OwnFolder, LOCK};
use gaudium_base::process::{Command, Stdio};
use std::fs;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

/// The texts, each read as one conversation: prose, code in two languages, a question, and the short
/// requests of the probe calibration in five languages. They stay as they are: the task scores in
/// docs/quality.md are those of the tables these texts give.
pub fn texts() -> Vec<(String, String)> {
    let files = [
        ("prose", include_str!("first_scales/prose.txt")),
        ("code", include_str!("first_scales/code.txt")),
        ("script", include_str!("first_scales/script.txt")),
        ("question", "What is the capital of France?"),
    ];
    let mut all: Vec<_> = files.map(|(name, text)| (name.to_string(), text.to_string())).into();
    all.extend((0..5).map(|language| {
        let lines: Vec<_> = (0..20).map(|round| super::insight::calibrate::prompt(round * 8 + language).0).collect();
        (format!("language {}", language + 1), lines.join("\n"))
    }));
    all
}

/// The table a load of `cfg` reads and nobody has made yet; `None`: it needs none, or has it, or one was named.
// TODO(rusty-bends-overhaul): `Some` only for a load that would be refused for want of exactly this file.
fn missing(cfg: &EngineConfig, spec: &ModelSpec) -> Option<PathBuf> {
    let dense = matches!(cfg.precision.of_checkpoint(spec), WeightPrecision::Fp8 | WeightPrecision::Fp8All);
    let path = fp8_pack::act_path_of(cfg);
    let collector = DirectTarget::for_model(spec.family).is_ok_and(DirectTarget::measures_scales);
    (dense && collector && !cfg.fp8_calibrate && fp8_pack::configured_act(cfg).is_none() && !path.exists()).then_some(path)
}

/// The table [`ensure`] has to make for this load first.
pub fn table_to_make(cfg: &EngineConfig) -> Option<PathBuf> {
    missing(cfg, &super::model_spec(&cfg.model_dir).ok()?)
}

/// Whether [`ensure`] has a table to make for this load first.
pub fn needed(cfg: &EngineConfig) -> bool {
    table_to_make(cfg).is_some()
}

/// The context that `gaudium --fp8-calibrate` plans for the built-in first-load texts on `model_dir`.
/// Falls back to `KV_CHUNK` when no tokenizer is present in offline geometry-only fixtures.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn calibration_ctx(model_dir: &Path) -> u64 {
    use super::shared::kv::KV_CHUNK as CHUNK;
    static CTX: super::direct_plans::Plans<u64> = super::direct_plans::Plans::new(16);
    let canon = model_dir.canonicalize().unwrap_or_else(|_| model_dir.to_path_buf());
    let tok_path = if canon.is_file() {
        canon.clone()
    } else {
        canon.join("tokenizer.json")
    };
    let tok_meta = std::fs::metadata(&tok_path)
        .ok()
        .map(|m| (m.len(), m.modified().ok()));
    let key = format!("{} {tok_meta:?}", canon.display());
    CTX.get(key, || {
        let longest = (|| -> Option<u64> {
            let model = crate::model_text::ModelText::open(model_dir).ok()?;
            let tok = model.tokenizer().ok()?;
            let embeds = super::model_spec(model_dir).ok()?.is_embedding;
            let mut max_len = 1u64;
            for (_, text) in texts() {
                let rows = if embeds {
                    model.embedding_ids(&tok, &text).ok()?
                } else {
                    vec![model.request_ids(&tok, &text).ok()?]
                };
                for (ids, _) in rows {
                    max_len = max_len.max(ids.len() as u64);
                }
            }
            Some(max_len)
        })()
        .unwrap_or(1);
        Ok::<_, ()>(CHUNK
            .max(crate::core::budget::ctx_for_prompt(longest))
            .next_multiple_of(CHUNK))
    })
    .unwrap_or(CHUNK)
}

/// Checks the actual one-lane BF16 calibration load that [`ensure`] spawns for `engine`, called `what` in a
/// refusal, against the `capacity` of its card (bytes of memory, `None`: planned without a card), before a
/// first load is accepted or a calibration child is started. Runs under standalone child NIC options
/// (`nic::options::without_options`, `several_models = false`) because the calibration child has none of
/// the taps of its load.
// TODO(rusty-bends-overhaul): a first-load FP8 alias whose standalone BF16 calibration load does
// not fit `capacity` is refused before calibration starts or a trial is accepted, without leaking
// serving NIC options into calibration preflight.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn check_calibration_plan(engine: &EngineConfig, what: &str, capacity: Option<u64>) -> Result<(), super::direct_hbm::Refusal> {
    use super::direct_hbm::Refusal;
    use crate::model_spec::ModelFamily as F;
    crate::nic::options::planned_apart(|| {
        crate::nic::options::without_options(|| {
            crate::nic::options::set_several_models(false);
            let spec = super::model_spec(&engine.model_dir).map_err(Refusal::Other)?;
            let mut cal = EngineConfig::new(engine.model_dir.clone(), engine.kernels_dir.clone());
            cal.max_ctx = calibration_ctx(&engine.model_dir);
            cal.precision = super::fp8_graph::WeightPrecision::Bf16;
            cal.fp8_calibrate = true;
            cal.prefix_slots = 0;
            cal.prompt_store = None;
            cal.park = None;
            cal.probes_file = None;
            cal.steer_file = None;
            cal.weight_patch = None;
            cal.vision_max_patches = 0;
            cal.audio_max_tokens = 0;
            cal.spec = None;
            cal.draft_beside = None;
            cal.lanes = 1;
            cal.kv_dtype = crate::verified::KvDtype::KvBf16;
            cal.kv_fp8_values = None;
            // `ensure` spawns one standalone calibration child via `seat::program`,
            // which selects `cards[card_at.map_or(0, |s| s.at)]` (the first card for a multi-replica
            // alias). Check BF16 calibration against that standalone calibration card's own DRAM
            // rather than the replica-minimum serving capacity.
            let (cal_cards, cal_capacity) = match engine.cards.as_deref() {
                Some(list) => {
                    let parsed = super::multi_card::pci::parse_pci_list(list)
                        .map_err(|e| Refusal::Other(format!("{what}: {e}")))?;
                    let idx = engine.card_at.as_ref().map_or(0, |s| s.at);
                    let first = parsed.get(idx).ok_or_else(|| {
                        Refusal::Other(format!("{what}: no calibration card {idx} of {}", parsed.len()))
                    })?;
                    let single = first.canonical();
                    let dram = if capacity.is_some() && parsed.len() > 1 {
                        super::direct_hbm::card_dram_for(
                            super::direct_hbm::Placement::Pci(&single),
                        )
                        .map_err(|e| Refusal::Other(format!("{what}: {e}")))?
                    } else {
                        capacity
                    };
                    (Some(single), dram)
                }
                None => (None, capacity),
            };
            cal.cards = cal_cards;
            cal.card_at = None;
            let usable = match (
                cal_capacity.map(super::direct_hbm::limit_of),
                engine.hbm_limit_bytes,
            ) {
                (Some(c), Some(u)) => Some(c.min(u)),
                (a, b) => a.or(b),
            };
            cal.hbm_limit_bytes = usable;
            let map_err = |e: String| {
                if super::direct_hbm::is_no_room(&e) {
                    Refusal::Room(format!("{what}: first-load FP8 calibration in BF16 does not fit: {e}"))
                } else {
                    Refusal::Other(format!("{what}: first-load FP8 calibration: {e}"))
                }
            };
            let bytes = match spec.family {
                F::Gemma4 => super::gemma4::direct::calibration_bytes(&cal, usable).map_err(map_err)?,
                F::Qwen3 | F::Qwen35Dense | F::Qwen35Moe => {
                    super::qwen3::direct::serving_bytes(&cal, false).map_err(map_err)?
                }
                F::MuseGlimmer => super::muse_glimmer::direct::serving_bytes_for(&cal, false).map_err(map_err)?,
                F::Qwen4Moe => {
                    let measured = EngineConfig {
                        precision: super::fp8_graph::WeightPrecision::Bf16,
                        fp8_calibrate: false,
                        prefix_slots: 0,
                        ..cal
                    };
                    let mut q4_spec = spec;
                    q4_spec.moe_routed = true;
                    super::qwen4::direct::resolve_formats(&measured, &mut q4_spec).map_err(map_err)?;
                    super::qwen4::direct::Options::TOKEN
                        .verifier_bytes(&q4_spec, &measured, false)
                        .map_err(map_err)?
                }
                _ => return Ok(()),
            };
            if let Some(usable) = usable.filter(|&n| n < bytes) {
                use super::direct_hbm::gib;
                return Err(Refusal::Room(format!(
                    "{what} needs {:.2} GiB of card memory to measure its FP8 activation scales in BF16 (first load), {:.0} MiB more than the {:.2} GiB a load may use. Measure the table once with `gaudium --fp8-calibrate` on a larger card and name it with --fp8-act, or load in BF16.",
                    gib(bytes),
                    ((bytes - usable) as f64 / (1u64 << 20) as f64).ceil(),
                    gib(usable),
                )));
            }
            Ok(())
        })
    })
}

/// How the folder starts that a calibration writes its table into, beside the table's own place.
const MEASURING: &str = ".measuring-scales-";

/// Removes abandoned scratch. A complete output may be the only copy of a table whose
/// publication failed, so keep it unless its final name points to the same inode.
fn clear_calibration_scratch(table: &Path) {
    let Some(dir) = table.parent() else { return };
    clear_left_if(dir, MEASURING, |root| {
        match fs::symlink_metadata(root.join(fp8_pack::ACT_TABLE_FILE)) {
            Ok(candidate) => fs::symlink_metadata(table).is_ok_and(|published| {
                (published.dev(), published.ino()) == (candidate.dev(), candidate.ino())
            }),
            Err(error) => error.kind() == io::ErrorKind::NotFound,
        }
    });
}

/// The folder for the output of one calibration, on the file system of `table`.
// TODO(rusty-bends-overhaul): a load never finds what is in this folder.
fn beside(table: &Path) -> io::Result<OwnFolder> {
    let dir = table.parent().ok_or(io::ErrorKind::InvalidInput)?;
    std::fs::create_dir_all(dir)?;
    clear_calibration_scratch(table);
    let own = OwnFolder::new(dir, MEASURING)?;
    // (the finished table gets its name as a link, so a place without links is told before any card time)
    crate::own_files::check_hard_links(&own.path().join(LOCK), &own.path().join("link"))?;
    Ok(own)
}

/// Where the calibration of `own` writes.
fn output(own: &OwnFolder) -> PathBuf {
    own.path().join(fp8_pack::ACT_TABLE_FILE)
}

/// The calibration of `cfg` by the program `run`, which writes `table`.
pub(crate) fn calibration_command(mut run: Command, cfg: &EngineConfig, flag: &str, h6: &Path, table: &Path) -> Command {
    run.arg("--fp8-calibrate")
        .arg("--model")
        .arg(&cfg.model_dir)
        .arg("--kernels")
        .arg(&cfg.kernels_dir)
        .arg(flag)
        .arg(h6)
        .arg("--out")
        .arg(table);
    // The calibration runs the target in BF16 without a drafter, so the drafter settings of this process
    // stay here.
    // TODO(rusty-bends-overhaul): the calibration child never inherits parent drafter env vars.
    for var in super::step_opts::DRAFTER_ENV_VARS {
        run.env_remove(var);
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    run.envs(super::direct_load::packing::child_env());
    run
}

/// Checks, without a card, that the process that measures the scales of `cfg` finds the images its load opens:
/// those of the staged profile its worker gets (`nic`), else those a worker without one is started on.
// TODO(rusty-bends-overhaul): no calibration is started on images its load refuses.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn check_images(cfg: &EngineConfig, nic: Option<&Path>) -> Result<(), String> {
    let spec = super::model_spec(&cfg.model_dir)?;
    super::direct_worker::preflight_one_lane(&spec, nic).map_err(|why| images_refused(cfg, &spec, nic, &why))
}

/// The staged profile with a NIC image this process was started on, if any. The SDK's plain sessions refuse
/// such a directory, so a load on it opens through the profile, with readers or without.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn own_nic_profile() -> Option<PathBuf> {
    super::direct_owner::staged_profile().filter(|p| super::shared::nic_profile::holds_nic(p))
}

/// Checks, without a card, that a load of one lane opens on the images this process was started on: the
/// Reports MME image where it routes experts (`routed`), else the stock one, alone or in a staged profile.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn check_own_images(routed: bool) -> Result<(), String> {
    check_images_here(routed, own_nic_profile().as_deref())
}

/// [`check_own_images`] of a load that is given the staged profile `nic`, or none: the checks its open in
/// this process makes before it takes the card.
// TODO(rusty-bends-overhaul): passes exactly where the open of such a load accepts the images.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) fn check_images_here(routed: bool, nic: Option<&Path>) -> Result<(), String> {
    use super::{direct_experts::routes::Images, insight::direct::stock};
    match (routed, nic) {
        (true, _) => Images::checked(nic.map(Path::to_path_buf)).and_then(|images| images.check_active()),
        (false, Some(root)) => stock::preflight_active(root),
        (false, None) => g2cf_exec::runtime::stock_sram_preflight(),
    }
    .map_err(|e| e.to_string())
}

/// The refusal of a load whose open in this process does not take the images (`why`), told before its
/// scales are measured: what this program has to be started on.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) fn load_refused(cfg: &EngineConfig, spec: &ModelSpec, nic: Option<&Path>, why: &str) -> String {
    use crate::model_spec::ModelFamily::Qwen4Moe;
    let on = nic.map_or("the firmware images this program was started on".into(), |nic| format!("the profile {}", nic.display()));
    let start = match (nic.map(Path::display), own_nic_profile(), spec.family == Qwen4Moe) {
        (Some(nic), ..) => format!("Name a staged profile of this release and start the program on it, with SCAL_CFG_OVERRIDE_PATH={nic}/config.json and HABANA_SCAL_BIN_PATH={nic}/images and without HABANA_SCAL_DEBUG_BIN_PATH (docs/observatory.md)"),
        // (a load of this model outside --serve takes the profile for BF16 only)
        (_, Some(_), true) => "Start it on the Reports matrix image alone (docs/g2cfirm.md): FP8 weights of this model use a folder that also holds a NIC image only with --serve and --q4-direct-nic".into(),
        _ if spec.is_moe() => "Start it on the Reports matrix image (docs/g2cfirm.md)".into(),
        (_, Some(own), _) => format!("Add --direct-nic {}", own.display()),
        _ => "Start it with the pinned stock-sram.json in SCAL_CFG_OVERRIDE_PATH, or on a staged profile that --direct-nic names".into(),
    };
    format!("{} cannot be loaded on {on}, so its activation scales are not measured either: {why}. {start}", cfg.model_dir.display())
}

/// The refusal of [`check_images`]: what is wrong with the images (`why`), and the option to add.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn images_refused(cfg: &EngineConfig, spec: &ModelSpec, nic: Option<&Path>, why: &str) -> String {
    use crate::model_spec::ModelFamily::Qwen4Moe;
    let add = match (nic, spec.family == Qwen4Moe, spec.is_moe()) {
        (Some(nic), ..) => return format!("the activation scales of {} cannot be measured on the profile {}: {why}. Name a staged profile of this release, or a table with --fp8-act", cfg.model_dir.display(), nic.display()),
        // (a load of this model outside --serve takes the profile for BF16 only)
        (_, true, _) => "Add --q4-direct-nic <profile directory> to --serve, or start the program on the Reports matrix image (docs/g2cfirm.md)",
        (_, _, true) => "Name the directory of the Reports matrix image in GAUDIUM_DIRECT_ROUTED_PROFILE",
        _ => "Add --direct-nic <profile directory>, or name the pinned stock-sram.json in GAUDIUM_DIRECT_STOCK_CONFIG",
    };
    format!("the activation scales of {} cannot be measured on the firmware images this program was started on: {why}. {add}, or a table with --fp8-act", cfg.model_dir.display())
}

/// Makes the table a Direct load of `cfg` is missing, on the card, in a process of its own that has released
/// the card when this returns. Nothing in this process may have the card open. `nic`: the staged profile the
/// load's own worker gets, on which the scales are measured too. `shared`: the card is handed
/// out by a queue this process has no turn of, so nothing is measured and the error says how to do it.
// TODO(rusty-bends-overhaul): no card is opened while `shared`, and the table is there only after a run that ended well.
pub fn ensure(cfg: &EngineConfig, h6: &Path, nic: Option<&Path>, shared: bool) -> Result<(), String> {
    ensure_for(cfg, h6, nic, shared, || Ok(()))
}

/// [`ensure`] for a load with a check of its own (`load`) of what would refuse it after the measurement.
// TODO(rusty-bends-overhaul): no scales are measured for a load that `load` refuses.
pub(super) fn ensure_for(cfg: &EngineConfig, h6: &Path, nic: Option<&Path>, shared: bool, load: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    ensure_by(cfg, h6, nic, shared, || {
        load()?;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        check_images(cfg, nic)?;
        program(cfg)
    })
}

/// [`ensure`] with the program that measures, once its images are checked; the arguments of the calibration
/// are added to it.
pub(super) fn ensure_by(cfg: &EngineConfig, h6: &Path, nic: Option<&Path>, shared: bool, program: impl FnOnce() -> Result<Command, String>) -> Result<(), String> {
    // (a model that cannot be read is refused by the checks of the start, in their order and words)
    let Ok(spec) = super::model_spec(&cfg.model_dir) else { return Ok(()) };
    let Some(table) = missing(cfg, &spec) else { return Ok(()) };
    let (flag, model) = (DirectTarget::for_model(spec.family)?.flag, cfg.model_dir.display());
    let by_hand = format!("gaudium --fp8-calibrate --model {model} --kernels {} {flag} <H6>", cfg.kernels_dir.display());
    if shared {
        return Err(format!("FP8 weights need a table of activation scales, {}, and this server gets its card from a queue: make the table once with `{by_hand}`", table.display()));
    }
    if table.is_symlink() {
        return Err(format!("FP8 weights need a table of activation scales, and {} is a link to a file that is not there: bring the file back or remove the link", table.display()));
    }
    // Verify a physical card (selected PCI card(s) or default card) exists and reports HBM, and
    // validate launcher substitutions (`{module}`) for every selected card before creating a probe
    // file or spawning a calibration child.
    match cfg.cards.as_deref() {
        Some(list) => {
            let (resolved, _) = super::direct_hbm::pci_placement_for(list)?;
            #[cfg(target_os = "linux")]
            super::multi_card::seat::check_launch_for(
                std::env::var(super::multi_card::seat::LAUNCH).ok().as_deref(),
                &resolved,
            )?;
            #[cfg(not(target_os = "linux"))]
            let _ = resolved;
        }
        None => {
            super::direct_hbm::limit_for(cfg)?;
        }
    }
    // (before minutes of card time: the program that measures is one that runs the calibration, and the
    // place takes a file)
    let program = program()?;
    let own = beside(&table).map_err(|e| {
        let dir = table.parent().unwrap_or(&table).display();
        format!("FP8 weights need a table of activation scales and {dir} cannot be written ({e}): make it elsewhere with `{by_hand} --out <file>` and name it with --fp8-act")
    })?;
    tell(format_args!("[gaudium] first start of {model} with FP8 weights: measuring its activation scales. This loads the model once in BF16 and happens only once"));
    let start = std::time::Instant::now();
    let mut run = calibration_command(program, cfg, flag, h6, &output(&own));
    // (the card's setup of the model's own worker, which a server that also runs others names apart)
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let _copy = super::direct_owner::one_lane_environment(&mut run, &spec, nic)?;
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let _ = nic;
    let publication = run_calibration(run, own, &table, &cfg.model_dir, &spec, &by_hand)?;
    tell(format_args!("{}", publication.message(&cfg.model_dir, &table, start.elapsed())));
    Ok(())
}

/// The program that measures the scales of `cfg`: the one its worker is started from, shown the same card.
fn program(cfg: &EngineConfig) -> Result<Command, String> {
    #[cfg(target_os = "linux")]
    {
        super::multi_card::seat::program(&on_its_card(cfg)?)
    }
    #[cfg(not(target_os = "linux"))]
    {
        if cfg.cards.is_some() {
            return Err("--cards needs Linux".into());
        }
        crate::child_program::command()
    }
}

/// `cfg` on the one card its scales are measured on: that of its seat, or the first of an alias that runs a
/// copy on each of several (the card `aliases.rs` checks the BF16 load of the calibration for).
#[cfg(target_os = "linux")]
fn on_its_card(cfg: &EngineConfig) -> Result<EngineConfig, String> {
    let mut one = cfg.clone();
    if let Some(list) = cfg.cards.as_deref() {
        let cards = super::multi_card::pci::parse_pci_list(list)?;
        let at = cfg.card_at.as_ref().map_or(0, |s| s.at);
        let card = cards.get(at).ok_or_else(|| format!("no calibration card {at} of {}", cards.len()))?;
        (one.cards, one.card_at) = (Some(card.canonical()), None);
    }
    Ok(one)
}

/// Runs the calibration `run`, whose `--out` is the [`output`] of `own`, and gives a table that this model's load
/// takes the name `table`. One that another start put there meanwhile stays, and this load uses that.
// TODO(rusty-bends-overhaul): `table` appears only after an exit with success and the check of its load, and a
// file that has the name is never replaced. Success includes a clean teardown: the calibration writes its table
// and ends with 0 only once its Direct load has closed without an error.
fn run_calibration(mut run: Command, own: OwnFolder, table: &Path, model: &Path, spec: &ModelSpec, by_hand: &str) -> Result<Publication, String> {
    // Ordinary loaders use eprintln! before measurement. Give them a live reader even if our
    // log goes away, and drain as they run so a full pipe cannot stall calibration.
    run.stderr(Stdio::piped());
    let mut child = own.spawn(run).map_err(|e| format!("start the FP8 calibration: {e}"))?;
    if let Some(mut log) = child.stderr.take() {
        if io::copy(&mut log, &mut io::stderr()).is_err() {
            let _ = io::copy(&mut log, &mut io::sink());
        }
    }
    let status = match child.wait() {
        Ok(status) => status,
        Err(e) => {
            // (it may still write, so its folder is left to a later start)
            std::mem::forget(own);
            return Err(format!("wait for the FP8 calibration: {e}"));
        }
    };
    let (name, made) = (model.display(), output(&own));
    if !status.success() || !made.is_file() {
        return Err(format!("the FP8 calibration of {name} did not finish ({status}); its messages are above. By hand: `{by_hand}`"));
    }
    let usable = |file: &Path| fp8_pack::check_direct_table(file, model, spec);
    usable(&made).map_err(|e| format!("the FP8 calibration of {name} gave a table that is not kept: {e}. By hand: `{by_hand}`"))?;
    let published = publish(&made, table, usable, |path| fs::File::open(path)?.sync_all());
    let publication = match published {
        Ok(publication) => publication,
        Err(error) => {
            own.keep();
            return Err(format!("publish the activation scales of {name} as {}: {error}. The measured table remains at {}", table.display(), made.display()));
        }
    };
    // (a calibration that outlived its start may have ended since this one began)
    clear_calibration_scratch(table);
    Ok(publication)
}

#[derive(Debug, PartialEq, Eq)]
enum Publication {
    Measured,
    Reused,
}

impl Publication {
    fn message(&self, model: &Path, table: &Path, elapsed: std::time::Duration) -> String {
        match self {
            Self::Measured => format!("[gaudium] activation scales of {} measured in {:.0} s, kept in {}", model.display(), elapsed.as_secs_f64(), table.display()),
            Self::Reused => format!("[gaudium] another start made {} meanwhile: this one uses it", table.display()),
        }
    }
}

// TODO(rusty-bends-overhaul): the candidate's contents are synced before its final name can appear.
fn publish(
    made: &Path,
    table: &Path,
    usable: impl FnOnce(&Path) -> Result<(), String>,
    sync: impl FnOnce(&Path) -> io::Result<()>,
) -> Result<Publication, String> {
    sync(made).map_err(|e| format!("sync the measured table: {e}"))?;
    match fs::hard_link(made, table) {
        Ok(()) => Ok(Publication::Measured),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            usable(table).map_err(|e| format!("a table of activation scales appeared during calibration and stays as it is: {e}"))?;
            Ok(Publication::Reused)
        }
        Err(e) => Err(e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Characters of one text: a request of a few thousand tokens, with several prompt steps in it.
    const LONGEST: usize = 12_000;

    /// The running test in a process of its own, as `mode`. What is added to it is not read as an option.
    fn this_test(variable: &str, mode: &str) -> Command {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.env(variable, mode).args(["--exact", std::thread::current().name().unwrap(), "--nocapture", "--"]);
        cmd
    }

    /// Where a calibration that this process stands for was told to write.
    fn out() -> PathBuf {
        let args: Vec<_> = std::env::args_os().collect();
        assert_eq!(args.iter().filter(|a| *a == "--out").count(), 1);
        let [.., flag, out] = &args[..] else { panic!("no output named") };
        assert_eq!(flag, "--out");
        assert!(!Path::new(out).exists(), "a calibration compares with a table that is there");
        out.into()
    }

    /// Waits for `what`, for a minute at most.
    fn until(what: &str, mut done: impl FnMut() -> bool) {
        let start = std::time::Instant::now();
        while !done() {
            assert!(start.elapsed().as_secs() < 60, "not in time: {what}");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// A table of the 42 layers of [`super::super::gemma4::tests::e4b`]; `rms` tells one from another.
    fn scales(rms: f32) -> String {
        let sites = (0..42).flat_map(|l| fp8_pack::LAYER_SITES.map(|s| format!("L{l}_{s} 2 30 {rms}\n")));
        std::iter::once("# texts: raw\n".to_string()).chain(sites).collect()
    }

    /// A Gemma 4 checkpoint without weights that loads as FP8 and has no table, in a folder `name` of its own.
    fn without_a_table(name: &str) -> (PathBuf, EngineConfig) {
        let dir = std::env::temp_dir().join(format!("gaudium-first-scales-{name}-{}", std::process::id()));
        let model = dir.join("M");
        std::fs::create_dir_all(&model).unwrap();
        let text = r#""hidden_size": 2560, "intermediate_size": 10240, "num_attention_heads": 8,
            "num_key_value_heads": 2, "num_global_key_value_heads": null, "sliding_window": 512,
            "attention_k_eq_v": false, "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 18,
            "max_position_embeddings": 131072"#;
        std::fs::write(model.join("config.json"), super::super::gemma4::tests::spec_json(text, 42, 6)).unwrap();
        let mut cfg = EngineConfig::new(model, "kernels".into());
        cfg.precision = WeightPrecision::Fp8;
        (dir, cfg)
    }

    /// The names beside the table of `cfg`, its own among them.
    fn names_beside(table: &Path) -> Vec<String> {
        let mut all: Vec<_> = std::fs::read_dir(table.parent().unwrap()).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        all.sort();
        all
    }

    #[test]
    fn publication_requires_a_successful_sync_before_linking() {
        let (dir, cfg) = without_a_table("sync");
        let table = cfg.model_dir.join(fp8_pack::ACT_TABLE_FILE);
        let folder = beside(&table).unwrap();
        let made = output(&folder);
        fs::write(&made, scales(1.0)).unwrap();
        let unused = |_: &Path| panic!("no table appeared meanwhile");
        let error = publish(&made, &table, unused, |path| {
            assert_eq!(path, made);
            assert!(!table.exists());
            Err(io::Error::other("sync failed"))
        }).unwrap_err();
        assert!(error.contains("sync failed"), "{error}");
        assert!(!table.exists());
        assert_eq!(fs::read_to_string(&made).unwrap(), scales(1.0));
        assert_eq!(
            publish(&made, &table, unused, |path| {
                assert!(!table.exists());
                fs::File::open(path)?.sync_all()
            }).unwrap(),
            Publication::Measured,
        );
        assert_eq!(fs::read_to_string(&table).unwrap(), scales(1.0));
        drop(folder);
        fs::remove_dir_all(dir).unwrap();
    }

    /// A process of this test stands for each calibration: none opens a card.
    #[test]
    fn a_measured_table_gets_its_name_only_after_a_run_that_ended_well() {
        const CHILD: &str = "GAUDIUM_FIRST_SCALES_OUTPUT_TEST";
        const TABLE: &str = fp8_pack::ACT_TABLE_FILE;
        use std::os::unix::fs::PermissionsExt;
        if let Ok(mode) = std::env::var(CHILD) {
            let (what, table) = mode.split_once(": ").unwrap();
            let table = Path::new(table);
            if what == "start" {
                // (a start that is stopped while its calibration runs)
                let (own, model) = (beside(table).unwrap(), table.with_file_name("M"));
                let mut run = this_test(CHILD, &format!("outlives: {}", table.display()));
                run.arg("--out").arg(output(&own));
                let _ = run_calibration(run, own, table, &model, &super::super::gemma4::tests::e4b(), "by hand");
                panic!("it was not stopped");
            }
            let out = out();
            match what {
                "fails" => {
                    std::fs::write(&out, scales(1.0)).unwrap();
                    std::fs::write(out.with_extension("tmp"), "half").unwrap();
                    std::process::exit(23);
                }
                "nothing" => {}
                "good" => std::fs::write(&out, scales(1.0)).unwrap(),
                "asked" => {
                    let args: Vec<_> = std::env::args().skip_while(|a| a != "--fp8-calibrate").collect();
                    let model = table.parent().unwrap().with_file_name("M");
                    assert_eq!(args[..8], ["--fp8-calibrate", "--model", model.to_str().unwrap(), "--kernels", "kernels", "--g4-direct", "h6", "--out"]);
                    std::fs::write(&out, scales(1.0)).unwrap();
                }
                "foreign" => std::fs::write(&out, scales(1.0).replace("L41_m ", "L42_m ")).unwrap(),
                "late" => {
                    std::fs::write(&out, scales(1.0)).unwrap();
                    std::fs::write(table, scales(2.0)).unwrap();
                }
                "spoiled" => {
                    std::fs::write(&out, scales(1.0)).unwrap();
                    std::fs::write(table, "of someone else").unwrap();
                }
                // (its folder cannot be removed any more)
                "stuck" => {
                    std::fs::write(&out, scales(1.0)).unwrap();
                    std::fs::set_permissions(out.parent().unwrap(), std::fs::Permissions::from_mode(0o555)).unwrap();
                }
                // (meanwhile the calibration of a start that was stopped ends, which leaves its folder)
                "beside another" => {
                    std::mem::forget(OwnFolder::new(table.parent().unwrap(), MEASURING).unwrap());
                    std::fs::write(&out, scales(1.0)).unwrap();
                }
                // (each of two calibrations has written before either ends)
                "3.0" | "4.0" => {
                    std::fs::write(&out, scales(what.parse().unwrap())).unwrap();
                    let written = || std::fs::read_dir(table.parent().unwrap()).unwrap().filter(|e| e.as_ref().unwrap().path().join(TABLE).exists()).count();
                    until("the other calibration has written", || written() == 2 || table.exists());
                }
                "outlives" => {
                    let folder = out.parent().unwrap();
                    std::fs::write(folder.join("started"), "").unwrap();
                    until("the start is over", || folder.join("go on").exists());
                    // (what the calibration does with its output)
                    std::fs::create_dir_all(folder).unwrap();
                    std::fs::write(out.with_extension("tmp"), "half").unwrap();
                }
                other => panic!("{other}"),
            }
            return;
        }

        let (dir, cfg) = without_a_table("output");
        if fp8_pack::configured_act(&cfg).is_some() {
            return std::fs::remove_dir_all(&dir).unwrap(); // (this machine names a table for every load)
        }
        let spec = super::super::model_spec(&cfg.model_dir).unwrap();
        let table = missing(&cfg, &spec).unwrap();
        let child = |what: &str| {
            let mut cmd = this_test(CHILD, &format!("{what}: {}", table.display()));
            // Keep nested test summaries out of the outer harness's result count.
            cmd.stdout(Stdio::null());
            cmd
        };
        let measure = |mut child: Command| {
            let own = beside(&table).unwrap();
            child.arg("--out").arg(output(&own));
            run_calibration(child, own, &table, &cfg.model_dir, &spec, "by hand")
        };
        let run = |what: &str| measure(child(what));
        let read = || std::fs::read_to_string(&table).unwrap();

        for (what, why) in [("fails", "exit status: 23"), ("nothing", "exit status: 0"), ("foreign", "L41_m is missing")] {
            let e = run(what).unwrap_err();
            assert!(e.contains(why) && e.contains("by hand"), "{what}: {e}");
            assert!(needed(&cfg) && names_beside(&table).is_empty(), "{what}: {:?}", names_beside(&table));
        }
        // the whole way, from the arguments of the calibration to the table
        let whole = |what: &str| ensure_by(&cfg, Path::new("h6"), None, false, || Ok(child(what)));
        let e = whole("fails").unwrap_err();
        assert!(e.contains("exit status: 23"), "{e}");
        assert!(needed(&cfg) && names_beside(&table).is_empty());
        whole("asked").unwrap();
        assert_eq!((read(), names_beside(&table)), (scales(1.0), vec![TABLE.to_string()]));
        whole("fails").expect("nothing is measured twice");
        std::fs::remove_file(&table).unwrap();

        // a start is stopped and its calibration goes on: other starts leave its folder alone until it has ended
        let mut start = child("start").spawn().unwrap();
        let mut left = PathBuf::new();
        until("the calibration runs", || {
            left = names_beside(&table).first().map(|name| table.with_file_name(name)).unwrap_or_default();
            left.join("started").exists()
        });
        start.kill().unwrap();
        start.wait().unwrap();
        let used = beside(&table).unwrap();
        assert!(left.join("started").exists() && used.path() != left);
        std::fs::write(left.join("go on"), "").unwrap();
        until("the calibration has ended and its folder is gone", || {
            clear_calibration_scratch(&table);
            !left.exists()
        });
        assert!(needed(&cfg) && names_beside(&table).len() == 1, "{:?}", names_beside(&table));

        // two first starts at once: both end well, with one whole table
        let (both, measure) = (["3.0", "4.0"].map(child), &measure);
        std::thread::scope(|s| {
            let both = both.map(|child| s.spawn(move || measure(child)));
            for measured in both {
                measured.join().unwrap().unwrap();
            }
        });
        assert!([3.0, 4.0].map(scales).contains(&read()));
        assert_eq!(names_beside(&table), [used.path().file_name().unwrap().to_str().unwrap(), TABLE]);
        drop(used);

        // A link error without a racing table also leaves the measured file recoverable.
        let own = beside(&table).unwrap();
        let candidate = output(&own);
        let unavailable = table.with_file_name("missing-dir").join(TABLE);
        let mut calibrated = child("good");
        calibrated.arg("--out").arg(&candidate);
        let error = run_calibration(calibrated, own, &unavailable, &cfg.model_dir, &spec, "by hand").unwrap_err();
        assert!(error.contains(candidate.to_str().unwrap()), "{error}");
        clear_calibration_scratch(&table);
        assert_eq!(fs::read_to_string(&candidate).unwrap(), scales(1.0));
        fs::remove_dir_all(candidate.parent().unwrap()).unwrap();

        // a table that appears meanwhile stays, good or not
        std::fs::remove_file(&table).unwrap();
        let publication = run("late").unwrap();
        assert_eq!(publication, Publication::Reused);
        let message = publication.message(&cfg.model_dir, &table, std::time::Duration::ZERO);
        assert!(message.contains("this one uses it") && !message.contains("measured"), "{message}");
        assert_eq!(read(), scales(2.0));
        assert_eq!(names_beside(&table), [TABLE]);

        std::fs::remove_file(&table).unwrap();
        let error = run("spoiled").unwrap_err();
        assert_eq!(read(), "of someone else");
        clear_calibration_scratch(&table);
        let [recovery, final_name] = names_beside(&table).try_into().unwrap();
        assert_eq!(final_name, TABLE);
        let recovery = table.with_file_name(recovery);
        let candidate = recovery.join(TABLE);
        assert!(error.contains(candidate.to_str().unwrap()), "{error}");
        assert_eq!(std::fs::read_to_string(&candidate).unwrap(), scales(1.0));
        std::fs::remove_dir_all(recovery).unwrap();

        // a published table is a success, whatever becomes of the folder it was written in
        std::fs::remove_file(&table).unwrap();
        run("stuck").unwrap();
        assert_eq!(read(), scales(1.0));
        for name in names_beside(&table).iter().filter(|name| *name != TABLE) {
            std::fs::set_permissions(table.with_file_name(name), std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        clear_calibration_scratch(&table);
        assert_eq!(names_beside(&table), [TABLE]);
        // no later start measures, so this one also removes what was left while it ran
        std::fs::remove_file(&table).unwrap();
        run("beside another").unwrap();
        assert_eq!((read(), names_beside(&table)), (scales(1.0), vec![TABLE.to_string()]));

        // the next load finds the table of a good run and measures nothing
        std::fs::remove_file(&table).unwrap();
        run("good").unwrap();
        assert_eq!((read(), names_beside(&table)), (scales(1.0), vec![TABLE.to_string()]));
        assert!(!needed(&cfg));
        ensure(&cfg, Path::new("h6"), None, false).unwrap();
        assert_eq!(fp8_pack::load_act_table(&table, &spec).unwrap().len(), 4 * 42);
        // each family's own rule for a table that keeps a block in BF16
        std::fs::write(&table, scales(1.0).replace("L2_m 2 ", "L2_m bf16 ")).unwrap();
        let takes = |family| fp8_pack::check_direct_table(&table, &cfg.model_dir, &ModelSpec { family, ..spec.clone() }).is_ok();
        use ModelFamily::*;
        assert_eq!([Gemma4, Qwen35Dense, MuseGlimmer].map(takes), [true, true, false]);
        // a link that leads nowhere is not taken for a free name after minutes of work
        std::fs::remove_file(&table).unwrap();
        std::os::unix::fs::symlink(dir.join("absent"), &table).unwrap();
        assert!(ensure(&cfg, Path::new("h6"), None, false).unwrap_err().contains("link"));
        assert_eq!(names_beside(&table), [TABLE]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn calibration_diagnostics_are_best_effort_when_stderr_breaks() {
        use std::io::Write;
        use std::os::{fd::OwnedFd, unix::net::UnixStream};

        const CHILD: &str = "GAUDIUM_FIRST_SCALES_BROKEN_STDERR_TEST";
        let subprocess = |mode: &str| this_test(CHILD, mode);
        match std::env::var(CHILD).as_deref() {
            Ok(mode @ ("fail" | "missing" | "success" | "malformed" | "legacy" | "reuse")) => {
                // Exercise the actual plan diagnostic without opening a card.
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                crate::engine::qwen4::direct::decode::note_engine(None, &Default::default());
                if mode == "fail" {
                    std::process::exit(23);
                }
                if mode == "success" {
                    eprintln!("{}", "x".repeat(256 * 1024));
                    eprintln!("[loader] done");
                    std::fs::write(out(), scales(1.5)).unwrap();
                    println!("calibration output");
                }
                // (neither says how its texts were framed, which the check of the table tells the log)
                let unmarked = scales(2.5).replace("# texts: raw\n", "");
                if mode == "malformed" {
                    std::fs::write(out(), unmarked.replace("L41_m ", "L42_m ")).unwrap();
                }
                if mode == "legacy" {
                    let out = out();
                    std::fs::write(&out, scales(1.5)).unwrap();
                    std::fs::write(out.parent().unwrap().with_file_name("scales"), unmarked).unwrap();
                }
                if mode == "reuse" {
                    let out = out();
                    let table = out.parent().unwrap().with_file_name(out.file_name().unwrap());
                    fs::write(&out, scales(1.5)).unwrap();
                    fs::write(table, scales(2.5)).unwrap();
                }
                return;
            }
            Ok(mode @ ("open" | "broken")) => {
                if mode == "broken" {
                    let error = io::stderr().write_all(b"check stderr").unwrap_err();
                    assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
                }
                tell(format_args!("[gaudium] first-start calibration diagnostic"));
                let dir = std::env::temp_dir().join(format!("gaudium-calibration-{}", std::process::id()));
                let table = dir.join("scales");
                let spec = super::super::gemma4::tests::e4b();
                let attempt = |mode| {
                    let (own, mut child) = (beside(&table).unwrap(), subprocess(mode));
                    child.arg("--out").arg(output(&own));
                    run_calibration(child, own, &table, &dir, &spec, "calibrate")
                };
                let failure = attempt("fail").unwrap_err();
                assert!(failure.contains("exit status: 23"), "{failure}");
                assert!(!table.exists());
                let missing = attempt("missing").unwrap_err();
                assert!(missing.contains("exit status: 0"), "{missing}");
                assert!(attempt("malformed").unwrap_err().contains("L41_m is missing"));
                attempt("success").unwrap();
                assert_eq!(std::fs::read_to_string(&table).unwrap(), scales(1.5));
                std::fs::remove_file(&table).unwrap();
                attempt("legacy").unwrap();
                assert!(std::fs::read_to_string(&table).unwrap().starts_with("L0_h 2 30 2.5"));
                std::fs::remove_dir_all(dir).unwrap();
                // the whole way, with the notices before and after the measuring
                let (dir, cfg) = without_a_table("log");
                ensure_by(&cfg, Path::new("h6"), None, false, || Ok(subprocess("success"))).unwrap();
                assert!(!needed(&cfg));
                let table = fp8_pack::act_path_of(&cfg);
                fs::remove_file(&table).unwrap();
                ensure_by(&cfg, Path::new("h6"), None, false, || Ok(subprocess("reuse"))).unwrap();
                assert_eq!(fs::read_to_string(table).unwrap(), scales(2.5));
                std::fs::remove_dir_all(dir).unwrap();
                return;
            }
            _ => {}
        }

        let normal = subprocess("open").output().unwrap();
        assert!(normal.status.success(), "{}", String::from_utf8_lossy(&normal.stdout));
        let log = String::from_utf8(normal.stderr).unwrap();
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        assert!(log.contains("Qwen4 Direct engine"));
        assert!(log.contains("[loader] done"));
        assert_eq!(log.matches("does not say how its texts were framed").count(), 2);
        assert_eq!(log.matches("measured in ").count(), 1);
        assert_eq!(log.matches("this one uses it").count(), 1);
        let (writer, reader) = UnixStream::pair().unwrap();
        drop(reader);
        let broken = subprocess("broken").stderr(Stdio::from(OwnedFd::from(writer))).output().unwrap();
        assert!(broken.status.success(), "{broken:?}");
        for output in [normal.stdout, broken.stdout] {
            assert!(String::from_utf8_lossy(&output).contains("calibration output"));
        }
    }

    /// Another text gives another table, and the task scores of the FP8 formats have to be measured again.
    #[test]
    fn the_texts_are_those_the_judged_tables_were_measured_on() {
        let all: String = texts().into_iter().map(|(name, text)| format!("{name}\n{text}\n")).collect();
        assert_eq!(crate::synapse::recipe_cache::sha256_hex(all.as_bytes()), "2d1bcefcb81efc967f72fcf4048d9db7eebb9a8ae2a01969daffd57f0f3aa6f5");
    }

    #[test]
    fn the_texts_are_several_kinds_and_none_is_too_long() {
        let all = texts();
        assert_eq!(all.len(), 9);
        assert!(all.iter().all(|(_, t)| !t.trim().is_empty() && t.chars().count() <= LONGEST));
        let names: std::collections::BTreeSet<_> = all.iter().map(|(n, _)| n).collect();
        let kinds: std::collections::BTreeSet<_> = all.iter().map(|(_, t)| t).collect();
        assert_eq!((names.len(), kinds.len()), (9, 9));
    }

    #[test]
    fn only_a_load_that_has_no_table_and_needs_one_measures() {
        let dir = std::env::temp_dir().join(format!("gaudium-first-scales-{}", std::process::id()));
        let mut cfg = EngineConfig::new(dir.join("M"), PathBuf::new());
        let spec = |family, fp8_quantized| ModelSpec { family, fp8_quantized, ..super::super::gemma4::tests::e4b() };
        use {ModelFamily::*, WeightPrecision::*};
        let needs = |cfg: &EngineConfig, family, file| missing(cfg, &spec(family, file)).is_some();
        if fp8_pack::configured_act(&cfg).is_some() {
            return; // (this machine names a table for every load)
        }
        for family in [Qwen3, Qwen35Dense, Qwen35Moe, MuseGlimmer, Gemma4] {
            // an FP8 file loads as FP8 unasked, a BF16 one does not
            cfg.precision = Auto;
            assert!(needs(&cfg, family, true) && !needs(&cfg, family, false), "{family:?}");
            for (precision, needed) in [(Fp8, true), (Fp8All, true), (Bf16, false), (Lbf16, false)] {
                cfg.precision = precision;
                assert_eq!(needs(&cfg, family, true), needed, "{family:?} {precision:?}");
            }
        }
        // the experts of Qwen4 scale their rows as they run
        for (precision, needed) in [(Auto, false), (Fp8, false), (HybridMoeFp8, false), (Fp8All, true)] {
            cfg.precision = precision;
            assert_eq!(needs(&cfg, Qwen4Moe, true), needed, "{precision:?}");
            assert!(!needs(&cfg, Inkling2, false));
            assert!(!needs(&cfg, NemoChonk, false));
        }
        cfg.precision = Fp8;
        cfg.fp8_calibrate = true;
        assert!(!needs(&cfg, Gemma4, true), "a calibration does not start another");
        cfg.fp8_calibrate = false;
        let table = fp8_pack::act_path_of(&cfg);
        std::fs::create_dir_all(table.parent().unwrap()).unwrap();
        std::fs::write(&table, "").unwrap();
        assert!(!needs(&cfg, Gemma4, true), "it has one");
        std::fs::remove_file(&table).unwrap();
        cfg.fp8_act = Some("named".into());
        assert!(!needs(&cfg, Gemma4, true), "one was named");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_server_with_a_card_queue_is_told_the_command_and_opens_nothing() {
        let (dir, mut cfg) = without_a_table("shared");
        let model = std::mem::replace(&mut cfg.model_dir, dir.join("absent"));
        ensure(&cfg, Path::new("h6"), None, true).expect("the load names the missing model");
        cfg = EngineConfig::new(model, "kernels".into());
        ensure(&cfg, Path::new("h6"), None, true).unwrap();
        cfg.precision = WeightPrecision::Fp8All;
        if fp8_pack::configured_act(&cfg).is_none() {
            let e = ensure(&cfg, Path::new("h6"), None, true).unwrap_err();
            assert!(e.contains("--fp8-calibrate") && e.contains("--g4-direct") && e.contains("queue"), "{e}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn ensure_refuses_missing_pci_card_before_probe_or_spawn() {
        use super::super::direct_hbm::{with_test_probes, TestFixture, TEST_CARD_BYTES};
        use super::super::multi_card::pci::PciAddr;

        let (dir, mut cfg) = without_a_table("pci");
        cfg.precision = WeightPrecision::Fp8All;
        cfg.cards = Some("09:00.0".into());
        if fp8_pack::configured_act(&cfg).is_none() {
            let fixture = TestFixture::from_cards(
                &[("01:00.0", 0, Some(TEST_CARD_BYTES))],
                Err("ambiguous default control".into()),
            );
            let miss = PciAddr::parse("09:00.0").unwrap().canonical();
            let err = with_test_probes(fixture, || ensure(&cfg, Path::new("h6"), None, false)).unwrap_err();
            assert!(err.contains(&miss) && err.contains("not found"), "{err}");

            // Cardless default host (`cards = None`, `default_control = Ok(None)`): live
            // calibration refuses before probe creation or spawn, while offline Gemma 4
            // `calibration_bytes(..., None)` still succeeds.
            let mut default_cfg = cfg.clone();
            default_cfg.cards = None;
            let cardless = TestFixture::from_cards(&[], Ok(None));
            with_test_probes(cardless, || {
                let err_ensure = ensure(&default_cfg, Path::new("h6"), None, false).unwrap_err();
                assert!(
                    err_ensure.contains("no card is on this machine"),
                    "ensure must refuse cardless default host: {err_ensure}"
                );
                let mut cal = EngineConfig::new(default_cfg.model_dir.clone(), PathBuf::new());
                cal.precision = WeightPrecision::Bf16;
                cal.fp8_calibrate = true;
                cal.prefix_slots = 0;
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    assert!(
                        super::super::gemma4::direct::calibration_bytes(&cal, None).is_ok(),
                        "offline calibration_bytes must stay cardless-compatible"
                    );
                    let err_cal = super::super::gemma4::direct::calibrate(&cal, Path::new("h6"), None)
                        .err()
                        .expect("live calibrate must refuse cardless host");
                    assert!(err_cal.contains("no card is on this machine"), "{err_cal}");
                }
            });
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn calibration_command_uses_selected_pci_card_and_drops_parent_card_env() {
        use super::super::multi_card::pci::{CardDeviceInfo, PciAddr};

        let mut cfg = EngineConfig::new("model".into(), "kernels".into());
        cfg.cards = Some("02:00.0".into());
        let card_b = PciAddr::parse("02:00.0").unwrap().canonical();
        let own = || std::env::current_exe().map_err(|e| e.to_string());
        let resolve = |requested: &[PciAddr]| -> Result<Vec<CardDeviceInfo>, String> {
            Ok(requested
                .iter()
                .map(|pci| CardDeviceInfo {
                    pci: pci.clone(),
                    accel_index: 1,
                    module_id: Some(1),
                    compute_node: PathBuf::from("/dev/accel/accel1"),
                    control_node: PathBuf::from("/dev/accel/accel_controlD1"),
                })
                .collect())
        };
        let command = |cfg: &EngineConfig| {
            let one = on_its_card(cfg).unwrap();
            let program = super::super::multi_card::seat::program_with(&one, Some("card-launcher --only {pci} --"), own, &resolve).unwrap();
            calibration_command(program, cfg, "--g4-direct", Path::new("h6"), Path::new("scales.txt"))
        };
        let cmd = command(&cfg);
        assert_eq!(cmd.get_program(), "card-launcher");
        let args: Vec<String> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(args.iter().any(|a| a == &card_b), "expected {card_b} in {args:?}");
        assert!(args.iter().any(|a| a == "--fp8-calibrate"), "{args:?}");
        let cards = ["GAUDIUM_CARDS", crate::media::probe::CARD_CONTROL_ENV, crate::media::probe::ACCEL_INDEX_ENV];
        for &key in cards.iter().chain(super::super::step_opts::DRAFTER_ENV_VARS) {
            assert!(
                cmd.get_envs().any(|(k, v)| k == key && v.is_none()),
                "expected {key} removed from calibration command"
            );
        }

        // Server multi-replica alias: calibration intentionally runs on the first selected card.
        let card_a = PciAddr::parse("01:00.0").unwrap().canonical();
        let mut multi = cfg.clone();
        multi.cards = Some("01:00.0,02:00.0".into());
        let multi_cmd = command(&multi);
        let multi_args: Vec<String> = multi_cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(multi_args.iter().any(|a| a == &card_a), "expected first card {card_a} in {multi_args:?}");
    }
}
