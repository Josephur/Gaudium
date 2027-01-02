//! Select owners by the exact served ID. Two IDs may share a checkpoint
//! and have different capabilities. Every live text alias requires an owner.
use super::super::{engine_config_of, served_max_ctx, CardQueueConfig, ServerConfig};
use super::{GenEngine, Qwen3Config, KV_CHUNK};
use crate::{engine::direct_beside::Beside, model_spec::ModelFamily};
#[cfg(test)]
use super::WeightPrecision;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

pub(in crate::server) type Routes = BTreeMap<String, Route>;

/// A family shares authenticated files, never a model or a card owner.
#[derive(Clone)]
pub struct DirectAliases<'a> {
    pub ids: &'a [String],
    pub h6: PathBuf,
    pub profile: Option<PathBuf>,
}

/// Shared Direct defaults for text aliases added after CLI selection (such as
/// model-registry additions): a common H6 override (`--h6` / `GAUDIUM_H6`), the
/// shared stock-firmware NIC profile (`--direct-nic`), Qwen4's own Reports profile,
/// and server-wide card/transport defaults.
#[derive(Clone, Default)]
pub struct DirectDefaults {
    pub h6: Option<PathBuf>,
    pub stock_nic: Option<PathBuf>,
    pub q4_nic: Option<PathBuf>,
    pub cards: Option<String>,
    pub nemochonk_transport: Option<crate::engine::nemochonk::cards::transport::TransportConfig>,
}

impl DirectDefaults {
    pub fn from_env() -> Self {
        Self {
            h6: crate::engine::direct_target::default_h6(),
            ..Self::default()
        }
    }
}

use crate::engine::direct_target::{DirectTarget, FAMILIES};

fn check_profile_dir(profile: Option<&std::path::Path>) -> Result<(), String> {
    if profile.is_some_and(|p| !p.is_absolute() || !p.is_dir()) {
        return Err("Direct NIC profile must be an absolute directory".into());
    }
    Ok(())
}

/// The card queue hands out one card.
pub(in crate::server) const ONE_QUEUE: &str = "a model on several cards (--cards, GAUDIUM_CARDS or IG_PCI) cannot wait in the card queue, which grants one card";

/// Something of each of [`FAMILIES`].
pub type PerFamily<T> = [T; FAMILIES.len()];

/// `beside`: what several lanes have beside their context.
pub(in crate::server) enum Route {
    DSpine {
        h6: PathBuf,
        profile: Option<PathBuf>,
        bytes: u64,
        images: bool,
    },
    Q3Batch {
        h6: PathBuf,
        profile: Option<PathBuf>,
        bytes: u64,
        beside: Option<Beside>,
    },
    /// One Qwen4 lane: the block verifier, with DFlash2, a DFusion seed or no drafter.
    Qwen4 {
        h6: PathBuf,
        profile: Option<PathBuf>,
        bytes: u64,
    },
    Q4Batch {
        h6: PathBuf,
        /// The images the worker runs on; `None` keeps the ones of this process.
        profile: Option<PathBuf>,
        bytes: u64,
        beside: Option<Beside>,
    },
    Glimmer {
        h6: PathBuf,
        profile: Option<PathBuf>,
        bytes: u64,
        beside: Option<Beside>,
    },
    /// One Gemma 4 lane, with the taps' staged NIC profile.
    Gemma4 {
        h6: PathBuf,
        profile: Option<PathBuf>,
        bytes: u64,
        beside: Option<Beside>,
    },
    /// Inkling 2, with the folder of its images where the taps' own is among them.
    Inkling2 {
        h6: PathBuf,
        profile: Option<PathBuf>,
        bytes: u64,
    },
    /// NemoChonk (`1..=N` cards selected by PCI address), planned by measured bytes per card.
    NemoChonk {
        alias: String,
        h6: PathBuf,
        profile: Option<PathBuf>,
        /// Peak HBM bytes across all stages.
        bytes: u64,
        /// Per-card HBM bytes for each stage `0..N`.
        per_card_bytes: Vec<u64>,
        /// Per-card usable Direct-SCAL HBM budget for each stage `0..N` (from each card's own
        /// probed DRAM minus `SCAL_OVERHEAD`).
        per_card_usable: Vec<u64>,
        formats: crate::engine::nemochonk::cards::stage_loader::StageFormats,
        cards: Vec<crate::engine::nemochonk::cards::pci::PciAddr>,
        transport: crate::engine::nemochonk::cards::transport::TransportKind,
        /// See [`Route::options_off`].
        options_off: Vec<crate::nic::options::Unavailable>,
    },
    /// A model no load of these settings can serve, and why. The server refuses its requests and
    /// serves the others.
    Refused(String),
}

impl Route {
    /// The route of `id` over the card memory of its plan. A plan the planner refused for its size
    /// refuses this model alone. Any other failure is of the options or the checkpoint, and ends
    /// the start.
    // TODO(proof #1217): Refused iff the plan's error is one of `direct_hbm::no_room`.
    pub(in crate::server) fn planned<T>(id: &str, plan: Result<T, String>, route: impl FnOnce(T) -> Self) -> Result<Self, String> {
        match plan.map_err(|e| format!("Direct alias {id}: {e}")) {
            Ok(plan) => Ok(route(plan)),
            Err(e) if crate::engine::direct_hbm::is_no_room(&e) => Ok(Self::Refused(e)),
            Err(e) => Err(e),
        }
    }

    /// The device memory this owner allocates, refused when a load may plan less on a card
    /// stating `capacity` bytes (`direct_hbm::limit_of`, the limit the load itself has).
    // TODO(proof #1217): a plan passes here exactly when `direct_hbm::check_free` lets the
    // load plan it, and a refused plan holds no kept prompt position (`direct_prefix::fit_kept`).
    fn fits(&self, id: &str, capacity: Option<u64>) -> Result<u64, String> {
        // A split multi-card NemoChonk placement checks each stage against its own card's usable
        // HBM budget, so a valid placement across unequal cards (e.g. 60 + 20 GiB on 96 + 48 GiB)
        // is not refused by comparing the largest stage to the smallest card.
        if let Self::NemoChonk { bytes, per_card_bytes, per_card_usable, cards, .. } = self {
            if !per_card_bytes.is_empty() && per_card_bytes.len() == per_card_usable.len() {
                for (i, (&stage_bytes, &stage_usable)) in per_card_bytes.iter().zip(per_card_usable).enumerate() {
                    let usable = if per_card_bytes.len() == 1 {
                        capacity
                            .map(crate::engine::direct_hbm::limit_of)
                            .map_or(stage_usable, |c| stage_usable.min(c))
                    } else {
                        stage_usable
                    };
                    if stage_bytes > usable {
                        use crate::engine::direct_hbm::gib;
                        let card = cards.get(i).map(|c| format!(" on card {c}")).unwrap_or_default();
                        return Err(format!(
                            "{id} stage {i}{card} needs {:.2} GiB of card memory with these settings, {:.0} MiB more than the {:.2} GiB a load may use. Choose a smaller context, or leave out its images or its drafter.",
                            gib(stage_bytes), ((stage_bytes - usable) as f64 / (1u64 << 20) as f64).ceil(), gib(usable)
                        ));
                    }
                }
                return Ok(*bytes);
            }
        }
        let bytes = match self {
            Self::Refused(why) => return Err(why.clone()),
            Self::Qwen4 { bytes, .. } | Self::Q4Batch { bytes, .. } | Self::DSpine { bytes, .. } | Self::Q3Batch { bytes, .. } | Self::Glimmer { bytes, .. } | Self::Gemma4 { bytes, .. } | Self::Inkling2 { bytes, .. } | Self::NemoChonk { bytes, .. } => *bytes,
        };
        crate::engine::direct_hbm::check_plan(id, bytes, capacity.map(crate::engine::direct_hbm::limit_of))?;
        Ok(bytes)
    }

    /// The staged NIC profile its worker is started on.
    fn profile(&self) -> Option<&std::path::Path> {
        match self {
            Self::DSpine { profile, .. } | Self::Q3Batch { profile, .. } | Self::Qwen4 { profile, .. } | Self::Q4Batch { profile, .. } | Self::Glimmer { profile, .. } | Self::Gemma4 { profile, .. } | Self::Inkling2 { profile, .. } | Self::NemoChonk { profile, .. } => profile.as_deref(),
            Self::Refused(_) => None,
        }
    }

    /// What its lanes have beside their context (`None`: it has one lane).
    fn beside(&self) -> Option<&Beside> {
        match self {
            Self::Q3Batch { beside, .. } | Self::Q4Batch { beside, .. } | Self::Glimmer { beside, .. } | Self::Gemma4 { beside, .. } => beside.as_ref(),
            Self::DSpine { .. } | Self::Qwen4 { .. } | Self::Inkling2 { .. } | Self::NemoChonk { .. } | Self::Refused(_) => None,
        }
    }

    /// Server-wide options this model is served without, decided before a card is opened: those its
    /// engine does not honour and the network-engine features several cards exclude (Rule 8).
    pub(in crate::server) fn options_off(&self) -> Option<&[crate::nic::options::Unavailable]> {
        match self {
            Self::NemoChonk { options_off, .. } if !options_off.is_empty() => {
                Some(options_off.as_slice())
            }
            _ => None,
        }
    }

    pub(in crate::server) fn check_memory(
        &self,
        id: &str,
        capacity: Option<u64>,
    ) -> Result<(), String> {
        let bytes = self.fits(id, capacity)?;
        if let Self::NemoChonk { per_card_bytes, cards, transport, .. } = self {
            let stages: Vec<String> = per_card_bytes
                .iter()
                .map(|&b| format!("{:.2} GiB", crate::engine::direct_hbm::gib(b)))
                .collect();
            eprintln!(
                "[server] Direct-SCAL alias {id} ({} card(s), {transport:?}) needs peak {bytes} HBM bytes [{}]",
                cards.len(),
                stages.join(", ")
            );
        } else {
            eprintln!(
                "[server] Direct-SCAL alias {id} needs {bytes} HBM bytes including SDK reservations"
            );
        }
        Ok(())
    }

    pub(in crate::server) fn configure(&self, cfg: &mut Qwen3Config) {
        if matches!(self, Self::DSpine { .. }) {
            configure_dspine(cfg);
        } else if matches!(self, Self::Q3Batch { .. }) {
            configure_block(cfg);
        } else if matches!(self, Self::Qwen4 { .. }) {
            own_format(cfg);
            configure_verifier(cfg);
        } else if matches!(self, Self::Q4Batch { .. }) {
            own_format(cfg);
        }
    }

    /// The owner a load of one lane has where this one runs several only. A model that makes its own
    /// probes reads its rows on one lane first, however many it is served with.
    // TODO(proof #1217): no owner of several lanes alone opens a load of one lane.
    fn of_one_lane(&self, cfg: &Qwen3Config) -> Option<Self> {
        match self {
            _ if cfg.lanes != 1 => None,
            Self::Q3Batch { h6, profile, bytes, .. } => {
                Some(Self::DSpine { h6: h6.clone(), profile: profile.clone(), bytes: *bytes, images: cfg.vision_max_patches > 0 })
            }
            Self::Q4Batch { h6, profile, bytes, .. } => Some(Self::Qwen4 { h6: h6.clone(), profile: profile.clone(), bytes: *bytes }),
            _ => None,
        }
    }

    pub(in crate::server) fn load(
        &self,
        cfg: &Qwen3Config,
        grant: Option<&CardQueueConfig>,
    ) -> Result<Box<dyn GenEngine>, String> {
        #[cfg(target_os = "linux")]
        if !matches!(self, Self::NemoChonk { .. } | Self::Refused(_)) && crate::engine::multi_card::seat::several(cfg)? {
            if grant.is_some() {
                return Err(ONE_QUEUE.into());
            }
            let host = match self {
                Self::Qwen4 { .. } | Self::Q4Batch { .. } => crate::engine::qwen4::direct::group::tables(cfg)?,
                _ => None,
            };
            return crate::engine::multi_card::seat::on_each(cfg, host, &|own| self.load(own, None));
        }
        // (every rank of a split model would open its card with the turn of one)
        if matches!(self, Self::NemoChonk { cards, .. } if cards.len() > 1) && grant.is_some() {
            return Err(ONE_QUEUE.into());
        }
        if let Some(owner) = self.of_one_lane(cfg) {
            let mut cfg = cfg.clone();
            owner.configure(&mut cfg);
            return owner.load(&cfg, grant);
        }
        match self {
            Self::Q3Batch { .. } => validate_q3_batch(cfg)?,
            Self::Q4Batch { .. } => validate_q4_batch(cfg)?,
            _ => (),
        }
        // TODO(proof #1217): exactly the owners that open no prompt store are asked here.
        if !crate::engine::direct_lanes::stores(cfg.lanes) {
            crate::engine::option_support::check_direct(cfg, "several lanes with GAUDIUM_LANE_STORES=0")?;
        }
        match self {
            Self::Refused(why) => Err(why.clone()),
            Self::DSpine {
                h6,
                profile,
                images,
                ..
            } => {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    validate_dspine(cfg)?;
                    if *images != (cfg.vision_max_patches > 0) {
                        return Err("Direct vision settings changed after preflight".into());
                    }
                    let lease = grant.map(|g| (g.owner.as_str(), g.dir.as_path()));
                    let _radar_caps = crate::engine::insight::direct::profile::enter_profile(profile.as_deref());
                    crate::engine::qwen4::direct::worker::start_dspine(
                        cfg, h6, profile.as_deref(), lease, *images,
                    )
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                {
                    let _ = (cfg, grant, h6, profile, images);
                    Err("Direct workers require Linux x86-64".into())
                }
            }
            Self::Qwen4 {
                h6,
                profile,
                ..
            } => {
                validate_options(cfg)?;
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    let lease = grant.map(|g| (g.owner.as_str(), g.dir.as_path()));
                    let _radar_caps = crate::engine::insight::direct::profile::enter_profile(profile.as_deref());
                    crate::engine::qwen4::direct::worker::start(cfg, h6, profile.as_deref(), lease)
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                {
                    let _ = (grant, h6, profile);
                    Err("Direct workers require Linux x86-64".into())
                }
            }
            Self::Q3Batch { h6, profile, .. } => {
                let _ = grant;
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    let _radar_caps = crate::engine::insight::direct::profile::enter_profile(profile.as_deref());
                    crate::engine::qwen3::direct::batch_worker::start_with_grant(
                        cfg, h6, profile.as_deref(), grant.map(|g| (g.owner.as_str(), g.dir.as_path())),
                    )
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                {
                    let _ = (h6, profile);
                    Err("Direct Qwen3.8 batch requires Linux x86-64".into())
                }
            }
            Self::Q4Batch { h6, profile, .. } => {
                let _ = grant;
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    let _radar_caps = crate::engine::insight::direct::profile::enter_profile(profile.as_deref());
                    crate::engine::qwen4::direct::batch_worker::start_with_grant(
                        cfg, h6, profile.as_deref(), grant.map(|g| (g.owner.as_str(), g.dir.as_path())),
                    )
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                {
                    let _ = (h6, profile);
                    Err("Direct Qwen4 batch requires Linux x86-64".into())
                }
            }
            Self::Glimmer { h6, profile, .. } => {
                let _ = grant;
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    crate::engine::muse_glimmer::direct::descriptor(cfg)?;
                    let _radar_caps = crate::engine::insight::direct::profile::enter_profile(profile.as_deref());
                    crate::engine::muse_glimmer::direct::worker::start_with_grant(
                        cfg, h6, profile.as_deref(), grant.map(|g| (g.owner.as_str(), g.dir.as_path())),
                    )
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                {
                    let _ = (h6, profile);
                    Err("Direct Muse Glimmer requires Linux x86-64".into())
                }
            }
            Self::Gemma4 { h6, profile, .. } => {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    let _radar_caps = crate::engine::insight::direct::profile::enter_profile(profile.as_deref());
                    crate::engine::gemma4::direct::worker::start_with_grant(
                        cfg, h6, profile.as_deref(), grant.map(|g| (g.owner.as_str(), g.dir.as_path())),
                    )
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                {
                    let _ = (h6, profile, grant);
                    Err("Direct Gemma 4 requires Linux x86-64".into())
                }
            }
            Self::Inkling2 { h6, profile, .. } => {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    let _radar_caps = crate::engine::insight::direct::profile::enter_profile(profile.as_deref());
                    crate::engine::inkling2::direct::worker::start_with_grant(
                        cfg, h6, profile.as_deref(), grant.map(|g| (g.owner.as_str(), g.dir.as_path())),
                    )
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                {
                    let _ = (h6, profile, grant);
                    Err("Direct Inkling 2 requires Linux x86-64".into())
                }
            }
            Self::NemoChonk { alias, h6, profile, .. } => {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    let lease = grant.map(|g| (g.owner.as_str(), g.dir.as_path()));
                    crate::engine::nemochonk::runtime::engine::open_live_for_alias(
                        cfg,
                        h6,
                        lease,
                        profile.as_deref(),
                        alias,
                    )
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                {
                    let _ = (alias, h6, profile, grant, cfg);
                    Err("Direct NemoChonk requires Linux x86-64".into())
                }
            }
        }
    }
}

// TODO(proof #1217): Resolve only named aliases, never a directory
// or a family. A repeated or unknown selector cannot change another owner.
#[cfg(test)]
fn selected<'a>(models: impl Iterator<Item = &'a str>, requested: &[String]) -> Result<(), String> {
    select_families(models, [&[], requested, &[], &[], &[], &[]])
}

/// Keep each explicit alias assignment and infer the remaining text owners
/// from checkpoint metadata. Images have their own registry and lifecycle.
pub fn complete_direct_selection(
    models: &[crate::server::ModelSpecEntry],
    selected: &mut PerFamily<Vec<String>>,
) -> Result<(), String> {
    complete_direct_selection_for(models, selected, false)
}

/// Like [`complete_direct_selection`], forwarding server-wide `--embeddings` (`explicit_embed`).
pub fn complete_direct_selection_for(
    models: &[crate::server::ModelSpecEntry],
    selected: &mut PerFamily<Vec<String>>,
    explicit_embed: bool,
) -> Result<(), String> {
    if selected.iter().any(|group| !group.is_empty()) {
        select_families(models.iter().map(|m| m.id.as_str()), selected.each_ref().map(Vec::as_slice))?;
    }
    for model in models {
        if model.dir.join("model_index.json").is_file() || selected.iter().any(|ids| ids.contains(&model.id)) {
            continue;
        }
        let text = crate::model_text::ModelText::open(&model.dir)
            .map_err(|e| format!("model '{}': {e}", model.id))?;
        let owner = DirectTarget::checkpoint_for(&text, explicit_embed)
            .map_err(|e| format!("model '{}': {e}", model.id))?;
        let slot = FAMILIES.iter().position(|&t| t == owner).ok_or("unknown Direct family")?;
        selected[slot].push(model.id.clone());
    }
    Ok(())
}

// Validate every checkpoint before the first calibration can take a card.
// TODO(proof #1217): each live text alias has exactly one matching Direct owner.
fn check_owners(cfg: &ServerConfig, owners: &PerFamily<Option<DirectAliases<'_>>>) -> Result<(), String> {
    for (family, aliases) in FAMILIES.iter().zip(owners) {
        if aliases.as_ref().is_some_and(|a| !a.h6.is_file()) {
            return Err(format!("{} needs an H6 file", family.alias));
        }
    }
    for model in &cfg.models {
        let selected = owners.iter().position(|o| o.as_ref().is_some_and(|a| a.ids.contains(&model.id)));
        if model.dir.join("model_index.json").is_file() {
            if selected.is_some() {
                return Err(format!("image alias '{}' cannot be assigned to a text owner", model.id));
            }
            continue;
        }
        let i = selected.ok_or_else(|| format!("missing Direct owner for alias '{}'", model.id))?;
        let target = FAMILIES[i];
        if matches!(target.family, ModelFamily::Qwen35Dense | ModelFamily::Qwen4Moe)
            && cfg.per_model.iter().any(|(id, opts)| *id == model.id && opts.own_mtp)
        {
            return Err(format!("model '{}': Direct checkpoint MTP for Qwen is pending (#784)", model.id));
        }
        let text = crate::model_text::ModelText::open(&model.dir)
            .map_err(|e| format!("model '{}': {e}", model.id))?;
        let actual = DirectTarget::checkpoint_for(&text, cfg.embeddings)
            .map_err(|e| format!("model '{}': {e}", model.id))?;
        if target != actual {
            return Err(format!("{} '{}' conflicts with the checkpoint. Its selector is {}", target.alias, model.id, actual.flag));
        }
    }
    Ok(())
}

fn select_families<'a>(
    models: impl Iterator<Item = &'a str>,
    selected: PerFamily<&[String]>,
) -> Result<(), String> {
    let mut available = BTreeSet::new();
    for id in models {
        if id.is_empty() || !available.insert(id) {
            return Err(format!("ambiguous model alias '{id}'"));
        }
    }
    let mut seen = BTreeSet::new();
    for (target, ids) in FAMILIES.iter().zip(selected) {
        let flag = target.alias;
        for id in ids {
            if !available.contains(id.as_str()) || !seen.insert(id) {
                return Err(format!("unknown or repeated {flag} '{id}'"));
            }
        }
    }
    if seen.is_empty() {
        return Err("select at least one Direct alias".into());
    }
    Ok(())
}

/// The load options asked of the whole server that no model's own configuration holds.
fn server_wide_options(cfg: &ServerConfig) -> Vec<crate::engine::option_support::LoadOption> {
    use crate::engine::option_support::LoadOption;
    let asked = [
        (LoadOption::CacheRam, cfg.cache_ram_bytes.is_some_and(|n| n > 0)),
        (LoadOption::GhostDrafts, cfg.ghost_drafts),
    ];
    asked.into_iter().filter(|&(_, on)| on).map(|(o, _)| o).collect()
}

/// A Qwen4 alias without a weight format runs the one its checkpoint is in: from here on it is
/// written out. (A checkpoint that cannot be read is refused by the load.)
fn own_format(cfg: &mut Qwen3Config) {
    if let Ok(spec) = crate::engine::model_spec(&cfg.model_dir) {
        cfg.precision = cfg.precision.of_checkpoint(&spec);
    }
}

// A block verifier keeps --prefix-cache positions on the card (each holds the drafter's
// context with the rest of the state); it keeps none in host memory.
fn configure_verifier(cfg: &mut Qwen3Config) {
    cfg.prefix_ram_reservation = Some(0);
}

/// The options the worker of several lanes can be told (`direct_batch_worker::lanes_options`), for lanes
/// that read images too.
#[cfg(test)]
fn validate_batch(cfg: &Qwen3Config) -> Result<(), String> {
    crate::engine::direct_batch_worker::lanes_options(&Qwen3Config { vision_max_patches: 0, ..cfg.clone() }, false, true)
}

/// The lanes a Qwen4 alias can have, and the options they take.
fn q4_lanes(lanes: u64, ctx: u64, own: Option<&super::super::ModelRunOptions>) -> Result<(), String> {
    let other = own.is_some_and(|o| o.own_mtp || o.pooling.is_some() || o.embed_batch.is_some());
    crate::engine::qwen4::direct::batch_worker::shape(lanes, ctx, other)
}

/// The lanes of Qwen4 have one form of positions, read images and may draft with DFlash2.
fn validate_q4_batch(cfg: &Qwen3Config) -> Result<(), String> {
    crate::engine::qwen4::direct::batch_worker::options(cfg)
}

/// The lanes of Qwen3 also keep an FP8 KV. An FP8 checkpoint takes its scales without `--precision`,
/// as it does on one lane. They draft with the block drafters of one lane.
// TODO(proof #1217): every format and drafter that passes reaches the worker.
fn validate_q3_batch(cfg: &Qwen3Config) -> Result<(), String> {
    crate::engine::qwen3::direct::batch_worker::options(cfg)
}

fn validate_options(cfg: &Qwen3Config) -> Result<(), String> {
    use crate::decisions::IkMoeForm;
    use crate::engine::qwen3::spec::SpecMethod;
    // (the load takes FP8 values with every format of the weights)
    crate::engine::fp8_graph::require_bf16_or_converted(&Qwen3Config { kv_fp8_values: None, ..cfg.clone() }, "Direct Qwen4")?;
    if !(KV_CHUNK..=1_048_576).contains(&cfg.max_ctx)
        || !cfg.max_ctx.is_multiple_of(KV_CHUNK)
        || cfg.lanes != 1
        || match &cfg.spec {
            None => false,
            Some(s) => match s.method {
                SpecMethod::DFlash2 { .. } => !s.draft_k.is_empty(),
                SpecMethod::DFusion => !matches!(s.draft_k.as_slice(), [] | [1 | 3 | 7]),
                _ => true,
            },
        }
        || cfg.audio_max_tokens != 0
        || cfg.embed_mode
        || cfg.weight_patch.is_some()
        || !cfg.live_patches.is_empty()
        || matches!(cfg.rope_scaling, crate::engine::rope::RopeScaling::Yarn(_))
        || cfg.moe_cache_mb != 0
        || cfg.moe_cache_host_mb != 0
        || !matches!(cfg.moe_form, IkMoeForm::IkMoeAuto | IkMoeForm::IkMoeRouted)
    {
        return Err("Direct Qwen4 needs one lane, no weight patches or expert cache, a context that is a multiple of 4096 up to 1048576, and DFlash2, a DFusion seed or no drafter".into());
    }
    if cfg.ple_tier.is_some_and(|t| t.requests_hbm()) {
        return Err("--ple-tier HBM placement is not supported on Direct Qwen4 (use auto, ram, ram:<size>,nvme or nvme)".into());
    }
    Ok(())
}

pub fn run_alias_server(
    cfg: ServerConfig,
    ids: &[String],
    h6: PathBuf,
    profile: Option<PathBuf>,
    reader: Option<&str>,
    schedule: Option<&str>,
) -> Result<(), String> {
    run_routed_server(cfg, [None, Some(DirectAliases { ids, h6, profile }), None, None, None, None], reader, schedule)
}

fn has_draft_dir(own: &super::super::ModelRunOptions) -> bool {
    own.draft_model.as_deref().is_some_and(|d| d.as_os_str() != "off")
}

// Resolve where the tower runs before registration so metadata, memory planning,
// tokenization and worker startup all see the same alias-specific settings.
// `images` is where images go when the alias does not say: nowhere, or that device.
fn resolve_tower(
    own: &mut super::super::ModelRunOptions,
    images: Option<crate::decisions::VisDevice>,
    alone: bool,
    allow_ple: bool,
) -> Result<(), String> {
    if (!alone && !has_draft_dir(own))
        || own.own_mtp
        || (!allow_ple && own.ple_tier.is_some())
        || own.pooling.is_some()
        || own.embed_batch.is_some()
    {
        return Err("needs a matching drafter or DFusion seed, and no MTP, PLE or embedding options".into());
    }
    resolve_images(own, images);
    Ok(())
}

/// Places the images of an alias that does not say where they go: `images`, or, where it only says how
/// large they are, the card.
fn resolve_images(own: &mut super::super::ModelRunOptions, images: Option<crate::decisions::VisDevice>) {
    if own.vision_patches != Some(0) && own.vision_device.is_none() {
        own.vision_device = images.or(own.vision_patches.map(|_| crate::decisions::VisDevice::VisCard));
    }
}

/// Whether `lanes` lanes of `ctx` tokens read their prompts in tiles, which images come in with. Many
/// short ones of Muse Glimmer read them row by row.
fn reads_tiles(family: crate::model_spec::ModelFamily, lanes: u64, ctx: u64) -> bool {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if family == crate::model_spec::ModelFamily::MuseGlimmer {
        use crate::engine::muse_glimmer::direct::batch::{lane_context, LaneAttn};
        return !matches!(u32::try_from(lanes).map(|n| lane_context(n, ctx)), Ok(Ok(LaneAttn::Single)));
    }
    let _ = (family, lanes, ctx);
    true
}

/// Resolves an alias on several lanes. Those of the Qwen3 family, of Qwen4 and of Muse Glimmer read images
/// and draft. `tiles`: [`reads_tiles`]; the lanes would attend in another way with
/// images where it is false, so they take some only if the alias asks for them.
// TODO(proof #1217): an alias whose lanes read text alone is refused where it asks for images
// itself, and runs without them where the server's default would give it some.
fn resolve_lanes(
    own: &mut super::super::ModelRunOptions,
    family: crate::model_spec::ModelFamily,
    seeded: bool,
    images: Option<crate::decisions::VisDevice>,
    tiles: bool,
) -> Result<(), String> {
    use crate::model_spec::ModelFamily::{MuseGlimmer, Qwen3, Qwen35Dense, Qwen35Moe, Qwen4Moe};
    if own.own_mtp {
        if matches!(family, Qwen3 | Qwen35Dense | Qwen35Moe | Qwen4Moe) {
            return Err("cannot use checkpoint MTP on several lanes: Direct checkpoint MTP for Qwen is pending (#784)".into());
        }
        return Err("runs several lanes without MTP".into());
    }
    if own.pooling.is_some() || own.embed_batch.is_some() {
        return Err("runs several lanes without embedding options".into());
    }
    if has_draft_dir(own) && (!matches!(family, Qwen35Dense | Qwen4Moe | MuseGlimmer) || seeded) {
        return Err("runs several lanes at K=0: only those of the Qwen3 family, Qwen4 and Muse Glimmer take a drafter, and no DFusion seed beside it".into());
    }
    let asked = own.vision_patches.is_some_and(|n| n > 0) || own.vision_device.is_some();
    if matches!(family, Qwen35Dense | Qwen4Moe | MuseGlimmer) && (tiles || asked) {
        resolve_images(own, images);
    } else if asked {
        return Err("reads text alone with several lanes".into());
    } else {
        own.vision_patches = Some(0);
    }
    Ok(())
}

/// Whether alias `id` answers embedding requests: its checkpoint is an embedding model, or
/// `--embeddings` says so.
pub(super) fn embeds(cfg: &ServerConfig, id: &str) -> bool {
    let Some(entry) = cfg.models.iter().find(|m| m.id == id) else { return false };
    crate::engine::model_spec(&entry.dir)
        .is_ok_and(|spec| super::super::embed_settings_of(cfg, id, &spec).is_ok_and(|(on, ..)| on))
}

/// Whether alias `id` can run radar, mind reader and observatory taps.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) fn takes_taps(cfg: &ServerConfig, id: &str) -> bool {
    let entry = cfg.models.iter().find(|m| m.id == id);
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let lanes = own.and_then(|o| o.parallel).unwrap_or(cfg.parallel);
    let staged = crate::engine::direct_owner::routed_nic_root().is_some();
    entry.and_then(|m| crate::engine::model_spec(&m.dir).ok()).is_none_or(|s| {
        if s.family == ModelFamily::NemoChonk && super::super::stage_cards_of(cfg, id) != Ok(1) {
            return false;
        }
        has_taps(s.family, lanes, embeds(cfg, id), staged)
    })
}

/// Embedding aliases take no taps. Routed families, including single-card NemoChonk, have
/// them with the images `GAUDIUM_DIRECT_ROUTED_PROFILE` names (`staged`): their own MME image, and beside
/// it the NIC image the others take from `--direct-nic`. Every family has them on one lane and on several.
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
fn has_taps(family: ModelFamily, lanes: u64, embeds: bool, staged: bool) -> bool {
    use ModelFamily::{Gemma4, Inkling2, MuseGlimmer, Qwen3, Qwen35Dense, Qwen35Moe, Qwen4Moe};
    !embeds && (staged || !images_routed(family)) && (lanes == 1 || matches!(family, ModelFamily::NemoChonk | Gemma4 | Inkling2 | MuseGlimmer | Qwen3 | Qwen35Dense | Qwen35Moe | Qwen4Moe))
}

/// Whether a Direct worker of `family` opens on the images `GAUDIUM_DIRECT_ROUTED_PROFILE` names.
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
fn images_routed(family: ModelFamily) -> bool {
    matches!(family, ModelFamily::NemoChonk | ModelFamily::Inkling2 | ModelFamily::Qwen35Moe)
}

/// The staged NIC profile the worker of `id` opens, where the server has one (`nic`).
// TODO(proof #1217): a worker that routes experts never opens the profile of the stock MME.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) fn nic_profile_of(cfg: &ServerConfig, id: &str, nic: Option<PathBuf>) -> Option<PathBuf> {
    let nic = nic.filter(|_| takes_taps(cfg, id))?;
    let entry = cfg.models.iter().find(|m| m.id == id)?;
    if crate::engine::model_spec(&entry.dir).is_ok_and(|s| images_routed(s.family)) {
        return crate::engine::direct_owner::routed_nic_root();
    }
    Some(nic)
}

/// An alias that embeds runs its prompt programs across any memory-planned count of parallel
/// slots (`parallel >= 1`), where up to `parallel` requests join one batch and total context is
/// split evenly across the slots. `images`: where the server encodes images unless the alias says
/// otherwise; a checkpoint without a tower takes none.
// TODO(proof #1217): an embedding alias has `parallel >= 1` slots and no drafter.
fn resolve_embedding(
    own: &mut super::super::ModelRunOptions,
    parallel: u64,
    seeded: bool,
    images: Option<crate::decisions::VisDevice>,
) -> Result<(), String> {
    if parallel == 0 {
        return Err("needs at least one parallel slot (--parallel <id>=<n>)".into());
    }
    if seeded || has_draft_dir(own) || own.own_mtp || own.ple_tier.is_some() {
        return Err("embeds texts, so it takes no drafter, DFusion seed, MTP or PLE options".into());
    }
    if own.vision_patches != Some(0) && own.vision_device.is_none() {
        match images {
            Some(device) => own.vision_device = Some(device),
            None if own.vision_patches.is_none() => own.vision_patches = Some(0),
            None => own.vision_device = Some(crate::decisions::VisDevice::VisCard),
        }
    }
    Ok(())
}

/// An alias that drafts with nothing but the checkpoint's own drafter (`--draft-model <id>=mtp`), on every
/// one of its lanes, and encodes images on the card alone, also where the server's `images` are encoded on
/// the host.
// TODO(proof #1217): such an alias has 1 to 64 lanes, no drafter from another folder and no host
// encoder.
fn resolve_plain(own: &mut super::super::ModelRunOptions, parallel: u64, seeded: bool, images: Option<crate::decisions::VisDevice>) -> Result<(), String> {
    if !(1..=64).contains(&parallel) {
        return Err("serves 1 to 64 lanes (--parallel <id>=<n>)".into());
    }
    if seeded || has_draft_dir(own) {
        return Err("drafts with the checkpoint's own drafter alone (--draft-model <id>=mtp)".into());
    }
    if own.ple_tier.is_some() || own.pooling.is_some() || own.embed_batch.is_some() {
        return Err("takes no PLE or embedding options".into());
    }
    if own.vision_patches != Some(0) && own.vision_device == Some(crate::decisions::VisDevice::VisHost) {
        return Err("encodes images on the card alone (--model-vision <id>=card:<patches>)".into());
    }
    resolve_images(own, images.map(|_| crate::decisions::VisDevice::VisCard));
    Ok(())
}

// Of the server's host memory the owner is told only what is left of the budget (`direct_host::tell`).
fn configure_dspine(cfg: &mut Qwen3Config) {
    cfg.prefix_slots = cfg.prefix_slots.min(1);
    cfg.prefix_ram_reservation = Some(0);
    configure_block(cfg);
}

/// The block drafter of a Direct Qwen3 load, of one lane or several. It verifies its own block: the
/// lookup rows and drafter steering no Direct engine takes are refused before
/// ([`check_direct_server_step`]).
fn configure_block(cfg: &mut Qwen3Config) {
    use crate::engine::qwen3::spec::SpecMethod::{DFlash2, DSpine};
    // (GAUDIUM_DRAFT_FP8 speaks for the drafters of a whole server: a load without a drafter's checkpoint, a
    // DFusion seed too, has nothing to name. What its own option names was checked by `check_draft_format`)
    // TODO(proof #1217): a drafter that is loaded has the format that was named for it.
    if !cfg.spec.as_ref().is_some_and(|s| matches!(s.method, DFlash2 { .. } | DSpine { .. })) {
        cfg.step.draft_fp8 = None;
    }
    if let Some(spec) = cfg.spec.as_mut().filter(|_| cfg.lanes > 1) {
        lanes_widths(&mut spec.draft_k);
    }
}

/// Leaves of the draft widths `ks`, planned for one lane of Direct Qwen3, the one that several lanes
/// have: they verify the drafts of all in one step. Without it a load refuses the list.
pub(in crate::server) fn lanes_widths(ks: &mut Vec<u64>) {
    let _ = crate::engine::qwen3::DIRECT_DRAFTING.apply("", 2, None, ks);
}

/// Refuses the drafter steering and decode step options no Direct engine takes, the server's and the
/// alias's own (`--draft-lookup <id=L>`, where 0 opts out of the server's), before a calibration or a
/// load can take the card. Every text model of a server has a Direct owner, so there is no other
/// model beside this one that such an option could be meant for.
// TODO(proof #1217): no server drops a draft option of a Direct alias without a refusal.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn check_direct_server_step(cfg: &ServerConfig, id: &str, engine: &str) -> Result<(), String> {
    super::super::admission::draft_step_of(cfg, id).check_direct_step_flags(engine)
}

fn validate_dspine(cfg: &Qwen3Config) -> Result<(), String> {
    let lanes_ok = if cfg.embed_mode { cfg.lanes >= 1 } else { cfg.lanes == 1 };
    if !crate::engine::qwen3::direct_context_supported(cfg.max_ctx)
        || !lanes_ok
        || cfg.audio_max_tokens != 0
        || cfg.kv_scales.as_ref().is_some_and(|p| p.as_os_str() != "auto")
        || cfg.moe_cache_mb != 0
        || cfg.moe_cache_host_mb != 0
    {
        return Err(format!(
            "Direct Qwen3 requires {}, no K/V scale table and a context that is a multiple of 4096 up to {}",
            if cfg.embed_mode { "at least one parallel slot" } else { "one lane" },
            crate::engine::qwen3::DIRECT_REACH
        ));
    }
    Ok(())
}

/// The Direct options this server started with, extended with any text aliases
/// bound during registry restore. A changed context or format is checked against
/// them the way a start checks it ([`admit`]).
#[derive(Clone)]
pub(in crate::server) struct Selection {
    /// The aliases, the H6 file and the NIC profile of each family.
    families: PerFamily<Option<(Vec<String>, PathBuf, Option<PathBuf>)>>,
    defaults: DirectDefaults,
    reader: Option<String>,
    schedule: Option<String>,
}

static SELECTION: std::sync::RwLock<Option<Selection>> = std::sync::RwLock::new(None);

thread_local! {
    /// Active selection during `registry::restore_from_with` (and isolated unit tests),
    /// kept thread-local so failed trials or concurrent tests never mutate global state.
    static SCOPED_SELECTION: std::cell::RefCell<Option<Selection>> = const { std::cell::RefCell::new(None) };
}

pub(in crate::server) struct SelectionGuard(Option<Selection>);

impl Drop for SelectionGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        SCOPED_SELECTION.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Temporarily scope `sel` on the current thread so Phase 2 registry checks
/// (`context::with`, `formats::apply`, `context::check`) observe every Direct
/// alias bound in Phase 1 without mutating the process-wide `SELECTION`.
pub(in crate::server) fn scope_selection(sel: &Selection) -> SelectionGuard {
    let prev = SCOPED_SELECTION.with(|cell| cell.borrow_mut().replace(sel.clone()));
    SelectionGuard(prev)
}

pub(in crate::server) fn scoped_selection_snapshot() -> Option<Selection> {
    SCOPED_SELECTION.with(|cell| cell.borrow().clone())
}

pub(in crate::server) fn selection_snapshot() -> Option<Selection> {
    if let Some(sel) = scoped_selection_snapshot() {
        return Some(sel);
    }
    SELECTION.read().unwrap_or_else(|e| e.into_inner()).clone()
}

pub(in crate::server) fn install_selection(sel: Selection) {
    *SELECTION.write().unwrap_or_else(|e| e.into_inner()) = Some(sel);
}

impl Selection {
    pub(in crate::server) fn from_owners(
        owners: &PerFamily<Option<DirectAliases<'_>>>,
        defaults: DirectDefaults,
        reader: Option<&str>,
        schedule: Option<&str>,
    ) -> Self {
        Self {
            families: owners.each_ref().map(|a| {
                a.as_ref().map(|a| (a.ids.to_vec(), a.h6.clone(), a.profile.clone()))
            }),
            defaults,
            reader: reader.map(str::to_string),
            schedule: schedule.map(str::to_string),
        }
    }

    pub(in crate::server) fn has_any(&self) -> bool {
        self.families.iter().any(|f| f.as_ref().is_some_and(|(ids, ..)| !ids.is_empty()))
    }

    pub(in crate::server) fn ids(&self) -> PerFamily<&[String]> {
        self.families.each_ref().map(|f| f.as_ref().map_or(&[][..], |(ids, ..)| ids.as_slice()))
    }

    // TODO(proof #1217): a NIC or schedule has a surviving owner of its
    // family, or a skipped accepted registration accounts for its warning.
    pub(in crate::server) fn check_restored_targets<'a>(
        &self,
        skipped: impl Fn(bool) -> Option<&'a str>,
    ) -> Result<(), String> {
        let mut selected = self.families.iter().zip(FAMILIES).filter_map(|(owner, target)| {
            let (ids, ..) = owner.as_ref()?;
            (!ids.is_empty()).then_some(target.family)
        });
        let q4_flags = [
            self.defaults.q4_nic.is_some().then_some("--q4-direct-nic"),
            self.reader.is_some().then_some("--q4-direct-g2r1"),
            self.schedule.is_some().then_some("--q4-direct-plan"),
        ];
        if q4_flags.iter().any(Option::is_some)
            && !selected.clone().any(|family| family == ModelFamily::Qwen4Moe)
        {
            let id = skipped(true).ok_or("Direct-SCAL server options require a Qwen4 Direct model")?;
            let flags = q4_flags.into_iter().flatten().collect::<Vec<_>>().join(", ");
            eprintln!("[server] WARNING: {flags} unused because the registry entry for model '{id}' was skipped");
        }
        if self.defaults.stock_nic.is_some() && !selected.any(|family| family != ModelFamily::Qwen4Moe) {
            let id = skipped(false).ok_or("--direct-nic requires a stock-firmware Direct model")?;
            eprintln!("[server] WARNING: --direct-nic unused because the registry entry for model '{id}' was skipped");
        }
        Ok(())
    }

    pub(in crate::server) fn as_owners(&self) -> PerFamily<Option<DirectAliases<'_>>> {
        self.families.each_ref().map(|f| {
            f.as_ref().map(|(ids, h6, profile)| DirectAliases {
                ids: ids.as_slice(),
                h6: h6.clone(),
                profile: profile.clone(),
            })
        })
    }

    #[cfg(test)]
    pub(in crate::server) fn owner_for(&self, id: &str) -> Option<(ModelFamily, PathBuf, Option<PathBuf>)> {
        self.families.iter().enumerate().find_map(|(i, f)| {
            let (ids, h6, profile) = f.as_ref()?;
            ids.iter().any(|own| own == id).then(|| (FAMILIES[i].family, h6.clone(), profile.clone()))
        })
    }

    /// Remove an alias from its family owner, clearing the family slot if no aliases remain.
    // TODO(proof #1217): removing a stale deferred alias leaves no orphaned or empty
    // family owner in `Selection`.
    pub(in crate::server) fn remove_alias(&mut self, id: &str) {
        for slot in &mut self.families {
            if let Some((ids, ..)) = slot {
                ids.retain(|own| own != id);
                if ids.is_empty() {
                    *slot = None;
                }
            }
        }
    }

    /// Bind a newly registered or restored text alias using the same checkpoint policy as
    /// startup, preserving existing per-family H6/NIC profiles or using shared defaults.
    // TODO(proof #1217): a bound alias matches its checkpoint family, never overwrites
    // an existing assignment or profile, and never borrows another family's H6 or Qwen4 NIC.
    pub(in crate::server) fn bind_added(
        &mut self,
        cfg: &mut ServerConfig,
        id: &str,
        dir: &std::path::Path,
    ) -> Result<ModelFamily, String> {
        if dir.join("model_index.json").is_file() {
            return Err(format!("image alias '{id}' cannot be assigned to a text owner"));
        }
        if self.families.iter().any(|f| {
            f.as_ref()
                .is_some_and(|(ids, ..)| ids.iter().any(|own| own.eq_ignore_ascii_case(id)))
        }) {
            return Err(format!("model alias '{id}' is already assigned to a Direct owner"));
        }
        let text = crate::model_text::ModelText::open(dir)
            .map_err(|e| format!("model '{id}': {e}"))?;
        let target = DirectTarget::checkpoint_for(&text, cfg.embeddings)
            .map_err(|e| format!("model '{id}': {e}"))?;
        let slot = FAMILIES
            .iter()
            .position(|&t| t == target)
            .ok_or("unknown Direct family")?;
        if matches!(target.family, ModelFamily::Qwen35Dense | ModelFamily::Qwen4Moe)
            && cfg.per_model.iter().any(|(k, opts)| k == id && opts.own_mtp)
        {
            return Err(format!(
                "model '{id}': Direct checkpoint MTP for Qwen is pending (#784)"
            ));
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if target.family == ModelFamily::Qwen4Moe {
            let par = alias_parallel(cfg, id);
            crate::engine::qwen4::direct::Options::routed(
                self.reader.as_deref(),
                self.schedule.as_deref(),
                par,
            )
            .map_err(|e| format!("Direct alias {id}: {e}"))?;
        }
        if let Some((ids, h6, profile)) = &mut self.families[slot] {
            if cfg.mock_engine.is_none() && !h6.is_file() {
                return Err(format!("{} needs an H6 file", target.alias));
            }
            check_profile_dir(profile.as_deref())?;
            ids.push(id.to_string());
        } else {
            let h6 = self.defaults.h6.clone().ok_or_else(|| {
                format!(
                    "Direct needs an H6 file for {} '{id}'. Set GAUDIUM_H6 or pass --h6 FILE ({} FILE is also accepted). \
                     --h6 auto takes the table from the vendor's library on this machine",
                    target.alias, target.flag
                )
            })?;
            if cfg.mock_engine.is_none() && !h6.is_file() {
                return Err(format!("{} needs an H6 file", target.alias));
            }
            let profile = if target.family == ModelFamily::Qwen4Moe {
                self.defaults.q4_nic.clone()
            } else {
                self.defaults.stock_nic.clone()
            };
            check_profile_dir(profile.as_deref())?;
            let nic_opts = crate::nic::options::get();
            if nic_opts.observatory && profile.is_none() {
                return Err(
                    "Observatory requires Direct and its staged observer profile for every Direct model (--direct-nic or --q4-direct-nic)."
                        .into(),
                );
            }
            self.families[slot] = Some((vec![id.to_string()], h6, profile));
        }
        if let Some((_, own)) = cfg.per_model.iter_mut().find(|(k, _)| k == id) {
            if own.cards.is_none() {
                own.cards = self.defaults.cards.clone();
            }
            if target.family == ModelFamily::NemoChonk && own.nemochonk_transport.is_none() {
                own.nemochonk_transport = self.defaults.nemochonk_transport;
            }
        }
        Ok(target.family)
    }

    /// Run Direct preflight admission for a newly bound alias on a cloned configuration
    /// so `cfg` stays clean (pre-`prepare`) for `registry::BASE` and speculative state
    /// never mutates the running server's process-wide policy.
    // TODO(proof #1217): a registered live text alias is admitted by its Direct
    // planner and shared card/embedding rules inside `planned_apart`, never leaving
    // process-wide `several_models`, probes, or `LOAD_NOTES` mutated on return or failure.
    pub(in crate::server) fn admit_added(
        &self,
        cfg: &ServerConfig,
        id: &str,
        dir: &std::path::Path,
        capacity: Option<u64>,
    ) -> Result<(), String> {
        self.admit_added_with_preflight(cfg, id, dir, capacity, None)
    }

    /// [`Self::admit_added`] with an optional firmware/profile preflight callback (used by
    /// live management registration so Qwen4 lane firmware and staged profile checks run
    /// before publishing `pending`).
    pub(in crate::server) fn admit_added_with_preflight(
        &self,
        cfg: &ServerConfig,
        id: &str,
        dir: &std::path::Path,
        capacity: Option<u64>,
        lanes_ready: Option<&dyn Fn() -> Result<(), String>>,
    ) -> Result<(), String> {
        crate::nic::options::planned_apart(|| {
            let mut check = cfg.clone();
            crate::nic::options::set_several_models(super::super::serves_several_models(&check));
            plan_with(self, &mut check, id, capacity, lanes_ready)
                .ok_or_else(|| format!("missing Direct owner for alias '{id}'"))?
                .map_err(Refusal::text)?;
            super::super::ctx_budget::CtxBudget::of(&check, id).per_slot()?;
            let ctx = served_max_ctx(&check, id, dir);
            super::super::vision_serve_of(&check, id, dir, ctx)?;
            Ok(())
        })
    }
}

/// Serves `ids` from the Direct owners of their families, for the tests of the model screen.
#[cfg(test)]
pub(in crate::server) fn select_for_tests(ids: PerFamily<Vec<String>>, h6: PathBuf) {
    let families = ids.map(|ids| (!ids.is_empty()).then(|| (ids, h6.clone(), None)));
    let mut guard = SELECTION.write().unwrap_or_else(|e| e.into_inner());
    assert!(
        guard
            .replace(Selection {
                families,
                defaults: DirectDefaults::default(),
                reader: None,
                schedule: None,
            })
            .is_none(),
        "one test selects"
    );
}

/// The family whose Direct owner serves `id`; `None` when no Direct owner serves it.
pub(in crate::server) fn family_of(id: &str) -> Option<ModelFamily> {
    let sel = selection_snapshot()?;
    let named = |f: &Option<(Vec<String>, PathBuf, Option<PathBuf>)>| {
        f.as_ref().is_some_and(|(ids, ..)| ids.iter().any(|own| own == id))
    };
    sel.families.iter().position(named).map(|f| FAMILIES[f].family)
}

pub(in crate::server) use crate::engine::direct_hbm::Refusal;

/// A load that passed the checks of a start: the card memory of its plan, and the configuration its worker gets.
pub(in crate::server) struct Plan {
    pub bytes: u64,
    pub engine: Qwen3Config,
    pub kept: (u64, u64),
}

/// The owner of model `id` alone; `None`: no Direct selection names it.
fn owner_of<'a>(sel: &'a Selection, id: &str) -> Option<PerFamily<Option<DirectAliases<'a>>>> {
    let one = sel.families.each_ref().map(|family| {
        let (ids, h6, profile) = family.as_ref()?;
        let i = ids.iter().position(|own| own == id)?;
        Some(DirectAliases { ids: &ids[i..=i], h6: h6.clone(), profile: profile.clone() })
    });
    one.iter().any(Option::is_some).then_some(one)
}

/// The settings of a load of model `id` before its memory is planned: enough for the family's own check of
/// the formats, and quick. `None`: no Direct selection names it.
pub(in crate::server) fn settings(cfg: &mut ServerConfig, id: &str) -> Option<Result<Qwen3Config, String>> {
    let sel = selection_snapshot()?;
    let one = owner_of(&sel, id)?;
    Some((|| {
        prepare(cfg, one.each_ref().map(Option::as_ref))?;
        super::super::check_draft_format_of(cfg, id)?;
        let dir = cfg.models.iter().find(|m| m.id == id).ok_or("Unknown model")?.dir.clone();
        Ok(crate::nic::options::with_configured_for(id, || {
            engine_config_of(cfg, id, &dir, served_max_ctx(cfg, id, &dir)).0
        }))
    })())
}

/// [`settings`] with the weight format named that the checkpoint settles, and the number of cards.
pub(in crate::server) fn load_as_run(cfg: &ServerConfig, id: &str) -> Option<Result<(Qwen3Config, usize), String>> {
    let mut cfg = cfg.clone();
    Some(settings(&mut cfg, id)?.and_then(|mut engine| {
        if family_of(id) == Some(ModelFamily::Qwen4Moe) {
            own_format(&mut engine);
        }
        // (known once the settings name the family)
        Ok((engine, super::super::cards_of(&cfg, id)?))
    }))
}

/// Whether the Direct owner of `id` takes `cfg`, by the checks of a server start, with what the checks found; `None`
/// when no Direct owner serves `id`. `cfg` gets the owner's settings, as at a start. A kept DFusion file that does not
/// fit is in the way of no load: where one is refused with it, the load is planned as a start would run it, without the file.
// TODO(proof #1217): an admitted context passes the same checks at the next start.
// TODO(proof #1217): a load that passes without a kept file is not refused because of that file, unless
// the file fits it: then a start plans it with the file too.
pub(in crate::server) fn plan(cfg: &mut ServerConfig, id: &str, capacity: Option<u64>) -> Option<Result<Plan, Refusal>> {
    let sel = selection_snapshot()?;
    plan_with(&sel, cfg, id, capacity, None)
}

fn plan_with(
    sel: &Selection,
    cfg: &mut ServerConfig,
    id: &str,
    capacity: Option<u64>,
    lanes_ready: Option<&dyn Fn() -> Result<(), String>>,
) -> Option<Result<Plan, Refusal>> {
    let mut without = super::super::fusion::selected(cfg, id).then(|| cfg.clone());
    let refused = match plan_as_set_with(sel, cfg, id, capacity, lanes_ready)? {
        Ok(plan) => return Some(Ok(plan)),
        Err(refused) => refused,
    };
    let left_out = {
        let _scope = scope_selection(sel);
        without.as_mut().map(super::super::fusion::leave_out_misfit)
    };
    match left_out {
        Some(Ok(Some(_))) => {
            *cfg = without?;
            plan_as_set_with(sel, cfg, id, capacity, lanes_ready)
        }
        _ => Some(Err(refused)),
    }
}

/// The scale table that the next start measures before it loads `engine`, so that a check plans what that
/// start loads. `None`: there is nothing to measure, or this server measures nothing (the mock engine, or a
/// card handed out by a queue).
// TODO(proof #1217): `Some` only where a start of `cfg` calls `first_scales::ensure` with a free card.
pub(in crate::server) fn scales_to_come(cfg: &ServerConfig, engine: &Qwen3Config) -> Option<PathBuf> {
    (cfg.mock_engine.is_none() && cfg.card_queue.is_none())
        .then(|| crate::engine::first_scales::table_to_make(engine))
        .flatten()
}

fn plan_as_set_with(
    sel: &Selection,
    cfg: &mut ServerConfig,
    id: &str,
    capacity: Option<u64>,
    lanes_ready: Option<&dyn Fn() -> Result<(), String>>,
) -> Option<Result<Plan, Refusal>> {
    let one = owner_of(sel, id)?;
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (cfg, capacity, &sel.reader, &sel.schedule, lanes_ready);
        Some(Err(Refusal::Other("Direct workers require Linux x86-64".into())))
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Some(crate::nic::options::planned_apart(|| {
        prepare(cfg, one.each_ref().map(Option::as_ref)).map_err(Refusal::Other)?;
        let dir = cfg.models.iter().find(|m| m.id == id).ok_or_else(|| Refusal::Other("Unknown model".into()))?.dir.clone();
        let spec = crate::engine::model_spec(&dir).map_err(Refusal::Other)?;
        super::super::check_model_cards(cfg, id, &spec).map_err(Refusal::Other)?;
        super::super::check_draft_format_of(cfg, id).map_err(Refusal::Other)?;
        let q4 = one[1].is_some();
        let (reader, schedule) = (sel.reader.as_deref(), sel.schedule.as_deref());
        let engine = crate::nic::options::with_configured_for(id, || {
            engine_config_of(cfg, id, &dir, served_max_ctx(cfg, id, &dir)).0
        });
        let pending = scales_to_come(cfg, &engine);
        let routes = crate::engine::fp8_pack::with_tables_to_come(pending.clone(), || {
            planned_routes(cfg, one, [reader.filter(|_| q4), schedule.filter(|_| q4)], lanes_ready, capacity)
        }).map_err(Refusal::Other)?;
        let route = routes.get(id).ok_or_else(|| Refusal::Other(format!("{id} has no owner")))?;
        let bytes = route.fits(id, capacity).map_err(Refusal::Room)?;
        if pending.is_some() {
            crate::engine::first_scales::check_calibration_plan(&engine, &format!("Direct alias {id}"), capacity)?;
        }
        let (mut engine, _) = crate::nic::options::with_configured_for(id, || {
            engine_config_of(cfg, id, &dir, served_max_ctx(cfg, id, &dir))
        });
        route.configure(&mut engine);
        let kept = crate::engine::fp8_pack::with_tables_to_come(pending, || {
            crate::nic::options::with_configured_for(id, || {
                route_kept(route, &spec, &engine, [reader.filter(|_| q4), schedule.filter(|_| q4)])
            })
        })
        .map_err(Refusal::Other)?;
        Ok(Plan { bytes, engine, kept })
    }))
}

/// Prompt positions `route` keeps on the card, and the most its engine supports for this shape.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn route_kept(
    route: &Route,
    spec: &crate::model_spec::ModelSpec,
    engine: &Qwen3Config,
    [reader, schedule]: [Option<&str>; 2],
) -> Result<(u64, u64), String> {
    let max_slots = crate::engine::direct_prefix::MAX_SLOTS;
    let nic = route.profile().is_some();
    Ok(match route {
        Route::Q3Batch { beside, .. } => (beside.as_ref().map_or(0, |b| b.kept), crate::engine::qwen3::direct::LANE_KEPT),
        Route::DSpine { .. } if engine.embed_mode => (0, 0),
        Route::DSpine { .. } => (crate::engine::qwen3::direct::kept_config(engine, nic)?.prefix_slots, 1),
        Route::Q4Batch { beside, .. } => (beside.as_ref().map_or(0, |b| b.kept), max_slots),
        Route::Qwen4 { .. } => {
            let mut resolved = spec.clone();
            resolved.moe_routed = true;
            crate::engine::qwen4::direct::resolve_formats(engine, &mut resolved)?;
            let opts = crate::engine::qwen4::direct::Options::choose(reader, schedule, false)?;
            (opts.kept_slots(&resolved, engine, nic)?, max_slots)
        }
        Route::Glimmer { beside: Some(b), .. } => {
            let most = if reads_tiles(ModelFamily::MuseGlimmer, engine.lanes, engine.max_ctx) { max_slots } else { 0 };
            (b.kept, most)
        }
        Route::Glimmer { beside: None, .. } => (crate::engine::muse_glimmer::direct::kept_config(engine, nic)?.prefix_slots, max_slots),
        Route::Gemma4 { beside: Some(b), .. } => (b.kept, max_slots),
        Route::Gemma4 { beside: None, .. } => (crate::engine::gemma4::direct::kept_slots(engine, nic)?, max_slots),
        Route::Inkling2 { .. } => (crate::engine::inkling2::direct::worker::kept_slots(engine, nic)?, max_slots),
        Route::NemoChonk { .. } => (u64::from(engine.prefix_slots > 0), 1),
        Route::Refused(_) => (0, 0),
    })
}

/// Whether a one-lane alias may name no drafter: with a DFusion seed, or on Direct Qwen3 and
/// Qwen4, which run their target alone too (K=0).
fn runs_alone(family: crate::model_spec::ModelFamily, seeded: bool) -> bool {
    use crate::model_spec::ModelFamily::{Qwen35Dense, Qwen4Moe};
    seeded || matches!(family, Qwen35Dense | Qwen4Moe)
}

pub(in crate::server) fn prepare(cfg: &mut ServerConfig, owners: PerFamily<Option<&DirectAliases<'_>>>) -> Result<(), String> {
    // Resolve the direct owner before reading the drafter or vision plan.
    // A seed may be the only option supplied for a model.
    for (aliases, target) in owners.into_iter().zip(FAMILIES) {
        let family = target.family;
        let Some(aliases) = aliases else { continue };
        check_profile_dir(aliases.profile.as_deref())?;
        let images = {
            use crate::decisions::VisDevice::{VisCard, VisHost};
            cfg.vision.then_some(if cfg.vision_host { VisHost } else { VisCard })
        };
        for id in aliases.ids {
            let selected = super::super::fusion::selected(cfg, id);
            let embeds = family == ModelFamily::Qwen35Dense && embeds(cfg, id);
            let ctx = super::super::ctx_budget::CtxBudget::of(cfg, id).per_slot().unwrap_or(KV_CHUNK);
            let i = cfg.per_model.iter().position(|(key, _)| key == id).unwrap_or_else(|| {
                cfg.per_model.push((id.clone(), Default::default()));
                cfg.per_model.len() - 1
            });
            let own = &mut cfg.per_model[i].1;
            let initial = own.direct_family.is_none();
            if family != ModelFamily::NemoChonk && own.parts != Default::default() {
                let entry = cfg.models.iter().find(|m| m.id == *id).ok_or("missing Direct alias")?;
                let spec = crate::engine::model_spec(&entry.dir)?;
                let asked = own.precision.unwrap_or(crate::engine::fp8_graph::WeightPrecision::Auto);
                own.precision = Some(own.parts.with(asked, &spec).map_err(|e| format!("Direct alias {id}: {e}"))?);
            }
            own.direct_family = Some(family);
            // (settings that were planned before are planned anew)
            if own.images_left_out.take().is_some() {
                own.vision_patches = None;
            }
            own.images_by_default |= own.vision_patches.is_none_or(|n| n == 0) && own.vision_device.is_none();
            let parallel = own.parallel.unwrap_or(cfg.parallel);
            if embeds {
                resolve_embedding(own, parallel, selected, images).map_err(|e| format!("Direct alias {id} {e}"))?;
                continue;
            }
            // Gemma 4's admission decides its drafter, and its images and audio.
            if family == ModelFamily::Gemma4 {
                if !(1..=64).contains(&parallel) {
                    return Err(format!("Direct alias {id} serves 1 to 64 lanes (--parallel <id>=<n>)"));
                }
                if own.own_mtp || own.pooling.is_some() || own.embed_batch.is_some() || selected {
                    return Err(format!("Direct alias {id} drafts with an -assistant checkpoint alone, and takes no embedding options"));
                }
                continue;
            }
            if family == ModelFamily::Inkling2 {
                resolve_plain(own, parallel, selected, images).map_err(|e| format!("Direct alias {id} {e}"))?;
                continue;
            }
            if family == ModelFamily::NemoChonk {
                if parallel == 0 {
                    return Err(format!("Direct alias {id} requires at least 1 lane (--parallel <id>=<n>)"));
                }
                if selected || own.ple_tier.is_some() || own.pooling.is_some() || own.embed_batch.is_some() {
                    return Err(format!("Direct alias {id} takes no DFusion seed, PLE, or embedding options"));
                }
                if own.vision_patches != Some(0) && own.vision_device.or(images) == Some(crate::decisions::VisDevice::VisHost) {
                    return Err(format!("Direct alias {id} encodes images on the card alone (--model-vision <id>=card:<patches>)"));
                }
                let kv_dtype = own.kv_dtype.unwrap_or(crate::decisions::KvDtype::KvBf16);
                crate::engine::nemochonk::runtime::engine::resolve_kv_format(
                    kv_dtype,
                    own.kv_fp8_values == Some(true),
                )
                .map_err(|e| format!("Direct alias {id}: {e}"))?;
                crate::engine::nemochonk::runtime::engine::resolve_indexer_format(
                    own.indexer_kv_dtype,
                )
                .map_err(|e| format!("Direct alias {id}: {e}"))?;
                // (what of its weight formats needs no checkpoint; the rest when its load is planned)
                crate::engine::nemochonk::runtime::engine::admitted_words(
                    own.precision.unwrap_or(crate::engine::fp8_graph::WeightPrecision::Auto),
                    own.lm_head.unwrap_or_default(),
                )
                .map_err(|e| format!("Direct alias {id}: {e}"))?;
                // Default to built-in 3-deep MTP + prompt lookup whenever the checkpoint ships an
                // MTP block and no external drafter was specified (per-request `gaudium_method="0"`
                // and `/gaudium/speculative` toggle K=0 cleanly at runtime).
                // TODO(proof #1217): re-admission preserves K=0 and subsequent explicit format choices.
                if let Some(path) = &own.draft_model {
                    if path.as_os_str() != "off" || own.own_mtp {
                        return Err(format!("Direct alias {id}: --draft-model takes mtp or off"));
                    }
                    own.draft_model = None;
                } else if initial && !own.own_mtp {
                    let has_mtp = cfg
                        .models
                        .iter()
                        .find(|m| m.id == *id)
                        .and_then(|m| crate::engine::nemochonk::spec::NemoChonkSpec::from_dir(&m.dir).ok())
                        .is_some_and(|s| s.mtp.is_some());
                    if has_mtp {
                        own.own_mtp = true;
                    }
                }
                resolve_images(own, images.map(|_| crate::decisions::VisDevice::VisCard));
                continue;
            }
            if own.indexer_kv_dtype.is_some() {
                return Err(format!(
                    "Direct alias {id}: --indexer-cache is supported on NemoChonk Direct models only"
                ));
            }
            if parallel > 1 {
                let tiles = reads_tiles(family, parallel, ctx);
                resolve_lanes(own, family, selected, images, tiles).map_err(|e| format!("Direct alias {id} {e}"))?;
            }
            if parallel == 1 {
                let alone = runs_alone(family, selected);
                if alone || has_draft_dir(own) {
                    resolve_tower(own, images, alone, family == ModelFamily::Qwen4Moe)
                        .map_err(|e| format!("Direct alias {id} {e}"))?;
                }
            }
        }
    }
    Ok(())
}

/// Says that the process-wide prompt commit applies to every Direct Qwen4 alias, at any context: the
/// block verifier commits the 64-row prompt tiles where that width loads (#548), and lanes, whose
/// tiles always commit, take the block recurrence with it. It is a speed option and never limits the
/// context, lanes or drafter of an alias.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn log_prefill_commit(q4: &[String]) -> Result<(), String> {
    use crate::engine::qwen4::direct;
    // (a server without such an alias hears of it only where somebody set the variable)
    if direct::prefill_commit_env()? && (!q4.is_empty() || direct::prefill_commit_asked()?) {
        eprintln!("[server] {}=1 applies to: {}", direct::PREFILL_COMMIT_ENV,
            if q4.is_empty() { "no alias".into() } else { q4.join(", ") });
    }
    Ok(())
}

/// Decides, before the memory of model `id` is planned, whether it runs the probes file named
/// for every model or makes its own: a Direct model whose checkpoint the file was not made for
/// calibrates at its first load, as with `--mind-reader <id>=auto`. A file named for this one
/// model stays. Only an alias that [`takes_taps`] is asked.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) fn choose_probes(cfg: &ServerConfig, id: &str) -> Result<(), String> {
    use crate::nic::options;
    let o = options::configured();
    let Some(file) = o
        .probes_file
        .as_deref()
        .filter(|p| !options::probes_auto(p) && !options::probes_on(p) && !options::probes_off(p))
    else {
        return Ok(());
    };
    if o.probes_by_model
        .iter()
        .any(|(m, p)| m == id && !options::probes_off(p) && !options::probes_on(p))
    {
        return Ok(());
    }
    let entry = cfg.models.iter().find(|m| m.id == id).ok_or("missing Direct alias")?;
    let spec = crate::engine::model_spec(&entry.dir)?;
    let (qcfg, _) = engine_config_of(cfg, id, &entry.dir, served_max_ctx(cfg, id, &entry.dir));
    let why = crate::engine::insight::calibrate::foreign(&qcfg, file, crate::engine::insight::hidden_width(&spec), spec.n_layers)?;
    let changed = options::set_own_probes(id, why.is_some());
    if let (true, false, Some(why)) = (changed, o.probes_off_for(id), why) {
        eprintln!("[server] model {id}: {} {} is not for this model ({why}); it makes its own probes at its first load", options::PROBES_FLAG, file.display());
    }
    Ok(())
}

/// [`routes_of`] for a card stating `capacity` bytes, with [`leave_out_images`]. `lanes_ready`: the
/// start's check of the firmware that Qwen4 lanes without a profile run on; with it the other owners'
/// profiles are checked too.
// TODO(proof #1217): with `lanes_ready` every set of Qwen4 lanes without a profile that is
// served has passed it, whether or not its images were left out.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(in crate::server) fn planned_routes(
    cfg: &mut ServerConfig,
    owners: PerFamily<Option<DirectAliases<'_>>>,
    [reader, schedule]: [Option<&str>; 2],
    lanes_ready: Option<&dyn Fn() -> Result<(), String>>,
    capacity: Option<u64>,
) -> Result<Routes, String> {
    planned_routes_for(cfg, owners, [reader, schedule], lanes_ready, &|_| capacity)
}

/// [`planned_routes`] resolving stated card DRAM capacity per alias so disjoint aliases on
/// different cards never borrow each other's capacity during [`leave_out_images_for`].
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(in crate::server) fn planned_routes_for(
    cfg: &mut ServerConfig,
    owners: PerFamily<Option<DirectAliases<'_>>>,
    [reader, schedule]: [Option<&str>; 2],
    lanes_ready: Option<&dyn Fn() -> Result<(), String>>,
    capacity_of: &dyn Fn(&str) -> Option<u64>,
) -> Result<Routes, String> {
    let mut routes = routes_of(cfg, owners.clone(), reader, schedule, lanes_ready.is_some())?;
    leave_out_images_for(cfg, &mut routes, capacity_of, &|cfg, id| {
        let one = owners.each_ref().map(|family| {
            let family = family.as_ref()?;
            let at = family.ids.iter().position(|own| own == id)?;
            Some(DirectAliases { ids: &family.ids[at..=at], ..family.clone() })
        });
        let q4 = one[1].is_some();
        routes_of(cfg, one, reader.filter(|_| q4), schedule.filter(|_| q4), false).ok()?.remove(id)
    });
    let bare = routes.iter().find(|(_, r)| matches!(r, Route::Q4Batch { profile: None, .. }));
    if let (Some(ready), Some((id, _))) = (lanes_ready, bare) {
        ready().map_err(|e| format!("Direct alias {id}: {e}"))?;
    }
    Ok(routes)
}

/// Measures the missing scale tables of a start. Before the first one is measured the whole start is planned
/// as it is with them, so options, firmware, profiles or an unreadable card refuse it without a calibration.
/// Each alias whose serving plan fits also validates its one-lane BF16 calibration plan, and the firmware
/// images of its own worker that the calibration runs on (`images_ready`), before any child is started.
/// Nothing is measured for a model whose serving plan is larger than the card: its table is returned, for
/// the last plan, which refuses that model alone.
// TODO(proof #1217): `measure` runs only behind a passed serving plan of every alias and a passed
// BF16 calibration plan for every alias to be calibrated.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(in crate::server) fn measure_first(
    cfg: &ServerConfig,
    owners: &PerFamily<Option<DirectAliases<'_>>>,
    choices: [Option<&str>; 2],
    lanes_ready: &dyn Fn() -> Result<(), String>,
    images_ready: &dyn Fn(&Qwen3Config, Option<&std::path::Path>) -> Result<(), String>,
    capacity_of: &dyn Fn(&ServerConfig, &str) -> Result<Option<u64>, String>,
    measure: &dyn Fn(&Qwen3Config, &std::path::Path, Option<&std::path::Path>, bool) -> Result<(), String>,
) -> Result<BTreeSet<PathBuf>, String> {
    measure_first_with(cfg, owners, choices, Some((lanes_ready, images_ready)), capacity_of, measure)
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
pub(in crate::server) fn measure_first_unpreflighted(
    cfg: &ServerConfig,
    owners: &PerFamily<Option<DirectAliases<'_>>>,
    choices: [Option<&str>; 2],
    capacity_of: &dyn Fn(&ServerConfig, &str) -> Result<Option<u64>, String>,
    measure: &dyn Fn(&Qwen3Config, &std::path::Path, Option<&std::path::Path>, bool) -> Result<(), String>,
) -> Result<BTreeSet<PathBuf>, String> {
    measure_first_with(cfg, owners, choices, None, capacity_of, measure)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn measure_first_with(
    cfg: &ServerConfig,
    owners: &PerFamily<Option<DirectAliases<'_>>>,
    choices: [Option<&str>; 2],
    firmware: Option<(&dyn Fn() -> Result<(), String>, &dyn Fn(&Qwen3Config, Option<&std::path::Path>) -> Result<(), String>)>,
    capacity_of: &dyn Fn(&ServerConfig, &str) -> Result<Option<u64>, String>,
    measure: &dyn Fn(&Qwen3Config, &std::path::Path, Option<&std::path::Path>, bool) -> Result<(), String>,
) -> Result<BTreeSet<PathBuf>, String> {
    super::super::check_startup_drafters(cfg)?;
    let mut due = Vec::new();
    for family in owners.iter().flatten() {
        for id in family.ids {
            let dir = &cfg.models.iter().find(|m| m.id == *id).ok_or("missing Direct alias")?.dir;
            let engine = engine_config_of(cfg, id, dir, served_max_ctx(cfg, id, dir)).0;
            if let Some(table) = crate::engine::first_scales::table_to_make(&engine) {
                due.push((id, &family.h6, engine, table));
            }
        }
    }
    let mut unmeasured = BTreeSet::new();
    if due.is_empty() {
        return Ok(unmeasured);
    }
    let shared = cfg.card_queue.is_some();
    let run = |id: &str, engine: &Qwen3Config, h6: &std::path::Path, nic: Option<&std::path::Path>| measure(engine, h6, nic, shared).map_err(|e| format!("Direct alias {id}: {e}"));
    if shared {
        // (it measures nothing, and says how to make the table by hand)
        due.iter().try_for_each(|(id, h6, engine, _)| run(id, engine, h6, None))?;
        return Ok(unmeasured);
    }
    let capacities: BTreeMap<String, Result<Option<u64>, String>> = owners
        .iter()
        .flatten()
        .flat_map(|a| a.ids.iter())
        .map(|id| (id.clone(), capacity_of(cfg, id)))
        .collect();
    let cap_for = |id: &str| capacities.get(id).and_then(|r| r.as_ref().ok().copied().flatten());
    let tables = due.iter().map(|d| d.3.clone());
    let routes = crate::nic::options::planned_apart(|| crate::engine::quietly(|| crate::engine::fp8_pack::with_tables_to_come(tables, || {
        planned_routes_for(&mut cfg.clone(), owners.clone(), choices, firmware.map(|f| f.0), &cap_for)
    })))?;
    // (a wrong option is told first: it needs no card; then the aliases that would open one)
    let due_first = due.iter().map(|d| d.0).chain(capacities.keys());
    for (id, cap) in due_first.filter_map(|id| capacities.get_key_value(id)) {
        cap.as_ref().map_err(|e| format!("Direct alias {id}: {e}"))?;
    }
    let mut to_measure = Vec::new();
    for (id, h6, engine, table) in due {
        let cap = cap_for(id);
        if let Some(route) = routes.get(id).filter(|r| r.fits(id, cap).is_ok()) {
            // Live calibration requires a real physical card capacity; optional `None` is only
            // for offline planning.
            if cap.is_none() {
                return Err(format!("Direct alias {id}: {}", crate::engine::direct_hbm::NO_CARD));
            }
            crate::engine::first_scales::check_calibration_plan(&engine, &format!("Direct alias {id}"), cap).map_err(Refusal::text)?;
            to_measure.push((id, h6, engine, route.profile()));
        } else {
            unmeasured.insert(table);
        }
    }
    // (the firmware of all of them, before the first one takes card time)
    if let Some((_, images_ready)) = firmware {
        for (id, _, engine, nic) in &to_measure {
            images_ready(engine, *nic).map_err(|e| format!("Direct alias {id}: {e}"))?;
        }
    }
    for (id, h6, engine, nic) in to_measure {
        run(id, &engine, h6, nic)?;
    }
    Ok(unmeasured)
}

/// Images that are only the server's default give way where the model does not fit with them, or where
/// its lanes would give up what makes them fast ([`Beside::gave_up`]): it is served without, `cfg` says
/// why, and so does a line at the start. Its context, its lanes and its drafter stay as they were asked
/// for. A model that asks for images itself has them, and the line says what they took. `plan` plans one
/// model of a configuration again.
// TODO(proof #1217): images are left out only of a model that did not ask for any and fits
// without them, and never without `images_left_out`.
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
pub(in crate::server) fn leave_out_images(cfg: &mut ServerConfig, routes: &mut Routes, capacity: Option<u64>, plan: &dyn Fn(&ServerConfig, &str) -> Option<Route>) {
    leave_out_images_for(cfg, routes, &|_| capacity, plan);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(in crate::server) fn leave_out_images_for(
    cfg: &mut ServerConfig,
    routes: &mut Routes,
    capacity_of: &dyn Fn(&str) -> Option<u64>,
    plan: &dyn Fn(&ServerConfig, &str) -> Option<Route>,
) {
    for (id, route) in routes {
        let capacity = capacity_of(id);
        let Some(dir) = cfg.models.iter().find(|m| m.id == *id).map(|m| m.dir.clone()) else { continue };
        let Some(i) = cfg.per_model.iter().position(|(own, _)| own == id) else { continue };
        let by_default = cfg.per_model[i].1.images_by_default;
        let refused = route.fits(id, capacity).err();
        let tokens = cfg.audio_max_tokens;
        let what = || match super::super::audio_in::audio_serve_of(&dir, tokens, true) {
            Ok(Some(_)) => "images and audio",
            _ => "images",
        };
        let fewer = route.beside().filter(|_| refused.is_none()).and_then(Beside::fewer_kept);
        let tell = || {
            if let Some(cost) = &fewer {
                crate::engine::note(format!("[server] model '{id}': its {} {cost}. --model-vision {id}=off leaves them out", what()));
            }
        };
        if refused.is_some() && !by_default || refused.is_none() && !route.beside().is_some_and(|b| b.short) {
            tell();
            continue;
        }
        if super::super::vision_plan_of(cfg, id, &dir, served_max_ctx(cfg, id, &dir)).is_none() {
            continue;
        }
        let asked = cfg.per_model[i].1.clone();
        let own = &mut cfg.per_model[i].1;
        (own.vision_patches, own.vision_device) = (Some(0), None);
        let without = plan(cfg, id).filter(|r| r.fits(id, capacity).is_ok());
        let lost = route.beside().zip(without.as_ref().and_then(Route::beside)).map_or(vec![], |(with, bare)| with.gave_up(bare));
        let takes = format!("{:.2} GiB of card memory", crate::engine::direct_hbm::gib(route.beside().map_or(0, |b| b.encoders)));
        let (Some(without), true) = (without, refused.is_some() || !lost.is_empty()) else {
            cfg.per_model[i].1 = asked;
            tell();
            continue;
        };
        let (lost, what) = (lost.join(" and "), what());
        if !by_default {
            cfg.per_model[i].1 = asked;
            crate::engine::note(format!("[server] model '{id}': its {what} were asked for with --model-vision and take {takes}; without them it would also have {lost}"));
            continue;
        }
        let why = refused.unwrap_or_else(|| format!("they need {takes}, for which the model would give up {lost}"));
        let ask = format!("--model-vision {id}=<patches> asks for them");
        crate::engine::note(format!("[server] model '{id}' is served without {what}, which were on by default: {why}. {ask}"));
        cfg.per_model[i].1.images_left_out = Some(format!("this model is served without {what}: {why}"));
        *route = without;
    }
}

/// Effective `--parallel` count for alias `id`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn alias_parallel(cfg: &ServerConfig, id: &str) -> u64 {
    parallel_of(&cfg.per_model, cfg.parallel, id)
}

fn parallel_of(per_model: &[(String, crate::server::ModelRunOptions)], parallel: u64, id: &str) -> u64 {
    per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.parallel).unwrap_or(parallel)
}

/// The reader and schedule of Qwen4 alias `id` with `lanes`: none of its own with several.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn q4_choice(
    id: &str,
    lanes: u64,
    reader: Option<&str>,
    schedule: Option<&str>,
) -> Result<Option<crate::engine::qwen4::direct::Options>, String> {
    crate::engine::qwen4::direct::Options::routed(reader, schedule, lanes)
        .map_err(|e| format!("Direct alias {id}: {e}"))
}

/// Resolve and validate `--q4-direct-g2r1` and `--q4-direct-plan` for every routed
/// Qwen4 alias in `q4` (checking alias membership in `cfg.models` and each alias's
/// effective `--parallel` count) before calibration, side effects, or route planning.
// TODO(proof #1217): every routed Qwen4 alias resolves its reader and schedule
// against its effective lane count before calibration (`first_scales::ensure`) or card open.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn validate_q4_options(
    cfg: &ServerConfig,
    q4: Option<&DirectAliases<'_>>,
    reader: Option<&str>,
    schedule: Option<&str>,
) -> Result<BTreeMap<String, Option<crate::engine::qwen4::direct::Options>>, String> {
    let Some(q4) = q4.filter(|a| !a.ids.is_empty()) else {
        if reader.is_some() || schedule.is_some() {
            return Err("Qwen4 schedule flags require --q4-direct-model".into());
        }
        return Ok(BTreeMap::new());
    };
    let mut resolved = BTreeMap::new();
    for id in q4.ids {
        if !cfg.models.iter().any(|m| m.id == *id) {
            return Err("missing Direct alias".into());
        }
        resolved.insert(id.clone(), q4_choice(id, alias_parallel(cfg, id), reader, schedule)?);
    }
    Ok(resolved)
}

/// The load of the Direct Qwen3 alias `id`, as its owner gets it: its lanes and context, drafter and
/// lookup rows are checked. It reads no table of activation scales.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn q3_config(cfg: &ServerConfig, id: &str, dir: &std::path::Path) -> Result<Qwen3Config, String> {
    let told = |e: String| format!("Direct alias {id}: {e}");
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let par = alias_parallel(cfg, id);
    let is_embed = embeds(cfg, id);
    // one slot's share of the model's context (the total of its slots)
    let budget = super::super::ctx_budget::CtxBudget::of(cfg, id);
    let req_ctx = budget.per_slot().map_err(told)?;
    if is_embed {
        if par == 0 || !crate::engine::qwen3::direct_context_supported(req_ctx) {
            return Err(format!(
                "Direct alias {id} (--parallel {par}) requires at least one slot and a per-slot context that is a multiple of 4096 up to {}, got {req_ctx} per slot ({} in total)",
                crate::engine::qwen3::DIRECT_REACH, budget.total
            ));
        }
        let (mut plan, _) = engine_config_of(cfg, id, dir, served_max_ctx(cfg, id, dir));
        plan.embed_mode = true;
        plan.lanes = par;
        let spec = crate::engine::model_spec(dir).map_err(told)?;
        crate::engine::fp8_graph::check_gguf_precision(plan.precision, &spec).map_err(told)?;
        configure_dspine(&mut plan);
        validate_dspine(&plan).map_err(told)?;
        return Ok(plan);
    }
    if par > 1 {
        if par > 64 || !crate::engine::qwen3::direct_context_supported(req_ctx) {
            return Err(format!(
                "Direct alias {id} batched mode (--parallel {par}) requires 2..=64 lanes and a context that is a multiple of 4096 up to {} per lane, got {req_ctx} per lane ({} in total)",
                crate::engine::qwen3::DIRECT_REACH, budget.total
            ));
        }
    } else if par != 1 || !crate::engine::qwen3::direct_context_supported(own.and_then(|o| o.max_ctx).unwrap_or(cfg.max_ctx)) {
        return Err(format!(
            "Direct alias {id} requires a context that is a multiple of 4096 up to {} and one lane",
            crate::engine::qwen3::DIRECT_REACH
        ));
    }
    let (mut plan, _) = engine_config_of(cfg, id, dir, served_max_ctx(cfg, id, dir));
    if par > 1 {
        if plan.lanes <= 1 && plan.prefix_slots > 1 && own.is_some_and(|o| !o.moe_lanes) {
            let slots_desc = if plan.prefix_cache_asked {
                format!("--prefix-cache {}", plan.prefix_slots)
            } else {
                format!("default --prefix-cache {}", plan.prefix_slots)
            };
            return Err(told(format!(
                "--moe-lanes {id}=off leaves one lane (overriding --parallel {par}), and Direct Qwen3 keeps at most one resident prefix on one lane ({slots_desc}); omit --moe-lanes {id}=off or pass --parallel {id}=1 / --prefix-cache 1"
            )));
        }
        configure_block(&mut plan);
        validate_q3_batch(&plan).map_err(told)?;
    } else {
        configure_dspine(&mut plan);
        validate_dspine(&plan).map_err(told)?;
    }
    Ok(plan)
}

/// The load of the Direct Qwen4 alias `id`, as its owner gets it, and its model with routed experts: the
/// lanes, context, options and per-layer table are checked, its reader and schedule by
/// [`validate_q4_options`]. The weight formats are resolved behind it,
/// from the table of activation scales where they need one.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn q4_config(cfg: &ServerConfig, id: &str, dir: &std::path::Path) -> Result<(Qwen3Config, crate::model_spec::ModelSpec), String> {
    let told = |e: String| format!("Direct alias {id}: {e}");
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let par = alias_parallel(cfg, id);
    // one lane's share of the model's context (the total of its lanes)
    let req_ctx = super::super::ctx_budget::CtxBudget::of(cfg, id).per_slot().map_err(told)?;
    let ple_reserve = Some(if super::super::prefix_cache_of(cfg, id).0 == 0 { 0 } else { cfg.cache_ram_bytes.unwrap_or(0) });
    let plan = if par > 1 {
        q4_lanes(par, req_ctx, own).map_err(|e| format!("Direct alias {id} {e}"))?;
        let (mut plan, _) = engine_config_of(cfg, id, dir, req_ctx);
        own_format(&mut plan);
        validate_q4_batch(&plan).map_err(told)?;
        Qwen3Config { lanes: par, max_ctx: req_ctx, ..plan }
    } else {
        if !(KV_CHUNK..=1_048_576).contains(&req_ctx) || !req_ctx.is_multiple_of(KV_CHUNK)
            || own.is_some_and(|o| o.own_mtp || o.pooling.is_some() || o.embed_batch.is_some())
        {
            return Err(format!("Direct alias {id} requires one lane at multiples of 4096 up to 1048576, and no MTP or embeddings"));
        }
        let (mut plan, _) = engine_config_of(cfg, id, dir, served_max_ctx(cfg, id, dir));
        own_format(&mut plan);
        validate_options(&plan).map_err(told)?;
        // TODO(proof #1217): explicit `--draft-model <id>=off` resolves identically to an omitted drafter on single-lane Direct Qwen4.
        let requested = super::super::fusion::selected(cfg, id) || own.is_some_and(has_draft_dir);
        if requested != plan.spec.is_some() {
            return Err(format!("Direct alias {id} has inconsistent Direct verifier settings"));
        }
        plan
    };
    crate::engine::qwen4_ple::plan_direct_ple_dir(dir, plan.ple_tier, ple_reserve).map_err(told)?;
    let mut spec = crate::engine::model_spec(dir)?;
    if !crate::engine::mme_moe::v2_model(&spec) {
        return Err(format!("Direct alias {id} requires Qwen4-35B-A3B"));
    }
    spec.moe_routed = true;
    let mut plan = plan;
    if par <= 1 {
        configure_verifier(&mut plan);
    }
    Ok((plan, spec))
}

/// The load of the Direct Muse Glimmer alias `id`, as its owner gets it. It reads no table of activation
/// scales.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn mg_config(cfg: &ServerConfig, id: &str, dir: &std::path::Path) -> Result<Qwen3Config, String> {
    let told = |e: String| format!("Direct alias {id}: {e}");
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let par = alias_parallel(cfg, id);
    // one lane's share of the model's context (the total of its lanes)
    let req_ctx = super::super::ctx_budget::CtxBudget::of(cfg, id).per_slot().map_err(told)?;
    let bad_common = own.is_some_and(|o| o.own_mtp || o.ple_tier.is_some() || o.pooling.is_some() || o.embed_batch.is_some());
    if par == 0 || par > 64 || bad_common {
        return Err(format!("Direct alias {id} requires 1..=64 lanes, no MTP, expert cache or embedding options"));
    }
    if par == 1 && req_ctx > 1_048_576 {
        return Err(format!("Direct alias {id} requires context at most 1048576 for 1 lane"));
    }
    if par > 1 {
        crate::engine::muse_glimmer::direct::batch::lane_context(par as u32, req_ctx)
            .map_err(|e| format!("Direct alias {id} batched mode (--parallel {par}): {e}"))?;
    }
    let (plan, _) = engine_config_of(cfg, id, dir, served_max_ctx(cfg, id, dir));
    crate::engine::muse_glimmer::direct::descriptor(&plan).map_err(told)?;
    Ok(plan)
}

/// The owner of every alias, planned from `cfg`. `preflight` also opens the shared NIC profiles.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(in crate::server) fn routes_of(
    cfg: &ServerConfig,
    [q3, q4, mg, g4, ik2, nc]: PerFamily<Option<DirectAliases<'_>>>,
    reader: Option<&str>,
    schedule: Option<&str>,
    preflight: bool,
) -> Result<Routes, String> {
    use crate::engine::qwen4::direct;
    let q4_options = validate_q4_options(cfg, q4.as_ref(), reader, schedule)?;
    let mut routes = Routes::new();
    crate::nic::options::set_several_models(cfg.models.len() > 1);
    let owner_refs: PerFamily<Option<&DirectAliases<'_>>> = [
        q3.as_ref(),
        q4.as_ref(),
        mg.as_ref(),
        g4.as_ref(),
        ik2.as_ref(),
        nc.as_ref(),
    ];
    for (target, aliases) in FAMILIES.iter().zip(owner_refs) {
        let Some(aliases) = aliases else { continue };
        for id in aliases.ids {
            check_direct_server_step(cfg, id, target.engine.label())
                .map_err(|e| format!("Direct alias {id}: {e}"))?;
            // (no taps, so no probes)
            if !takes_taps(cfg, id) {
                continue;
            }
            choose_probes(cfg, id).map_err(|e| format!("Direct alias {id}: {e}"))?;
        }
    }
    if let Some(DirectAliases { ids, h6, profile }) = &q3 {
        if !h6.is_file() {
            return Err("--q3-direct-model needs an H6 file".into());
        }
        let mut profiles = std::collections::BTreeSet::new();
        for id in *ids {
            crate::nic::options::with_configured_for(id, || -> Result<(), String> {
                let entry = cfg
                    .models
                    .iter()
                    .find(|m| m.id == *id)
                    .ok_or("missing Direct alias")?;
                let plan = q3_config(cfg, id, &entry.dir)?;
                let profile = nic_profile_of(cfg, id, profile.clone());
                let routed = crate::engine::model_spec(&entry.dir)?.is_moe();
                profiles.extend(profile.clone().map(|p| (p, routed)));
                if routed {
                    crate::engine::direct_owner::check_routed_images().map_err(|e| format!("Direct alias {id}: {e}"))?;
                }
                let _caps = crate::engine::insight::direct::profile::enter_profile_lazy(|| {
                    if routed { profile.as_deref().and_then(|_| crate::engine::direct_owner::routed_nic_root()) } else { profile.clone() }
                });
                if plan.lanes > 1 && !plan.embed_mode {
                    let plan = crate::engine::qwen3::direct::serving_lanes(&plan, profile.is_some());
                    routes.insert(id.clone(), Route::planned(id, plan, |(bytes, beside)| Route::Q3Batch { h6: h6.clone(), profile, bytes, beside: Some(beside) })?);
                    return Ok(());
                }
                let bytes = crate::engine::qwen3::direct::serving_bytes(&plan, profile.is_some());
                let images = plan.vision_max_patches > 0;
                routes.insert(
                    id.clone(),
                    Route::planned(id, bytes, |bytes| Route::DSpine {
                        h6: h6.clone(),
                        profile: profile.clone(),
                        images,
                        bytes,
                    })?,
                );
                Ok(())
            })?;
        }
        for (p, routed) in profiles.iter().filter(|_| preflight) {
            direct::worker::preflight_dspine(h6, p, *routed)?;
        }
    }
    if let Some(DirectAliases { ids, h6, profile }) = q4 {
        if !h6.is_file() {
            return Err("--q4-direct-model needs an H6 file".into());
        }
        let mut need_preflight = false;
        for id in ids {
            crate::nic::options::with_configured_for(id, || -> Result<(), String> {
                let entry = cfg
                    .models
                    .iter()
                    .find(|m| m.id == *id)
                    .ok_or("missing Direct alias")?;
                need_preflight = true;
                let (plan, mut spec) = q4_config(cfg, id, &entry.dir)?;
                direct::resolve_formats(&plan, &mut spec).map_err(|e| format!("Direct alias {id}: {e}"))?;
                let profile = profile.clone();
                let _caps = crate::engine::insight::direct::profile::enter_profile(profile.as_deref());
                if plan.lanes > 1 {
                    routes.insert(
                        id.clone(),
                        Route::planned(id, direct::batch_worker::serving_lanes(&plan, &spec, profile.is_some()), |(bytes, beside)| Route::Q4Batch {
                            h6: h6.clone(),
                            profile,
                            bytes,
                            beside: Some(beside),
                        })?,
                    );
                    return Ok(());
                }
                let options = q4_options
                    .get(id)
                    .and_then(|o| *o)
                    .ok_or_else(|| format!("Direct alias {id}: missing resolved Qwen4 Direct options"))?;
                let bytes = options.verifier_bytes(&spec, &plan, profile.is_some());
                routes.insert(
                    id.clone(),
                    Route::planned(id, bytes, |bytes| Route::Qwen4 { h6: h6.clone(), profile, bytes })?,
                );
                Ok(())
            })?;
        }
        if need_preflight && preflight {
            // (lanes without a profile are checked behind [`leave_out_images`], which may add some)
            if let Some(ref p) = profile {
                direct::worker::preflight(&h6, p)?;
            }
        }
    }
    if let Some(DirectAliases { ids, h6, profile: nic }) = mg {
        if !h6.is_file() {
            return Err("--mg-direct-model needs an H6 file".into());
        }
        for id in ids {
            crate::nic::options::with_configured_for(id, || -> Result<(), String> {
                let entry = cfg
                    .models
                    .iter()
                    .find(|m| m.id == *id)
                    .ok_or("missing Direct alias")?;
                let qcfg = mg_config(cfg, id, &entry.dir)?;
                use crate::engine::muse_glimmer::direct::{serving_bytes_for, serving_lanes};
                let _caps = crate::engine::insight::direct::profile::enter_profile(nic.as_deref());
                let plan = if qcfg.lanes > 1 { serving_lanes(&qcfg, nic.is_some()).map(|(n, b)| (n, Some(b))) } else { serving_bytes_for(&qcfg, nic.is_some()).map(|n| (n, None)) };
                routes.insert(id.clone(), Route::planned(id, plan, |(bytes, beside)| Route::Glimmer { h6: h6.clone(), profile: nic.clone(), bytes, beside })?);
                Ok(())
            })?;
        }
        if let Some(p) = nic.as_ref().filter(|_| preflight) {
            crate::engine::insight::direct::stock::preflight(p)?;
        }
    }
    if let Some(DirectAliases { ids, h6, profile: nic }) = g4 {
        if !h6.is_file() {
            return Err("--g4-direct-model needs an H6 file".into());
        }
        for id in ids {
            crate::nic::options::with_configured_for(id, || -> Result<(), String> {
                let entry = cfg.models.iter().find(|m| m.id == *id).ok_or("missing Direct alias")?;
                let ctx = served_max_ctx(cfg, id, &entry.dir);
                let (qcfg, _) = engine_config_of(cfg, id, &entry.dir, ctx);
                use crate::engine::gemma4::direct::{serving_bytes, serving_lanes};
                let _caps = crate::engine::insight::direct::profile::enter_profile(nic.as_deref());
                let plan = if qcfg.lanes > 1 { serving_lanes(&qcfg, nic.is_some()).map(|(n, b)| (n, Some(b))) } else { serving_bytes(&qcfg, nic.is_some()).map(|n| (n, None)) };
                routes.insert(id.clone(), Route::planned(id, plan, |(bytes, beside)| Route::Gemma4 { h6: h6.clone(), profile: nic.clone(), bytes, beside })?);
                Ok(())
            })?;
        }
        if let Some(p) = nic.as_ref().filter(|_| preflight) {
            crate::engine::insight::direct::stock::preflight(p)?;
        }
    }
    if let Some(DirectAliases { ids, h6, profile }) = ik2 {
        if !h6.is_file() {
            return Err("--ik2-direct-model needs an H6 file".into());
        }
        for id in ids {
            crate::nic::options::with_configured_for(id, || -> Result<(), String> {
                let entry = cfg.models.iter().find(|m| m.id == *id).ok_or("missing Direct alias")?;
                let ctx = served_max_ctx(cfg, id, &entry.dir);
                let (qcfg, _) = engine_config_of(cfg, id, &entry.dir, ctx);
                crate::engine::direct_owner::check_routed_images().map_err(|e| format!("Direct alias {id}: {e}"))?;
                let nic = nic_profile_of(cfg, id, profile.clone());
                let _caps = crate::engine::insight::direct::profile::enter_profile_lazy(|| {
                    crate::engine::inkling2::direct::worker::own_profile(nic.as_deref())
                });
                let bytes = crate::engine::inkling2::direct::worker::serving_bytes(&qcfg, nic.is_some());
                routes.insert(id.clone(), Route::planned(id, bytes, |bytes| Route::Inkling2 { h6: h6.clone(), profile: nic, bytes })?);
                Ok(())
            })?;
        }
    }
    if let Some(DirectAliases { ids, h6, profile }) = nc {
        if !h6.is_file() {
            return Err("--nemochonk-direct-model needs an H6 file".into());
        }
        use crate::engine::nemochonk::runtime::engine as nc_engine;
        for id in ids {
            crate::nic::options::with_configured_for(id, || -> Result<(), String> {
                let entry = cfg.models.iter().find(|m| m.id == *id).ok_or("missing Direct alias")?;
                let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
                let ctx = served_max_ctx(cfg, id, &entry.dir);
                let (qcfg, _) = engine_config_of(cfg, id, &entry.dir, ctx);
                if qcfg.vision_max_patches == 0 && own.is_some_and(|o| {
                    o.vision_patches != Some(0) && (o.vision_patches.is_some() || o.vision_device.is_some())
                }) {
                    return Err(format!("Direct alias {id}: requested vision tower is unavailable"));
                }
                if !own.is_some_and(|o| o.own_mtp) && own.and_then(|o| o.draft_model.as_deref()).is_some() {
                    return Err(format!(
                        "Direct alias {id}: NemoChonk Direct takes --draft-model {id}=mtp or {id}=off"
                    ));
                }
                let explicit_budgets = if cfg.mock_engine.is_some()
                    || (cfg!(test) && !crate::engine::direct_hbm::has_test_probes())
                {
                    let pci_list = nc_engine::resolve_cards_list(qcfg.cards.as_deref())
                        .map_err(|e| format!("Direct alias {id}: {e}"))?;
                    let parsed = crate::engine::nemochonk::cards::pci::parse_pci_list(&pci_list)
                        .map_err(|e| format!("Direct alias {id}: {e}"))?;
                    Some(
                        parsed
                            .into_iter()
                            .map(crate::engine::nemochonk::cards::placement::CardBudget::test_hl225)
                            .collect(),
                    )
                } else {
                    None
                };
                // before any card is opened, like the rule for the network engines below
                let mut unhonoured = crate::engine::option_support::check_direct_served(
                    &qcfg,
                    crate::engine::option_support::DirectEngine::NemoChonk,
                    &server_wide_options(cfg),
                    crate::nic::options::several_models(),
                )
                .map_err(|e| format!("Direct alias {id}: {e}"))?;
                for u in &unhonoured {
                    eprintln!("[server] model '{id}' is served without {} ({})", u.flag, u.why);
                }
                // Share the exact admission and placement inputs used by standalone Rust, CLI, and
                // live launch (`nc_engine::place_load`), so registry admission and server routes never
                // diverge on verify width, MTP staging, formats, or per-card budgets.
                let plan = nc_engine::place_load(&qcfg, profile.as_deref(), id, false, explicit_budgets);
                routes.insert(
                    id.clone(),
                    Route::planned(id, plan, |placed| {
                        for u in &placed.nic_policy.options_off {
                            eprintln!(
                                "[server] model '{id}' ({}-card): disabling {} ({})",
                                placed.cards, u.flag, u.why
                            );
                        }
                        let per_card_bytes = placed.per_card_bytes();
                        let per_card_usable = placed.per_card_usable();
                        let bytes = placed.card_bytes();
                        let route_profile = if placed.nic_policy.nic_cores_available_for_tools {
                            profile.clone()
                        } else {
                            None
                        };
                        Route::NemoChonk {
                            formats: placed.formats,
                            alias: id.clone(),
                            h6: h6.clone(),
                            profile: route_profile,
                            bytes,
                            per_card_bytes,
                            per_card_usable,
                            cards: placed.plan.cards,
                            transport: placed.plan.transport,
                            options_off: {
                                unhonoured.extend(placed.nic_policy.options_off);
                                unhonoured
                            },
                        }
                    })?,
                );
                Ok(())
            })?;
        }
    }
    Ok(routes)
}

/// The cards a load of an alias of `family` opens with the `--cards` list `asked`, or with none: whole
/// copies, or the ranks of NemoChonk, one engine. Both resolve the list as the load does.
#[cfg(target_os = "linux")]
fn cards_opened(family: ModelFamily, asked: Option<&str>) -> Result<usize, String> {
    if family != ModelFamily::NemoChonk {
        return crate::engine::multi_card::seat::copies(asked);
    }
    let list = crate::engine::nemochonk::runtime::engine::resolve_cards_list(asked)?;
    Ok(crate::engine::nemochonk::cards::pci::parse_pci_list(&list)?.len())
}

/// What a routed server refuses of its card, card queue and profile options without reading a file.
/// The CLI asks before its global options take effect. `cards`: those of an alias without its own.
// TODO(proof #1217): every alias names cards its load accepts, and with a queue, which
// grants one card, opens one.
pub fn check_routed_options(
    ids: PerFamily<&[String]>,
    per_model: &[(String, crate::server::ModelRunOptions)],
    cards: Option<&str>,
    queue: Option<&CardQueueConfig>,
    profile: &[crate::profiler::ProfileWindow],
) -> Result<(), String> {
    if queue.is_some_and(|g| g.owner.is_empty() || !g.dir.is_absolute()) {
        return Err("Direct routing requires a named card owner and absolute queue directory".into());
    }
    if !profile.is_empty() {
        return Err("Direct routing cannot use profile windows".into());
    }
    #[cfg(target_os = "linux")]
    for (target, ids) in FAMILIES.iter().zip(ids) {
        for id in ids {
            let own = per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.cards.as_deref());
            let opened = cards_opened(target.family, own.or(cards)).map_err(|e| format!("model '{id}': {e}"))?;
            if opened > 1 && queue.is_some() {
                return Err(format!("model '{id}': {ONE_QUEUE}"));
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (ids, per_model, cards);
    Ok(())
}

/// What a routed server refuses of the reader and the schedule of its Qwen4 aliases `ids`, without reading
/// a file. The CLI asks before it opens the H6 file. `parallel`: the lanes of an alias without its own.
/// Without an alias only the values are checked: the registry can still bring one.
// TODO(proof #1217): no H6 file is read, no global option set and no scales measured for a start
// whose own aliases do not run the named reader or schedule.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn check_q4_choice(
    ids: &[String],
    per_model: &[(String, crate::server::ModelRunOptions)],
    parallel: u64,
    reader: Option<&str>,
    schedule: Option<&str>,
) -> Result<(), String> {
    if ids.is_empty() {
        return crate::engine::qwen4::direct::Options::choose(reader, schedule, false).map(drop);
    }
    ids.iter().try_for_each(|id| q4_choice(id, parallel_of(per_model, parallel, id), reader, schedule).map(drop))
}

pub fn run_routed_server(
    cfg: ServerConfig,
    owners: PerFamily<Option<DirectAliases<'_>>>,
    reader: Option<&str>,
    schedule: Option<&str>,
) -> Result<(), String> {
    run_routed_server_with_defaults(cfg, owners, DirectDefaults::from_env(), reader, schedule)
}

pub fn run_routed_server_with_defaults(
    cfg: ServerConfig,
    owners: PerFamily<Option<DirectAliases<'_>>>,
    defaults: DirectDefaults,
    reader: Option<&str>,
    schedule: Option<&str>,
) -> Result<(), String> {
    run_routed_server_inner(cfg, owners, defaults, reader, schedule, false, None)
}

/// Entry point for registry-only or image-plus-registry startup where a managed
/// registry may add text models after CLI parsing. `image_flags`: CLI flags for
/// falling back to `images::serve` if the registry adds no text models to an
/// image-only startup.
pub fn run_managed_server_with_defaults(
    cfg: ServerConfig,
    defaults: DirectDefaults,
    image_flags: Option<&[&str]>,
) -> Result<(), String> {
    run_routed_server_inner(cfg, Default::default(), defaults, None, None, true, image_flags)
}

/// Entry point for `run_server` when a managed registry may add text models to a
/// server that started without any text aliases on the command line (e.g. image-only
/// or registry-only startup).
pub(in crate::server) fn run_managed_server(cfg: ServerConfig) -> Result<(), String> {
    run_managed_server_with_defaults(cfg, DirectDefaults::from_env(), None)
}

fn run_routed_server_inner(
    mut cfg: ServerConfig,
    initial_owners: PerFamily<Option<DirectAliases<'_>>>,
    defaults: DirectDefaults,
    reader: Option<&str>,
    schedule: Option<&str>,
    allow_unrouted: bool,
    image_flags: Option<&[&str]>,
) -> Result<(), String> {
    // Calibration can open a card before the server itself starts.
    super::super::say_build();
    let managed = super::super::registry::managed();
    let mut selection = Selection::from_owners(&initial_owners, defaults, reader, schedule);
    if selection.has_any() {
        select_families(
            cfg.models.iter().map(|m| m.id.as_str()),
            selection.ids(),
        )?;
    }
    // The registry can still bring the Qwen4 alias that takes these selectors. Until then only their
    // values are checked: binding checks each restored alias, and the check after the restore refuses
    // selectors that no alias takes.
    // TODO(proof #1217): a managed start refuses unowned Qwen4 selectors only after its
    // restore, and always before calibration.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if managed && initial_owners[1].is_none() {
        crate::engine::qwen4::direct::Options::choose(reader, schedule, false)?;
    } else {
        validate_q4_options(&cfg, initial_owners[1].as_ref(), reader, schedule)?;
    }
    if managed && cfg.mock_engine.is_none() {
        check_owners(&cfg, &initial_owners)?;
        // Refuse a malformed CLI path before trying pending. The worker still
        // authenticates the H6 and Reports deployment for the restored owner.
        check_profile_dir(selection.defaults.q4_nic.as_deref())?;
    }
    if cfg.mock_engine.is_some() {
        crate::engine::direct_hbm::assume(crate::engine::direct_hbm::TEST_CARD_BYTES);
    }
    super::super::registry::restore_with(&mut cfg, Some(&mut selection))?;
    {
        use crate::weight_patch::view;
        view::clear_left(&view::place(cfg.cache_dir.as_deref()));
    }
    if allow_unrouted && !selection.has_any() {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(flags) = image_flags {
            if !cfg.models.is_empty()
                && cfg.models.iter().all(|m| m.dir.join("model_index.json").is_file())
            {
                return super::super::images::serve(cfg, flags);
            }
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let _ = image_flags;
        return super::super::run_server_with(cfg, None);
    }
    if cfg.mock_engine.is_none() && cfg.kernels_dir.as_os_str().is_empty() {
        return Err("missing --kernels <dir> (or GAUDIUM_KERNELS)".into());
    }
    let owners = selection.as_owners();
    select_families(
        cfg.models.iter().map(|m| m.id.as_str()),
        selection.ids(),
    )?;
    // Registry restore checked ownership. An option warned as unused cannot
    // enter route validation or calibration, but stays available for a new alias.
    let [reader, schedule] = if owners[1].as_ref().is_some_and(|a| !a.ids.is_empty()) {
        [reader, schedule]
    } else {
        [None, None]
    };
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    validate_q4_options(&cfg, owners[1].as_ref(), reader, schedule)?;
    // Scope `selection` on this thread during startup so a refused start never overwrites
    // process-wide `SELECTION`, while keeping `log_prefill_commit` and `check_owners` in order.
    let _startup_selection = scope_selection(&selection);
    let image_service = cfg!(all(target_os = "linux", target_arch = "x86_64"))
        && cfg.models.iter().any(|m| m.dir.join("model_index.json").is_file());
    if !image_service {
        let targets = owners.each_ref().map(|owner| {
            (owner.is_some(), owner.as_ref().is_some_and(|a| a.profile.is_some()))
        });
        crate::observatory::validate_targets(&targets)?;
    }
    super::super::fusion::settle(&mut cfg, managed)?;
    prepare(&mut cfg, owners.each_ref().map(Option::as_ref))?;
    let ids = owners.each_ref().map(|a| a.as_ref().map_or(&[][..], |a| a.ids));
    check_routed_options(ids, &cfg.per_model, None, cfg.card_queue.as_ref(), &cfg.profile)?;
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (owners, reader, schedule);
        Err("Direct workers require Linux x86-64".into())
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        log_prefill_commit(owners[1].as_ref().map_or(&[], |a| a.ids))?;
        // Scale calibration can open a card before route planning. Refuse a
        // conflicting explicit reader even before any other alias calibrates.
        crate::nic::options::set_several_models(cfg.models.len() > 1);
        if let Some(nc) = &owners[5] {
            for id in nc.ids {
                let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
                let cards = super::super::stage_cards_of(&cfg, id)?;
                crate::engine::multi_card::nic_policy::check_and_note_process_nic_policy(
                    cards, own.and_then(|o| o.nemochonk_transport).unwrap_or_default().kind,
                    id, nc.profile.is_some(),
                )?;
            }
        }
        if cfg.mock_engine.is_none() {
            check_owners(&cfg, &owners)?;
            for id in owners.iter().flatten().flat_map(|family| family.ids) {
                let dir = cfg.models.iter().find(|m| m.id == *id).ok_or("missing Direct alias")?.dir.clone();
                let spec = crate::engine::model_spec(&dir)?;
                super::super::check_model_cards(&cfg, id, &spec)?;
            }
        }
        super::super::check_startup_drafters(&cfg)?;
        let lanes_ready: &dyn Fn() -> Result<(), String> = &crate::engine::qwen4::direct::worker::preflight_lanes;
        // (the mock engine has no card to measure on)
        let unmeasured = if cfg.mock_engine.is_none() {
            measure_first(&cfg, &owners, [reader, schedule], lanes_ready, &crate::engine::first_scales::check_images, &super::super::context::capacity_for, &crate::engine::first_scales::ensure)?
        } else {
            BTreeSet::new()
        };
        super::super::fusion::settle(&mut cfg, managed)?;
        // (the mock engine plans as a card would and runs nothing, so it asks for no firmware)
        let mock = cfg.mock_engine.is_some();
        let capacities: BTreeMap<String, Result<Option<u64>, String>> = owners
            .iter()
            .flatten()
            .flat_map(|a| a.ids.iter())
            .map(|id| (id.clone(), super::super::context::capacity_for(&cfg, id)))
            .collect();
        let cap_for = |id: &str| capacities.get(id).and_then(|r| r.as_ref().ok().copied().flatten());
        let routes = crate::engine::fp8_pack::with_tables_to_come(unmeasured, || {
            planned_routes_for(
                &mut cfg,
                owners,
                [reader, schedule],
                (!mock).then_some(lanes_ready),
                &cap_for,
            )
        })?;
        // (a wrong option is told first: it needs no card)
        // TODO(proof #1217): every routed alias has readable physical HBM before
        // the server reserves its listener, including aliases that use the default card.
        for (id, cap) in capacities {
            cap.map_err(|e| format!("Direct alias {id}: {e}"))?;
        }
        super::super::shutdown::run_server_with_selection(
            cfg, Some(super::Comparison::Aliases(routes)), Some(selection),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_drafter_keeps_its_widths_and_an_option_no_direct_engine_takes() {
        use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};
        for method in [SpecMethod::DFlash2 { draft_model: "d".into() }, SpecMethod::DSpine { draft_model: "d".into() }] {
            for (lanes, widths) in [(1, vec![7, 15]), (2, vec![7])] {
                let mut cfg = Qwen3Config::new("missing".into(), "missing".into());
                cfg.lanes = lanes;
                cfg.spec = Some(SpecConfig { method: method.clone(), draft_k: vec![7, 15] });
                cfg.step.draft_block = Some(8);
                configure_dspine(&mut cfg);
                assert_eq!(cfg.spec.as_ref().unwrap().draft_k, widths);
                // (left for the engine's own admission to refuse, never dropped in silence)
                assert!(cfg.step.check_direct_step_flags("Direct Qwen3").unwrap_err().contains("--draft-block"));
            }
        }
    }

    #[test]
    fn aliases_select_exactly_one_owner() {
        let check = |ids: &[&str]| {
            selected(
                ["q4", "q4-fp8", "q4-direct"].into_iter(),
                &ids.iter().map(|id| id.to_string()).collect::<Vec<_>>(),
            )
        };
        assert!(check(&["q4-direct"]).is_ok());
        assert!(check(&["q4-direct", "q4"]).is_ok());
        assert!(check(&[]).is_err());
        assert!(check(&["q4", "q4", "q4-direct"]).is_err());
        assert!(check(&["Q4"]).is_err());
        assert!(check(&["q4", "q4-fp8", "q4-direct"]).is_ok());
        assert!(selected(["a", "a"].into_iter(), &["a".into()]).is_err());
    }

    #[test]
    fn route_selection_matches_only_selected_alias_ids() {
        use super::super::Comparison;
        let routes = Comparison::Aliases(Routes::from([(
            "q4-direct".to_owned(),
            Route::Qwen4 {
                h6: "unused-h6".into(),
                profile: Some("unused-profile".into()),
                bytes: 1,
            },
        )]));
        assert!(routes.host_readout("q4-direct").is_some());
        for id in ["q4", "q4-fp8", "q38", "q38-fp8", "Q4-DIRECT"] {
            assert!(routes.host_readout(id).is_none(), "{id}");
        }
    }

    #[test]
    fn batch_routes_reject_unwired_precision_and_support_host_readout() {
        use super::super::Comparison;
        for route in [
            Route::Q3Batch { h6: "unused".into(), profile: None, bytes: 1, beside: None },
            Route::Q4Batch { h6: "unused".into(), profile: None, bytes: 1, beside: None },
            Route::Inkling2 { h6: "unused".into(), profile: None, bytes: 1 },
        ] {
            let mut cfg = Qwen3Config::new("missing".into(), "missing".into());
            cfg.max_ctx = 8192;
            cfg.lanes = if matches!(route, Route::Inkling2 { .. }) { 1 } else { 2 };
            validate_batch(&cfg).unwrap();
            // Inkling 2 converts its experts, and nothing else yet.
            let converts = matches!(route, Route::Inkling2 { .. });
            for mode in [WeightPrecision::Fp8, WeightPrecision::HybridMoeFp8].into_iter().take(if converts { 1 } else { 2 }) {
                cfg.precision = mode;
                // (the family refuses the format of experts it has none of)
                cfg.fp8_act = Some("scales".into());
                match route {
                    Route::Q4Batch { .. } => validate_q4_batch(&cfg).unwrap(),
                    _ => validate_batch(&cfg).unwrap(),
                }
            }
            cfg.kv_dtype = crate::decisions::KvDtype::KvFp8;
            if matches!(route, Route::Q3Batch { .. }) {
                validate_q3_batch(&cfg).unwrap();
                (cfg.kv_dtype, cfg.kv_fp8_values) = (crate::decisions::KvDtype::KvBf16, Some(true));
                validate_q3_batch(&cfg).unwrap();
                cfg.kv_dtype = crate::decisions::KvDtype::KvK8v4;
            }
            assert!(matches!(route.load(&cfg, None), Err(e) if e.contains("only implements") && e.contains("BF16")));
            let routes = Comparison::Aliases(Routes::from([("batch".into(), route)]));
            assert_eq!(routes.host_readout("batch"), Some(true));
            assert_eq!(routes.host_readout("graph"), None);
        }
    }

    #[test]
    fn several_lanes_take_an_fp8_output_layer_on_the_qwen3_family_only() {
        use crate::engine::lm_head::LmHeadPrecision;
        let mut cfg = Qwen3Config::new("model".into(), "kernels".into());
        cfg.lanes = 3;
        cfg.max_ctx = 8192;
        cfg.precision = WeightPrecision::Fp8All;
        cfg.lm_head = LmHeadPrecision::Fp8;
        validate_q3_batch(&cfg).unwrap();
        assert_eq!(cfg.lm_head, LmHeadPrecision::Fp8);
        assert!(validate_q4_batch(&cfg).is_err());
        cfg.lm_head = LmHeadPrecision::Fp8Amax;
        assert!(validate_q3_batch(&cfg).is_err());
    }

    /// Lanes take the scales of an FP8 checkpoint without `--precision`, and refuse them beside a
    /// BF16 one, which would not use them.
    #[test]
    fn lanes_take_the_scales_of_an_fp8_checkpoint() {
        let dir = std::env::temp_dir().join(format!("gaudium-q3-lanes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = Qwen3Config::new(dir.clone(), "kernels".into());
        (cfg.max_ctx, cfg.lanes, cfg.fp8_act) = (8192, 2, Some("scales".into()));
        cfg.kv_dtype = crate::decisions::KvDtype::KvFp8;
        for (quantized, takes) in [(r#""quantization_config": {"quant_method": "fp8"},"#, true), ("", false)] {
            let config = format!(
                r#"{{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", {quantized}
                "hidden_size": 4096, "intermediate_size": 12288, "vocab_size": 151936, "num_hidden_layers": 36,
                "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128}}"#
            );
            std::fs::write(dir.join("config.json"), config).unwrap();
            assert_eq!(validate_q3_batch(&cfg).is_ok(), takes, "{:?}", validate_q3_batch(&cfg));
            // asked for, they are taken either way
            validate_q3_batch(&Qwen3Config { precision: WeightPrecision::Fp8, ..cfg.clone() }).unwrap();
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Where the owner of several lanes opens no single one, the load that makes a model's probes takes
    /// the owner of one lane, with the settings that owner has at a start.
    #[test]
    fn a_model_of_several_lanes_makes_its_probes_with_the_owner_of_one() {
        let of = |lanes: u64, images: u64| Qwen3Config {
            lanes,
            max_ctx: 32_768,
            vision_max_patches: images,
            prefix_slots: 4,
            ..Qwen3Config::new("missing".into(), "missing".into())
        };
        let q3 = || Route::Q3Batch { h6: "h6".into(), profile: Some("nic".into()), bytes: 7, beside: None };
        let q4 = || Route::Q4Batch { h6: "h6".into(), profile: Some("nic".into()), bytes: 7, beside: None };
        for asked in [0, 4096] {
            let mut cfg = of(1, asked);
            let owner = q3().of_one_lane(&cfg).unwrap();
            owner.configure(&mut cfg);
            validate_dspine(&cfg).unwrap();
            assert_eq!(cfg.prefix_slots, 1);
            let Route::DSpine { h6, profile, bytes: 7, images } = owner else { panic!("another owner") };
            assert_eq!((h6, profile, images), ("h6".into(), Some("nic".into()), asked > 0));
        }
        let mut cfg = of(1, 0);
        let owner = q4().of_one_lane(&cfg).unwrap();
        owner.configure(&mut cfg);
        validate_options(&cfg).unwrap();
        let Route::Qwen4 { h6, profile, bytes: 7 } = owner else { panic!("another owner") };
        assert_eq!((h6, profile), ("h6".into(), Some("nic".into())));
        // several lanes stay with their own, and the other families' owners open any number
        assert!(q3().of_one_lane(&of(2, 0)).is_none() && q4().of_one_lane(&of(2, 0)).is_none());
        for owner in [
            Route::Glimmer { h6: "h6".into(), profile: None, bytes: 7, beside: None },
            Route::Gemma4 { h6: "h6".into(), profile: None, bytes: 7, beside: None },
        ] {
            assert!(owner.of_one_lane(&of(1, 0)).is_none());
        }
    }

    /// Every check between an alias of several lanes and its worker lets images through, with a drafter
    /// and without.
    #[test]
    fn the_qwen4_lanes_take_images() {
        use super::super::super::ModelRunOptions;
        use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};
        use crate::decisions::VisDevice::{VisCard, VisHost};
        for device in [VisCard, VisHost] {
            for method in [None, Some(SpecMethod::DFlash2 { draft_model: "drafter".into() })] {
                let mut own = ModelRunOptions { vision_patches: Some(4096), vision_device: Some(device), draft_model: method.as_ref().map(|_| "drafter".into()), ..Default::default() };
                resolve_lanes(&mut own, crate::model_spec::ModelFamily::Qwen4Moe, false, None, true).unwrap();
                q4_lanes(4, 65_536, Some(&own)).unwrap();
                let cfg = Qwen3Config {
                    lanes: 4,
                    max_ctx: 65_536,
                    vision_max_patches: 4096,
                    vision_device: device,
                    spec: method.map(|method| SpecConfig { method, draft_k: vec![] }),
                    ..Qwen3Config::new("missing".into(), "missing".into())
                };
                validate_q4_batch(&cfg).unwrap();
            }
        }
        for (lanes, ctx, own) in [(1, 4096, None), (65, 4096, None), (2, 4097, None), (2, 2 << 20, None), (2, 4096, Some(ModelRunOptions { own_mtp: true, ..Default::default() }))] {
            assert!(q4_lanes(lanes, ctx, own.as_ref()).is_err());
        }
    }

    /// The lanes of Qwen4 take a DFlash2 drafter and no other; those of Qwen3 either block drafter.
    #[test]
    fn the_lanes_of_a_family_take_its_drafters() {
        use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};
        let cfg = |method: Option<SpecMethod>| Qwen3Config {
            spec: method.map(|method| SpecConfig { method, draft_k: vec![] }),
            lanes: 2,
            ..Qwen3Config::new("missing".into(), "missing".into())
        };
        let flash = || SpecMethod::DFlash2 { draft_model: "drafter".into() };
        assert!(validate_q4_batch(&cfg(None)).is_ok() && validate_q4_batch(&cfg(Some(flash()))).is_ok());
        assert!(validate_q4_batch(&cfg(Some(SpecMethod::DFusion))).is_err());
        assert!(validate_q4_batch(&cfg(Some(SpecMethod::DSpine { draft_model: "drafter".into() }))).is_err());
        assert!(validate_batch(&cfg(Some(flash()))).is_err());
        for (method, takes) in [(None, true), (Some(flash()), true), (Some(SpecMethod::DSpine { draft_model: "drafter".into() }), true), (Some(SpecMethod::DFusion), false)] {
            assert_eq!(validate_q3_batch(&cfg(method)).is_ok(), takes);
        }
    }

    #[test]
    fn glimmer_reads_rows_at_every_lane_count() {
        // one lane: the request's own picker; batched: the parent's, per lane
        use super::super::Comparison;
        for lanes in [1, 2, 64] {
            let route = Route::Glimmer { h6: "unused".into(), profile: None, bytes: 1, beside: None };
            let routes = Comparison::Aliases(Routes::from([("glimmer".into(), route)]));
            assert_eq!(routes.host_readout("glimmer"), Some(true));
            let family = crate::model_spec::ModelFamily::MuseGlimmer;
            assert!(crate::engine::has_logprob_readout(family, lanes));
            assert!(crate::engine::applies_penalties(family, lanes));
        }
    }

    #[test]
    fn direct_rejects_unsupported_options_before_selecting_an_owner() {
        let cfg = || Qwen3Config::new("missing-model".into(), "missing-kernels".into());
        validate_options(&cfg()).unwrap();
        // no drafter: any context, with images
        for (ctx, patches) in [(8192, 0), (262_144, 256), (1_048_576, 8192)] {
            let mut c = cfg();
            (c.max_ctx, c.vision_max_patches) = (ctx, patches);
            validate_options(&c).unwrap();
        }
        for mutate in [
            (|c: &mut Qwen3Config| c.lanes = 2) as fn(&mut Qwen3Config),
            |c| c.max_ctx = 8192 + 512,
            |c| c.max_ctx = 1_048_576 + 4096,
            |c| c.embed_mode = true,
            |c| c.fp8_act = Some("scales".into()),
            |c| c.kv_dtype = crate::decisions::KvDtype::KvFp8,
            |c| c.moe_cache_mb = 128,
            |c| c.ple_tier = Some("hbm".parse().unwrap()),
            |c| c.ple_tier = Some("hbm:8g,ram:16g,nvme".parse().unwrap()),
        ] {
            let mut c = cfg();
            mutate(&mut c);
            assert!(validate_options(&c).is_err());
        }
        // Direct Qwen4 (1-lane and batch) accepts auto, ram, partial ram, and nvme, while Q3Batch refuses ple_tier.
        for spec in ["auto", "ram", "ram:16g,nvme", "nvme"] {
            let mut c = cfg();
            c.ple_tier = Some(spec.parse().unwrap());
            validate_options(&c).unwrap();
            validate_q4_batch(&c).unwrap();
            assert!(validate_batch(&c).is_err());
        }
        let mut hbm_batch = cfg();
        hbm_batch.ple_tier = Some("hbm".parse().unwrap());
        assert!(validate_q4_batch(&hbm_batch).is_err());
    }

    #[test]
    fn a_verifier_keeps_its_prompt_positions_on_the_card_only() {
        use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};
        let mut c = Qwen3Config::new("model".into(), "kernels".into());
        c.prefix_slots = 3;
        let q4 = Route::Qwen4 {
            h6: "h".into(),
            profile: Some("nic".into()),
            bytes: 16,
        };
        c.spec = Some(SpecConfig {
            method: SpecMethod::DFlash2 {
                draft_model: "draft".into(),
            },
            draft_k: vec![],
        });
        validate_options(&c).unwrap();
        for precision in [WeightPrecision::Fp8, WeightPrecision::HybridMoeFp8, WeightPrecision::Fp8All] {
            let mut fp8 = c.clone();
            fp8.precision = precision;
            fp8.fp8_act = Some("scales".into());
            validate_options(&fp8).unwrap();
            // converted weights run on the block verifier, one lane, with a BF16 KV
            fp8.lanes = 2;
            assert!(validate_options(&fp8).is_err());
            fp8.lanes = 1;
            fp8.kv_dtype = crate::decisions::KvDtype::KvFp8;
            assert!(validate_options(&fp8).is_err());
            fp8.kv_dtype = c.kv_dtype;
            // with or without a drafter
            fp8.spec = None;
            validate_options(&fp8).unwrap();
        }
        // Both single-lane and multi-lane Qwen4 Direct accept --steer (and still refuse --embed-mode).
        let mut steered = c.clone();
        steered.steer_file = Some(crate::steer::Source { path: "patch.json".into(), model: None });
        validate_options(&steered).unwrap();
        steered.lanes = 2;
        validate_q4_batch(&steered).unwrap();
        let mut embed = steered.clone();
        embed.embed_mode = true;
        assert!(validate_q4_batch(&embed).is_err());
        q4.configure(&mut c);
        assert_eq!(c.prefix_slots, 3, "a block verifier keeps --prefix-cache positions on the card");
        assert_eq!(c.prefix_ram_reservation, Some(0));
        c.spec.as_mut().unwrap().draft_k = vec![7];
        assert!(validate_options(&c).is_err());
        c.spec = Some(SpecConfig {
            method: SpecMethod::DSpine {
                draft_model: "draft".into(),
            },
            draft_k: vec![],
        });
        assert!(validate_options(&c).is_err());
    }

    #[test]
    fn one_worker_family_per_alias() {
        let ids = ["default", "bf", "fp", "q4"];
        let q3 = ["bf".into(), "fp".into()];
        assert!(select_families(ids.into_iter(), [&q3, &["q4".into()], &[], &[], &[], &[]]).is_ok());
        assert!(select_families(ids.into_iter(), [&q3, &["bf".into()], &[], &[], &[], &[]]).is_err());
        assert!(select_families(ids.into_iter(), [&["bf".into(), "bf".into()], &[], &[], &[], &[], &[]]).is_err());
        assert!(select_families(ids.into_iter(), [&["FP".into()], &[], &[], &[], &[], &[]]).is_err());
        assert!(select_families(["bf", "fp"].into_iter(), [&q3, &[], &[], &[], &[], &[]]).is_ok());
        // a Gemma 4 or NemoChonk alias is one family's alone too
        assert!(select_families(ids.into_iter(), [&q3, &[], &[], &[], &["q4".into()], &[]]).is_ok());
        assert!(select_families(ids.into_iter(), [&q3, &[], &[], &[], &[], &["q4".into()]]).is_ok());
        assert!(select_families(ids.into_iter(), [&q3, &[], &[], &["fp".into()], &[], &[]]).is_err());
    }

    #[test]
    fn image_policy_is_resolved_per_dspine_alias() {
        use super::super::super::ModelRunOptions;
        use crate::decisions::VisDevice::{VisCard, VisHost};
        let mut own = ModelRunOptions::default();
        assert!(resolve_tower(&mut own, Some(VisCard), false, false).is_err());
        assert!(resolve_tower(&mut own, Some(VisCard), true, false).is_ok());
        own.vision_device = None;
        own.draft_model = Some("draft".into());
        resolve_tower(&mut own, None, false, false).unwrap();
        assert!(own.vision_device.is_none());
        // the server's default, then the alias's own choice
        for images in [VisCard, VisHost] {
            own.vision_device = None;
            resolve_tower(&mut own, Some(images), false, false).unwrap();
            assert!(own.vision_device == Some(images));
        }
        own.vision_patches = Some(2048);
        for device in [VisCard, VisHost] {
            own.vision_device = Some(device);
            resolve_tower(&mut own, Some(VisHost), false, false).unwrap();
            assert!(own.vision_device == Some(device));
        }
        assert_eq!(own.vision_patches, Some(2048));
        own.vision_device = None;
        resolve_tower(&mut own, None, false, false).unwrap();
        assert!(own.vision_device == Some(VisCard));
        own.vision_patches = Some(0);
        own.vision_device = None;
        resolve_tower(&mut own, Some(VisCard), false, false).unwrap();
        assert!(own.vision_device.is_none());
        assert_eq!(own.vision_patches, Some(0));
    }

    /// The lanes of these families see what one lane sees; an alias whose lanes read text alone runs
    /// without the images the server gives every model, and is refused where it names some itself.
    #[test]
    fn several_lanes_read_images_where_the_family_can() {
        use super::super::super::ModelRunOptions;
        use crate::model_spec::ModelFamily::{Inkling2, MuseGlimmer, Qwen35Dense, Qwen4Moe};
        use crate::decisions::VisDevice::{VisCard, VisHost};
        let with = |family, patches, device, server, tiles| {
            let mut own = ModelRunOptions { vision_patches: patches, vision_device: device, ..Default::default() };
            resolve_lanes(&mut own, family, false, server, tiles).map(|()| (own.vision_patches, own.vision_device))
        };
        let resolved = |family, patches, device, server| with(family, patches, device, server, true);
        for server in [None, Some(VisCard), Some(VisHost)] {
            for family in [Qwen35Dense, Qwen4Moe, MuseGlimmer] {
                assert_eq!(resolved(family, None, None, server), Ok((None, server)));
                assert_eq!(resolved(family, Some(0), None, server), Ok((Some(0), None)));
                assert_eq!(resolved(family, Some(256), Some(VisHost), server), Ok((Some(256), Some(VisHost))));
                assert_eq!(resolved(family, Some(256), None, server), Ok((Some(256), Some(server.unwrap_or(VisCard)))));
            }
            assert_eq!(resolved(Inkling2, None, None, server), Ok((Some(0), None)));
            assert!(resolved(Inkling2, Some(256), None, server).is_err() && resolved(Inkling2, None, Some(VisHost), server).is_err());
            // lanes that attend in another way for images take them where the alias names them alone
            assert_eq!(with(MuseGlimmer, None, None, server, false), Ok((Some(0), None)));
            assert_eq!(with(MuseGlimmer, Some(256), None, server, false), Ok((Some(256), Some(server.unwrap_or(VisCard)))));
            assert_eq!(with(MuseGlimmer, None, Some(VisHost), server, false), Ok((None, Some(VisHost))));
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        for (lanes, ctx, tiles) in [(4, 32_768, true), (16, 4096, true), (17, 4096, false), (64, 8192, false), (20, 12_288, true)] {
            assert_eq!(reads_tiles(MuseGlimmer, lanes, ctx), tiles, "{lanes} x {ctx}");
            assert!(reads_tiles(Qwen35Dense, lanes, ctx));
        }
        // a drafter: those of these families alone, and without a seed beside it
        for (family, seeded, runs) in [
            (Qwen4Moe, false, true), (Qwen4Moe, true, false), (Qwen35Dense, false, true), (Qwen35Dense, true, false), (MuseGlimmer, false, true), (MuseGlimmer, true, false),
        ] {
            let mut own = ModelRunOptions { draft_model: Some("draft".into()), ..Default::default() };
            assert_eq!(resolve_lanes(&mut own, family, seeded, None, true).is_ok(), runs);
        }
        let mut own = ModelRunOptions { own_mtp: true, ..Default::default() };
        for family in [ModelFamily::Qwen3, Qwen35Dense, ModelFamily::Qwen35Moe, Qwen4Moe] {
            let err = resolve_lanes(&mut own, family, false, None, true).unwrap_err();
            assert!(err.contains("#784"), "{family:?}: {err}");
        }
        let err = resolve_lanes(&mut own, MuseGlimmer, false, None, true).unwrap_err();
        assert!(err.contains("without MTP"), "{err}");
    }

    /// Server-wide radar, reader and observatory options leave these aliases alone.
    #[test]
    fn embedding_and_routed_qwen3_aliases_take_no_taps() {
        use crate::model_spec::ModelFamily::{Gemma4, Inkling2, MuseGlimmer, Qwen35Dense, Qwen35Moe, Qwen4Moe};
        assert!([Qwen35Dense, Qwen4Moe, MuseGlimmer, Gemma4].iter().all(|&f| has_taps(f, 1, false, false)));
        for f in [Qwen35Moe, Inkling2, crate::model_spec::ModelFamily::NemoChonk] {
            for lanes in [1, 4, 8, 16] {
                assert!(has_taps(f, lanes, false, true));
                assert!(!has_taps(f, lanes, false, false));
            }
            assert!(!has_taps(f, 1, false, false) && has_taps(f, 1, false, true) && images_routed(f));
        }
        assert!(!has_taps(Qwen35Dense, 1, true, true));
        // (a load without them does not calibrate probes first)
        assert_eq!([true, false].map(|taps| super::super::probes_of(taps).is_ok()), [true, false]);
        // several lanes
        let four: Vec<_> = [Qwen35Dense, Qwen35Moe, Qwen4Moe, MuseGlimmer, Gemma4, Inkling2].into_iter().filter(|&f| has_taps(f, 4, false, true)).collect();
        assert_eq!(four, [Qwen35Dense, Qwen35Moe, Qwen4Moe, MuseGlimmer, Gemma4, Inkling2]);
        assert!(!has_taps(Qwen35Moe, 4, false, false));
    }

    #[test]
    fn an_embedding_alias_runs_alone_on_memory_planned_slots() {
        use super::super::super::ModelRunOptions;
        for slots in [1u64, 3, 16] {
            let mut own = ModelRunOptions { embed_batch: Some(1024), pooling: Some(crate::model_spec::PoolingType::Mean), ..Default::default() };
            resolve_embedding(&mut own, slots, false, None).unwrap();
            assert_eq!((own.vision_patches, own.embed_batch), (Some(0), Some(1024)));
        }
        let mut own = ModelRunOptions { embed_batch: Some(1024), ..Default::default() };
        assert!(resolve_embedding(&mut own, 0, false, None).unwrap_err().contains("at least one parallel slot"));
        assert!(resolve_embedding(&mut own, 1, true, None).is_err());
        // images follow the server, and the alias where it says something itself
        use crate::decisions::VisDevice::{VisCard, VisHost};
        for (patches, device, server, want) in [
            (None, None, Some(VisHost), (None, Some(VisHost))),
            (Some(256), None, None, (Some(256), Some(VisCard))),
            (Some(256), Some(VisHost), Some(VisCard), (Some(256), Some(VisHost))),
            (Some(0), None, Some(VisCard), (Some(0), None)),
        ] {
            let mut own = ModelRunOptions { vision_patches: patches, vision_device: device, ..Default::default() };
            resolve_embedding(&mut own, 1, false, server).unwrap();
            assert_eq!((own.vision_patches, own.vision_device), want);
        }
        for refused in [
            (|o: &mut ModelRunOptions| o.draft_model = Some("draft".into())) as fn(&mut ModelRunOptions),
            |o| o.own_mtp = true,
        ] {
            let mut own = ModelRunOptions::default();
            refused(&mut own);
            assert!(resolve_embedding(&mut own, 1, false, None).is_err());
        }
    }

    /// An Inkling 2 alias runs one lane or several, alone or with the checkpoint's own drafter.
    #[test]
    fn an_inkling_alias_drafts_with_its_own_drafter_alone() {
        use super::super::super::ModelRunOptions;
        for own_mtp in [false, true] {
            let mut own = ModelRunOptions { own_mtp, ..Default::default() };
            resolve_plain(&mut own, 1, false, None).unwrap();
            resolve_plain(&mut own, 4, false, None).unwrap();
            assert_eq!((own.own_mtp, own.vision_device), (own_mtp, None));
            assert!(resolve_plain(&mut own, 1, true, None).unwrap_err().contains("own drafter alone"));
            assert!([0, 65].iter().all(|&n| resolve_plain(&mut own, n, false, None).unwrap_err().contains("1 to 64 lanes")));
            // its images are encoded on the card alone, also where the server's are encoded on the host
            // TODO(proof #1217): no Inkling 2 alias ends with a host encoder.
            use crate::decisions::VisDevice::{VisCard, VisHost};
            for (patches, device, server, want) in [
                (None, None, None, (None, None)),
                (None, None, Some(VisHost), (None, Some(VisCard))),
                (Some(4096), None, Some(VisCard), (Some(4096), Some(VisCard))),
                (Some(4096), Some(VisCard), None, (Some(4096), Some(VisCard))),
                (Some(0), None, Some(VisCard), (Some(0), None)),
            ] {
                let mut own = ModelRunOptions { own_mtp, vision_patches: patches, vision_device: device, ..Default::default() };
                resolve_plain(&mut own, 1, false, server).unwrap();
                assert_eq!((own.vision_patches, own.vision_device), want);
            }
            let mut host = ModelRunOptions { vision_device: Some(VisHost), ..Default::default() };
            assert!(resolve_plain(&mut host, 1, false, None).unwrap_err().contains("on the card alone"));
            own.draft_model = Some("draft".into());
            assert!(resolve_plain(&mut own, 1, false, None).is_err());
        }
    }

    /// A Direct Qwen3 or Qwen4 alias on one lane needs no drafter. The others keep their rules.
    #[test]
    fn a_qwen_alias_runs_without_a_drafter() {
        use super::super::super::ModelRunOptions;
        use crate::model_spec::ModelFamily::{MuseGlimmer, Qwen35Dense, Qwen4Moe};
        for (family, seeded, alone) in [
            (Qwen35Dense, false, true),
            (Qwen35Dense, true, true),
            (Qwen4Moe, false, true),
            (Qwen4Moe, true, true),
            (MuseGlimmer, false, false),
        ] {
            assert_eq!(runs_alone(family, seeded), alone);
        }
        let mut own = ModelRunOptions::default();
        resolve_tower(&mut own, None, true, true).unwrap();
        assert!(own.draft_model.is_none() && own.vision_device.is_none());
        own.ple_tier = Some("ram:8g,nvme".parse().unwrap());
        resolve_tower(&mut own, None, true, true).unwrap();
        assert!(resolve_tower(&mut own, None, true, false).is_err());
        own.ple_tier = None;
        own.own_mtp = true;
        assert!(resolve_tower(&mut own, None, true, true).is_err());
    }

    #[test]
    fn only_direct_dspine_can_select_the_full_context() {
        let mut cfg = Qwen3Config::new("model".into(), "kernels".into());
        for (ctx, ok) in [(4096, true), (8192, true), (8192 + 512, false), (262_144, true), (262_145, false)] {
            cfg.max_ctx = ctx;
            assert_eq!(validate_dspine(&cfg).is_ok(), ok);
        }
        cfg.max_ctx = 262_144;
        cfg.lanes = 2;
        assert!(validate_dspine(&cfg).is_err());
    }

    #[test]
    fn dspine_cache_settings_are_local_and_repeatable() {
        let q4 = Route::Qwen4 {
            h6: "h6".into(),
            profile: Some("q4".into()),
            bytes: 9,
        };
        let q3 = Route::DSpine {
            h6: "h6".into(),
            profile: Some("q3".into()),
            bytes: 11,
            images: true,
        };
        // the start takes what the load may plan, which is less than the card states: SCAL's own
        // pools are not a load's. A plan between the two passed the start and failed its load.
        const G: u64 = 1 << 30;
        let q4_of = |bytes| Route::Qwen4 { h6: "h6".into(), profile: None, bytes };
        let card = 95 * G + crate::engine::direct_hbm::SCAL_OVERHEAD;
        assert!(q4_of(95 * G).check_memory("df", Some(card)).is_ok());
        assert!(q4_of(200 * G).check_memory("df", None).is_ok(), "an unknown card refuses nothing");
        let e = q4_of(95 * G + 1).check_memory("df", Some(card)).unwrap_err();
        assert!(e.starts_with("df needs 95.00 GiB of card memory with these settings, 1 MiB more than the 95.00 GiB a load may use."), "{e}");
        // kept positions gave way before, so the advice never names a count of them
        assert!(e.contains("a smaller --prefix-cache does not help") && e.contains("Choose a smaller context"), "{e}");
        // a plan that is too large refuses its own model, and any other failure ends the start
        let large = crate::engine::direct_hbm::no_room("1 byte short");
        let none = Route::planned("df", Err(format!("lanes: {large}; none fits")), |_: u64| unreachable!()).unwrap();
        assert_eq!(none.check_memory("df", Some(card)).unwrap_err(), format!("Direct alias df: lanes: {large}; none fits"));
        let e = Route::planned("df", Err("no such option".into()), |_: u64| unreachable!()).err();
        assert_eq!(e.as_deref(), Some("Direct alias df: no such option"));
        // a format named for the drafters of the server reaches each drafter with a checkpoint, and no seed
        use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};
        for (method, named) in [
            (SpecMethod::DSpine { draft_model: "d".into() }, true),
            (SpecMethod::DFlash2 { draft_model: "d".into() }, true),
            (SpecMethod::DFusion, false),
        ] {
            for fp8 in [false, true] {
                let mut c = Qwen3Config::new("model".into(), "kernels".into());
                c.spec = Some(SpecConfig { method: method.clone(), draft_k: vec![] });
                c.step.draft_fp8 = Some(fp8);
                q3.configure(&mut c);
                assert_eq!(c.step.draft_fp8, named.then_some(fp8), "{method:?}");
            }
        }
        for precision in [WeightPrecision::Bf16, WeightPrecision::Fp8] {
            let mut c = Qwen3Config::new("model".into(), "kernels".into());
            c.precision = precision;
            c.prefix_slots = 4;
            c.prefix_ram_reservation = Some(65536);
            c.step.draft_fp8 = Some(false);
            q4.configure(&mut c);
            assert_eq!(c.prefix_slots, 4);
            assert_eq!(c.prefix_ram_reservation, Some(0));
            assert_eq!(c.step.draft_fp8, Some(false));
            q3.configure(&mut c);
            q3.configure(&mut c);
            assert_eq!(c.prefix_slots, 1);
            assert_eq!(c.prefix_ram_reservation, Some(0));
            assert!(c.step.draft_fp8.is_none());
            assert!(c.precision == precision);
            validate_dspine(&c).unwrap();
            c.vision_max_patches = 256;
            for device in [crate::decisions::VisDevice::VisCard, crate::decisions::VisDevice::VisHost] {
                c.vision_device = device;
                validate_dspine(&c).unwrap();
            }
            c.lanes = 2;
            assert!(validate_dspine(&c).is_err());
        }
    }

    #[test]
    fn nemochonk_route_fits_checks_each_stage_against_its_own_card_budget() {
        use crate::engine::direct_hbm::limit_of;
        use crate::engine::nemochonk::cards::{
            pci::PciAddr,
            stage_loader::StageFormats,
            transport::TransportConfig,
        };
        const G: u64 = 1 << 30;
        let card96 = 96 * G;
        let card48 = 48 * G;
        let c0 = PciAddr::parse("01:00.0").unwrap();
        let c1 = PciAddr::parse("02:00.0").unwrap();
        let make_nc = |per_card_bytes: Vec<u64>, per_card_usable: Vec<u64>, cards: Vec<PciAddr>| {
            let peak = per_card_bytes.iter().copied().max().unwrap_or(0);
            Route::NemoChonk {
                alias: "nc".into(),
                h6: "h6".into(),
                profile: None,
                bytes: peak,
                per_card_bytes,
                per_card_usable,
                formats: StageFormats::BF16,
                cards,
                transport: TransportConfig::default().kind,
                options_off: Vec::new(),
            }
        };

        // 60 GiB on card 0 (96 GiB) + 20 GiB on card 1 (48 GiB) fits, even though the minimum
        // scalar card capacity across the two cards is 48 GiB.
        let fits_unequal = make_nc(
            vec![60 * G, 20 * G],
            vec![limit_of(card96), limit_of(card48)],
            vec![c0.clone(), c1.clone()],
        );
        assert_eq!(fits_unequal.fits("nc", Some(card48)), Ok(60 * G));
        assert!(fits_unequal.check_memory("nc", Some(card48)).is_ok());

        // 60 GiB on card 0 (96 GiB) + 50 GiB on card 1 (48 GiB) exceeds stage 1's card budget.
        let overflows_stage1 = make_nc(
            vec![60 * G, 50 * G],
            vec![limit_of(card96), limit_of(card48)],
            vec![c0.clone(), c1.clone()],
        );
        let err = overflows_stage1.fits("nc", Some(card48)).unwrap_err();
        assert!(
            err.contains("nc stage 1") && err.contains(&c1.canonical()),
            "expected stage 1 card refusal, got: {err}"
        );

        // Single-card NemoChonk still respects a tighter scalar capacity cap.
        let single_nc = make_nc(vec![60 * G], vec![limit_of(card96)], vec![c0]);
        assert!(single_nc.fits("nc", Some(card96)).is_ok());
        assert!(single_nc.fits("nc", Some(card48)).is_err());

        // Replicated families (whole model copy per card) still enforce the smallest card's budget.
        let q4_60g = Route::Qwen4 { h6: "h6".into(), profile: None, bytes: 60 * G };
        assert!(q4_60g.fits("q4", Some(card48)).is_err());
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn gguf_embed_server_start_options_two_aliases_and_named_refusals() {
        use super::super::super::{ModelRunOptions, ModelSpecEntry, ServerConfig};
        use crate::engine::fp8_graph::WeightPrecision;
        use crate::model_spec::PoolingType;

        let dir = std::env::temp_dir().join(format!(
            "gaudium-gguf-aliases-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let h6 = dir.join("coeff.h6");
        std::fs::write(&h6, b"stub-h6").unwrap();

        let gguf = dir.join("Qwen3-VL-Embedding-8B-Q8_0.gguf");
        crate::gguf::qwen3::fixture::write_gguf(
            &gguf,
            &crate::gguf::qwen3::fixture::Qwen3GgufOpts::full_8b_embed(),
        );
        let chat_dir = dir.join("Qwen3-8B");
        std::fs::create_dir_all(&chat_dir).unwrap();
        std::fs::write(
            chat_dir.join("config.json"),
            r#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":4096,"intermediate_size":12288,"vocab_size":151936,"num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"max_position_embeddings":40960}"#,
        )
        .unwrap();
        let table = dir.join("act_scales_lc.txt");
        let mut table_text = String::new();
        for l in 0..36 {
            for site in ["h", "core", "h2", "m"] {
                table_text.push_str(&format!("L{l}_{site} 1 16.0 1.0\n"));
            }
        }
        std::fs::write(&table, table_text).unwrap();

        let base_cfg = |models: Vec<ModelSpecEntry>, per_model: Vec<(String, ModelRunOptions)>| ServerConfig {
            dfusion: None,
            host: "127.0.0.1".into(),
            port: 0,
            models,
            kernels_dir: dir.join("kernels"),
            ui_dir: None,
            max_ctx: 524_288,
            cache_dir: None,
            no_cache: true,
            lazy: true,
            mock_engine: None,
            idle_park_secs: 0,
            queue_config: None,
            card_queue: None,
            api_key: None,
            a2ui: false,
            a2ui_prompt: None,
            ghost_drafts: false,
            verbose: false,
            debug_endpoints: false,
            xray: false,
            per_model,
            draft_k: Vec::new(),
            draft_tokens: None,
            draft_step: crate::engine::step_opts::StepOpts::default(),
            vision: true,
            vision_max_patches: 8192,
            vision_max_tokens: 16_384,
            vision_host: false,
            vision_host_mb: 0,
            audio_max_tokens: 0,
            prefix_slots: 0,
            prefix_cache_asked: false,
            mcp_proxy: Default::default(),
            pdf: Default::default(),
            tls_cert: None,
            tls_key: None,
            tls_http: crate::core::listener::PlainHttpMode::LsHttpRedirect,
            hsts_max_age: 0,
            http_head: Default::default(),
            ple_tier: None,
            cache_ram_bytes: Some(0),
            parallel: 2,
            max_choices: 1,
            profile: Vec::new(),
            response_store: Default::default(),
            files: Default::default(),
            batches: Default::default(),
            turn_prefill: false,
            vdec: Default::default(),
            loop_guard: Default::default(),
            embed_batch: 512,
            pooling: None,
            embeddings: false,
            switch_hold_secs: 0,
            exit_on_card_fault: None,
        };

        let emb_live = || ModelRunOptions {
            precision: Some(WeightPrecision::Bf16),
            max_ctx: Some(65_536),
            embed_batch: Some(1024),
            parallel: Some(1),
            switch_hold_secs: Some(90),
            ..Default::default()
        };
        let chat_opts = || ModelRunOptions {
            max_ctx: Some(32_768),
            parallel: Some(2),
            ..Default::default()
        };
        let run_routes = |cfg: &mut ServerConfig, capacity: Option<u64>| -> Result<BTreeMap<String, Route>, String> {
            let mut ids: PerFamily<Vec<String>> = Default::default();
            complete_direct_selection_for(&cfg.models, &mut ids, cfg.embeddings)?;
            let owners_owned = ids.map(|v| {
                (!v.is_empty()).then(|| (v, h6.clone(), None::<PathBuf>))
            });
            let owners = owners_owned.each_ref().map(|o| {
                o.as_ref().map(|(ids, h6, profile)| DirectAliases {
                    ids: ids.as_slice(),
                    h6: h6.clone(),
                    profile: profile.clone(),
                })
            });
            prepare(cfg, owners.each_ref().map(Option::as_ref))?;
            let routes = planned_routes(cfg, owners, [None, None], None, capacity)?;
            for (id, route) in &routes {
                route.check_memory(id, capacity)?;
            }
            Ok(routes)
        };

        // 1. Live start options with explicit --precision bf16 pass alone and beside a chat model.
        let mut alone = base_cfg(
            vec![ModelSpecEntry { id: "qwen3vl-embed".into(), dir: gguf.clone() }],
            vec![("qwen3vl-embed".into(), emb_live())],
        );
        let routes_1 = run_routes(&mut alone, Some(96 << 30)).unwrap();
        let bytes_64k = routes_1["qwen3vl-embed"].fits("qwen3vl-embed", Some(96 << 30)).unwrap();

        let mut beside = base_cfg(
            vec![
                ModelSpecEntry { id: "qwen3vl-embed".into(), dir: gguf.clone() },
                ModelSpecEntry { id: "qwen3-chat".into(), dir: chat_dir.clone() },
            ],
            vec![
                ("qwen3vl-embed".into(), emb_live()),
                ("qwen3-chat".into(), chat_opts()),
            ],
        );
        run_routes(&mut beside, Some(96 << 30)).unwrap();

        // 2. Omitting --precision on Q8_0 GGUF is refused before opening the card, naming alias & options (#1203).
        let mut no_prec = base_cfg(
            vec![ModelSpecEntry { id: "qwen3vl-embed".into(), dir: gguf.clone() }],
            vec![("qwen3vl-embed".into(), ModelRunOptions { precision: None, ..emb_live() })],
        );
        let err = run_routes(&mut no_prec, Some(96 << 30)).err().unwrap();
        assert!(
            err.contains("qwen3vl-embed") && err.contains("--precision bf16") && err.contains("--precision fp8"),
            "expected explicit precision refusal: {err}"
        );

        // 3. Two aliases of the same GGUF (explicit BF16 + FP8 with scale table) pass admission.
        let mut two = base_cfg(
            vec![
                ModelSpecEntry { id: "qwen3vl-embed".into(), dir: gguf.clone() },
                ModelSpecEntry { id: "qwen3vl-embed-fp8".into(), dir: gguf.clone() },
            ],
            vec![
                ("qwen3vl-embed".into(), emb_live()),
                (
                    "qwen3vl-embed-fp8".into(),
                    ModelRunOptions {
                        precision: Some(WeightPrecision::Fp8),
                        fp8_act: Some(table.clone()),
                        pooling: Some(PoolingType::Mean),
                        ..emb_live()
                    },
                ),
            ],
        );
        run_routes(&mut two, Some(96 << 30)).unwrap();

        // 4. --parallel N works for any N that fits, splitting --model-ctx evenly in 4096-token
        //    chunks via CtxBudget (test 1, 3, 16 slots + full 16x64K budget) (#1213).
        for (slots, total, want_per_slot) in [
            (1u64, 65_536u64, 65_536u64),
            (3, 65_536, 20_480),
            (16, 65_536, 4_096),
            (16, 1_048_576, 65_536),
        ] {
            let mut par = base_cfg(
                vec![ModelSpecEntry { id: "qwen3vl-embed".into(), dir: gguf.clone() }],
                vec![(
                    "qwen3vl-embed".into(),
                    ModelRunOptions { parallel: Some(slots), max_ctx: Some(total), ..emb_live() },
                )],
            );
            run_routes(&mut par, Some(96 << 30)).unwrap();
            let qcfg = q3_config(&par, "qwen3vl-embed", &gguf).unwrap();
            assert_eq!((qcfg.lanes, qcfg.max_ctx), (slots, want_per_slot), "slots={slots} total={total}");
        }

        // Too many slots for the total context budget refuses cleanly with minimum context (#1213).
        let mut par17 = base_cfg(
            vec![ModelSpecEntry { id: "qwen3vl-embed".into(), dir: gguf.clone() }],
            vec![("qwen3vl-embed".into(), ModelRunOptions { parallel: Some(17), ..emb_live() })],
        );
        let err = run_routes(&mut par17, Some(96 << 30)).err().unwrap();
        assert!(err.contains("qwen3vl-embed") && err.contains("69632"), "{err}");

        // Memory-based refusal: a tighter card refuses 1x64K (~28 GiB) while admitting 16x4K (~19.5 GiB).
        let mut tight_1 = base_cfg(
            vec![ModelSpecEntry { id: "qwen3vl-embed".into(), dir: gguf.clone() }],
            vec![("qwen3vl-embed".into(), emb_live())],
        );
        let tight_cap = bytes_64k - (1 << 30);
        let err = run_routes(&mut tight_1, Some(tight_cap)).err().unwrap();
        assert!(err.contains("qwen3vl-embed") && err.contains("card memory"), "{err}");
        let mut tight_16 = base_cfg(
            vec![ModelSpecEntry { id: "qwen3vl-embed".into(), dir: gguf.clone() }],
            vec![("qwen3vl-embed".into(), ModelRunOptions { parallel: Some(16), ..emb_live() })],
        );
        run_routes(&mut tight_16, Some(tight_cap)).unwrap();

        // 5. A server with one valid model and one unusable GGUF (including tied causal + add_eos,
        //    #1212) names the unusable model alias.
        let causal_gguf = dir.join("Qwen3-8B-Q8_0.gguf");
        crate::gguf::qwen3::fixture::write_gguf(
            &causal_gguf,
            &crate::gguf::qwen3::fixture::Qwen3GgufOpts {
                arch: "qwen3",
                is_embedding: false,
                tied_head: true,
                add_eos: Some(true),
                ..crate::gguf::qwen3::fixture::Qwen3GgufOpts::full_8b_embed()
            },
        );
        let mut mixed = base_cfg(
            vec![
                ModelSpecEntry { id: "qwen3vl-embed".into(), dir: gguf.clone() },
                ModelSpecEntry { id: "bad-causal-gguf".into(), dir: causal_gguf },
            ],
            vec![("qwen3vl-embed".into(), emb_live())],
        );
        let err = run_routes(&mut mixed, Some(96 << 30)).err().unwrap();
        assert!(err.contains("bad-causal-gguf") && err.contains("#783"), "{err}");

        // Truncated GGUF beside valid model also names the broken model alias.
        let trunc = dir.join("truncated.gguf");
        std::fs::write(&trunc, b"GGUF\x03\x00\x00\x00").unwrap();
        let mut mixed_trunc = base_cfg(
            vec![
                ModelSpecEntry { id: "qwen3vl-embed".into(), dir: gguf },
                ModelSpecEntry { id: "broken-gguf".into(), dir: trunc },
            ],
            vec![("qwen3vl-embed".into(), emb_live())],
        );
        let err = run_routes(&mut mixed_trunc, Some(96 << 30)).err().unwrap();
        assert!(err.contains("broken-gguf"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn qwen4_single_lane_admits_off_omitted_and_dflash2_verifier() {
        use super::super::super::{ModelRunOptions, ModelSpecEntry};
        use crate::decisions::KvDtype;
        use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};

        let dir = std::env::temp_dir().join(format!(
            "gaudium-q4-draft-off-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let model_dir = dir.join("review");
        let dflash_dir = dir.join("q4-dflash2");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&dflash_dir).unwrap();
        crate::engine::qwen4::direct::fp8_request(&model_dir);
        std::fs::write(
            dflash_dir.join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":5,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"rms_norm_eps":1e-6,"vocab_size":248320,"rope_theta":10000000,"sliding_window":2048,"use_sliding_window":true,"is_causal":true,"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"mask_token_id":248077,"selector_rank":256,"selector_top_k":16,"target_layer_ids":[19,23,27,31,35]}}"#,
        )
        .unwrap();
        crate::engine::qwen4::direct::draft_headers(&dflash_dir, None);
        let h6 = dir.join("h6");
        std::fs::write(&h6, b"h6").unwrap();

        let make_cfg = |draft_model: Option<PathBuf>| -> ServerConfig {
            let own = ModelRunOptions {
                max_ctx: Some(4096),
                parallel: Some(1),
                precision: Some(WeightPrecision::Bf16),
                kv_dtype: Some(KvDtype::KvBf16),
                vision_patches: Some(0),
                draft_model,
                ..Default::default()
            };
            ServerConfig {
                dfusion: None,
                host: "127.0.0.1".into(),
                port: 0,
                models: vec![ModelSpecEntry { id: "review".into(), dir: model_dir.clone() }],
                kernels_dir: dir.join("kernels"),
                ui_dir: None,
                max_ctx: 262_144,
                cache_dir: None,
                no_cache: true,
                lazy: true,
                mock_engine: None,
                idle_park_secs: 0,
                queue_config: None,
                card_queue: None,
                api_key: None,
                a2ui: false,
                a2ui_prompt: None,
                ghost_drafts: false,
                verbose: false,
                debug_endpoints: false,
                xray: false,
                per_model: vec![("review".into(), own)],
                draft_k: Vec::new(),
                draft_tokens: None,
                draft_step: crate::engine::step_opts::StepOpts::default(),
                vision: false,
                vision_max_patches: 0,
                vision_max_tokens: 0,
                vision_host: false,
                vision_host_mb: 0,
                audio_max_tokens: 0,
                prefix_slots: 0,
                prefix_cache_asked: false,
                mcp_proxy: Default::default(),
                pdf: Default::default(),
                tls_cert: None,
                tls_key: None,
                tls_http: crate::core::listener::PlainHttpMode::LsHttpRedirect,
                hsts_max_age: 0,
                http_head: Default::default(),
                ple_tier: None,
                cache_ram_bytes: Some(0),
                parallel: 1,
                max_choices: 1,
                profile: Vec::new(),
                response_store: Default::default(),
                files: Default::default(),
                batches: Default::default(),
                turn_prefill: false,
                vdec: Default::default(),
                loop_guard: Default::default(),
                embed_batch: 512,
                pooling: None,
                embeddings: false,
                switch_hold_secs: 0,
                exit_on_card_fault: None,
            }
        };

        let ids = ["review".to_owned()];
        let aliases = DirectAliases { ids: &ids, h6, profile: None };

        // 1. Explicit `--draft-model review=off` admits a K=0 plan with Reports + token plan.
        let mut cfg_off = make_cfg(Some("off".into()));
        prepare(&mut cfg_off, [None, Some(&aliases), None, None, None, None]).unwrap();
        let resolved = validate_q4_options(&cfg_off, Some(&aliases), Some("reports"), Some("token")).unwrap();
        assert!(resolved.get("review").and_then(|o| *o).is_some());
        let (plan_off, spec_off) = q4_config(&cfg_off, "review", &model_dir).unwrap();
        assert!(plan_off.spec.is_none());
        assert!(spec_off.moe_routed);
        assert_eq!((plan_off.lanes, plan_off.max_ctx, plan_off.vision_max_patches), (1, 4096, 0));

        // 2. Omitted `--draft-model` resolves the same K=0 plan.
        let mut cfg_omitted = make_cfg(None);
        prepare(&mut cfg_omitted, [None, Some(&aliases), None, None, None, None]).unwrap();
        validate_q4_options(&cfg_omitted, Some(&aliases), Some("reports"), Some("token")).unwrap();
        let (plan_omitted, spec_omitted) = q4_config(&cfg_omitted, "review", &model_dir).unwrap();
        assert!(plan_omitted.spec.is_none());
        assert!(spec_omitted.moe_routed);
        assert_eq!(
            (plan_off.lanes, plan_off.max_ctx, plan_off.precision, plan_off.kv_dtype, plan_off.vision_max_patches, plan_off.prefix_ram_reservation),
            (plan_omitted.lanes, plan_omitted.max_ctx, plan_omitted.precision, plan_omitted.kv_dtype, plan_omitted.vision_max_patches, plan_omitted.prefix_ram_reservation),
        );

        // 3. An actual DFlash2 verifier resolves `SpecMethod::DFlash2`.
        let mut cfg_verifier = make_cfg(Some(dflash_dir.clone()));
        prepare(&mut cfg_verifier, [None, Some(&aliases), None, None, None, None]).unwrap();
        validate_q4_options(&cfg_verifier, Some(&aliases), Some("reports"), Some("token")).unwrap();
        let (plan_verifier, _) = q4_config(&cfg_verifier, "review", &model_dir).unwrap();
        assert!(matches!(
            plan_verifier.spec,
            Some(SpecConfig { method: SpecMethod::DFlash2 { ref draft_model }, ref draft_k })
                if draft_model == &dflash_dir && draft_k.is_empty()
        ));

        // 4. A non-DFlash2 drafter path (e.g. DSpine without `prepare`) is still rejected by `q4_config`.
        let cfg_bad_drafter = make_cfg(Some(dir.join("q4-dspine")));
        assert!(q4_config(&cfg_bad_drafter, "review", &model_dir).is_err());

        // 5. `off` is also treated as no drafter across the other Direct alias helpers.
        let mut off_own = ModelRunOptions { draft_model: Some("off".into()), ..Default::default() };
        assert!(resolve_tower(&mut off_own, None, false, false).is_err());
        resolve_lanes(&mut off_own, crate::model_spec::ModelFamily::Qwen4Moe, true, None, true).unwrap();
        resolve_embedding(&mut off_own, 1, false, None).unwrap();
        resolve_plain(&mut off_own, 1, false, None).unwrap();

        let _ = std::fs::remove_dir_all(&dir);
    }
}
