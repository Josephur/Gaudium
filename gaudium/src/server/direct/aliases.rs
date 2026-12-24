//! Select owners by the exact served ID. Two IDs may share a checkpoint
//! and have different capabilities. Ordinary Wave entries keep their options.
use super::super::{engine_config_of, served_max_ctx, CardQueueConfig, ServerConfig};
use super::{GenEngine, Qwen3Config, KV_CHUNK};
use crate::model_spec::ModelFamily;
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

/// The families with a Direct owner and the flag that names their aliases. An array over the
/// families is in this order.
const FAMILIES: [(&str, ModelFamily); 5] = [
    ("--q3-direct-model", ModelFamily::Qwen35Dense),
    ("--q4-direct-model", ModelFamily::Qwen4Moe),
    ("--mg-direct-model", ModelFamily::MuseGlimmer),
    ("--g4-direct-model", ModelFamily::Gemma4),
    ("--ik2-direct-model", ModelFamily::Inkling2),
];

/// Something of each of [`FAMILIES`].
pub type PerFamily<T> = [T; FAMILIES.len()];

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
    },
    Glimmer {
        h6: PathBuf,
        profile: Option<PathBuf>,
        bytes: u64,
    },
    /// One Gemma 4 lane, with the taps' staged NIC profile.
    Gemma4 {
        h6: PathBuf,
        profile: Option<PathBuf>,
        bytes: u64,
    },
    /// One Inkling 2 lane at K=0.
    Inkling2 {
        h6: PathBuf,
        bytes: u64,
    },
    /// A model no load of these settings can serve, and why. The server refuses its requests and
    /// serves the others.
    Refused(String),
}

impl Route {
    /// The route of `id` over the card memory of its plan. A plan the planner refused for its size
    /// refuses this model alone. Any other failure is of the options or the checkpoint, and ends
    /// the start.
    // TODO(rusty-bends-overhaul): Refused iff the plan's error is one of `direct_hbm::no_room`.
    fn planned(id: &str, bytes: Result<u64, String>, route: impl FnOnce(u64) -> Self) -> Result<Self, String> {
        match bytes.map_err(|e| format!("Direct alias {id}: {e}")) {
            Ok(bytes) => Ok(route(bytes)),
            Err(e) if crate::engine::direct_hbm::is_no_room(&e) => Ok(Self::Refused(e)),
            Err(e) => Err(e),
        }
    }

    /// The device memory this owner allocates, refused when a load may plan less on a card
    /// stating `capacity` bytes (`direct_hbm::limit_of`, the limit the load itself has).
    // TODO(rusty-bends-overhaul): a plan passes here exactly when `direct_hbm::check_free` lets the
    // load plan it, and a refused plan holds no kept prompt position (`direct_prefix::fit_kept`).
    fn fits(&self, id: &str, capacity: Option<u64>) -> Result<u64, String> {
        let bytes = match self {
            Self::Refused(why) => return Err(why.clone()),
            Self::Qwen4 { bytes, .. } | Self::Q4Batch { bytes, .. } | Self::DSpine { bytes, .. } | Self::Q3Batch { bytes, .. } | Self::Glimmer { bytes, .. } | Self::Gemma4 { bytes, .. } | Self::Inkling2 { bytes, .. } => *bytes,
        };
        let usable = capacity.map(crate::engine::direct_hbm::limit_of);
        if let Some(usable) = usable.filter(|&n| n < bytes) {
            use crate::engine::direct_hbm::gib;
            // (kept prompt positions gave way when the plan was made)
            return Err(format!(
                "{id} needs {:.2} GiB of card memory with these settings, {:.0} MiB more than the {:.2} GiB a load may use. No kept prompt positions are counted in that, so a smaller --prefix-cache does not help. Choose a smaller context, or leave out its images or its drafter.",
                gib(bytes), ((bytes - usable) as f64 / (1u64 << 20) as f64).ceil(), gib(usable)
            ));
        }
        Ok(bytes)
    }

    pub(in crate::server) fn check_memory(
        &self,
        id: &str,
        capacity: Option<u64>,
    ) -> Result<(), String> {
        let bytes = self.fits(id, capacity)?;
        eprintln!(
            "[server] Direct-SCAL alias {id} needs {bytes} HBM bytes including SDK reservations"
        );
        Ok(())
    }

    pub(in crate::server) fn configure(&self, cfg: &mut Qwen3Config) {
        if matches!(self, Self::DSpine { .. }) {
            configure_dspine(cfg);
        } else if matches!(self, Self::Qwen4 { .. }) {
            own_format(cfg);
            configure_verifier(cfg);
        } else if matches!(self, Self::Q4Batch { .. }) {
            own_format(cfg);
        }
    }

    /// The owner a load of one lane has where this one runs several only. A model that makes its own
    /// probes reads its rows on one lane first, however many it is served with.
    // TODO(rusty-bends-overhaul): no owner of several lanes alone opens a load of one lane.
    fn of_one_lane(&self, cfg: &Qwen3Config) -> Option<Self> {
        match self {
            _ if cfg.lanes != 1 => None,
            Self::Q3Batch { h6, profile, bytes } => {
                Some(Self::DSpine { h6: h6.clone(), profile: profile.clone(), bytes: *bytes, images: cfg.vision_max_patches > 0 })
            }
            Self::Q4Batch { h6, profile, bytes } => Some(Self::Qwen4 { h6: h6.clone(), profile: profile.clone(), bytes: *bytes }),
            _ => None,
        }
    }

    pub(in crate::server) fn load(
        &self,
        cfg: &Qwen3Config,
        grant: Option<&CardQueueConfig>,
    ) -> Result<Box<dyn GenEngine>, String> {
        if let Some(owner) = self.of_one_lane(cfg) {
            let mut cfg = cfg.clone();
            owner.configure(&mut cfg);
            return owner.load(&cfg, grant);
        }
        match self {
            Self::Q3Batch { .. } => validate_batch(cfg)?,
            Self::Q4Batch { .. } => validate_q4_batch(cfg)?,
            _ => (),
        }
        // TODO(rusty-bends-overhaul): exactly the owners that open no prompt store are asked here.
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
            Self::Inkling2 { h6, .. } => {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    crate::engine::inkling2::direct::worker::start_with_grant(
                        cfg, h6, grant.map(|g| (g.owner.as_str(), g.dir.as_path())),
                    )
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                {
                    let _ = (h6, grant);
                    Err("Direct Inkling 2 requires Linux x86-64".into())
                }
            }
        }
    }
}

// TODO(rusty-bends-overhaul): Resolve only named aliases, never a directory
// or a family. A repeated or unknown selector cannot change a Wave owner.
#[cfg(test)]
fn selected<'a>(models: impl Iterator<Item = &'a str>, requested: &[String]) -> Result<(), String> {
    select_families(models, [&[], requested, &[], &[], &[]])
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
    for ((flag, _), ids) in FAMILIES.iter().zip(selected) {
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

// The fixed K=0 batch workers open a fresh configuration from paths,
// context and lane count. Reject options they cannot transmit before spawn.
// The lanes convert weights to FP8, beside a BF16 KV and head.
fn validate_batch_common(cfg: &Qwen3Config, allow_ple: bool, allow_steer: bool) -> Result<(), String> {
    crate::engine::fp8_graph::require_bf16_or_converted(cfg, "Direct batch")?;
    if allow_ple && cfg.ple_tier.is_some_and(|t| t.requests_hbm()) {
        return Err("--ple-tier HBM placement is not supported on Direct Qwen4 (use auto, ram, ram:<size>,nvme or nvme)".into());
    }
    let ple_tier = cfg.ple_tier.filter(|_| !allow_ple);
    let steer_file = cfg.steer_file.clone().filter(|_| !allow_steer);
    crate::engine::direct_batch_worker::text_only(&Qwen3Config { ple_tier, steer_file, ..cfg.clone() }, "Direct batch")
}

/// The lanes of the Qwen3 family read images too.
fn validate_batch(cfg: &Qwen3Config) -> Result<(), String> {
    validate_batch_common(&Qwen3Config { vision_max_patches: 0, ..cfg.clone() }, false, true)
}

/// The lanes of Qwen4 have one form of positions and may draft with DFlash2.
fn validate_q4_batch(cfg: &Qwen3Config) -> Result<(), String> {
    use crate::engine::qwen3::spec::SpecMethod;
    let drafter = cfg.spec.as_ref().is_none_or(|s| matches!(s.method, SpecMethod::DFlash2 { .. }));
    if !drafter {
        return Err("the Qwen4 Direct batch drafts with DFlash2 only".into());
    }
    validate_batch_common(&Qwen3Config { spec: None, ..cfg.clone() }, true, false)?;
    if matches!(cfg.rope_scaling, crate::engine::rope::RopeScaling::Yarn(_)) {
        return Err("the Qwen4 Direct batch has no YaRN for every request".into());
    }
    Ok(())
}

fn validate_options(cfg: &Qwen3Config) -> Result<(), String> {
    use crate::verified::IkMoeForm;
    use crate::engine::qwen3::spec::SpecMethod;
    crate::engine::fp8_graph::require_bf16_or_converted(cfg, "Direct Qwen4")?;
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
        || cfg.steer_file.is_some()
        || matches!(cfg.rope_scaling, crate::engine::rope::RopeScaling::Yarn(_))
        || cfg.moe_cache_mb != 0
        || cfg.moe_cache_host_mb != 0
        || !matches!(cfg.moe_form, IkMoeForm::IkMoeAuto | IkMoeForm::IkMoeRouted)
    {
        return Err("Direct Qwen4 needs one lane, no patches, steering or expert cache, a context that is a multiple of 4096 up to 1048576, and DFlash2, a DFusion seed or no drafter".into());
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
    run_routed_server(cfg, [None, Some(DirectAliases { ids, h6, profile }), None, None, None], reader, schedule)
}

// Resolve where the tower runs before registration so metadata, memory planning,
// tokenization and worker startup all see the same alias-specific settings.
// `images` is where images go when the alias does not say: nowhere, or that device.
fn resolve_tower(
    own: &mut super::super::ModelRunOptions,
    images: Option<crate::verified::VisDevice>,
    alone: bool,
    allow_ple: bool,
) -> Result<(), String> {
    if (!alone && own.draft_model.is_none())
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
fn resolve_images(own: &mut super::super::ModelRunOptions, images: Option<crate::verified::VisDevice>) {
    if own.vision_patches != Some(0) && own.vision_device.is_none() {
        own.vision_device = images.or(own.vision_patches.map(|_| crate::verified::VisDevice::VisCard));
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

/// Resolves an alias on several lanes. Those of the Qwen3 family and of Muse Glimmer read images, and
/// those of Qwen4 alone draft. `tiles`: [`reads_tiles`]; the lanes would attend in another way with
/// images where it is false, so they take some only if the alias asks for them.
// TODO(rusty-bends-overhaul): an alias whose lanes read text alone is refused where it asks for images
// itself, and runs without them where the server's default would give it some.
fn resolve_lanes(
    own: &mut super::super::ModelRunOptions,
    family: crate::model_spec::ModelFamily,
    seeded: bool,
    images: Option<crate::verified::VisDevice>,
    tiles: bool,
) -> Result<(), String> {
    use crate::model_spec::ModelFamily::{MuseGlimmer, Qwen35Dense, Qwen4Moe};
    if own.own_mtp || own.pooling.is_some() || own.embed_batch.is_some() {
        return Err("runs several lanes without MTP or embedding options".into());
    }
    if own.draft_model.is_some() && (family != Qwen4Moe || seeded) {
        return Err("runs several lanes at K=0: only those of Qwen4 take a drafter, and no DFusion seed beside it".into());
    }
    let asked = own.vision_patches.is_some_and(|n| n > 0) || own.vision_device.is_some();
    if matches!(family, Qwen35Dense | MuseGlimmer) && (tiles || asked) {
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
    entry.and_then(|m| crate::engine::model_spec(&m.dir).ok()).is_none_or(|s| has_taps(s.family, lanes, embeds(cfg, id), staged))
}

/// No model has them that embeds texts, and so far Inkling 2 has none. One of the Qwen3 family that
/// routes experts has them with the images `GAUDIUM_DIRECT_ROUTED_PROFILE` names (`staged`): its own
/// MME image, and beside it the NIC image the others take from `--direct-nic`. It has one lane alone;
/// every other family has them with several too.
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
fn has_taps(family: ModelFamily, lanes: u64, embeds: bool, staged: bool) -> bool {
    use ModelFamily::{Gemma4, Inkling2, MuseGlimmer, Qwen3, Qwen35Dense, Qwen35Moe, Qwen4Moe};
    !embeds && family != Inkling2 && (staged || family != Qwen35Moe) && (lanes == 1 || matches!(family, Gemma4 | MuseGlimmer | Qwen3 | Qwen35Dense | Qwen4Moe))
}

/// The staged NIC profile the worker of `id` opens, where the server has one (`nic`).
// TODO(rusty-bends-overhaul): a worker that routes experts never opens the profile of the stock MME.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) fn nic_profile_of(cfg: &ServerConfig, id: &str, nic: Option<PathBuf>) -> Option<PathBuf> {
    let nic = nic.filter(|_| takes_taps(cfg, id))?;
    let entry = cfg.models.iter().find(|m| m.id == id)?;
    if crate::engine::model_spec(&entry.dir).is_ok_and(|s| s.family == crate::model_spec::ModelFamily::Qwen35Moe) {
        return crate::engine::direct_owner::routed_nic_root();
    }
    Some(nic)
}

/// An alias that embeds runs its prompt programs alone, on one lane. `images`: where the server
/// encodes images unless the alias says otherwise; a checkpoint without a tower takes none.
// TODO(rusty-bends-overhaul): an embedding alias has one lane and no drafter.
fn resolve_embedding(
    own: &mut super::super::ModelRunOptions,
    parallel: u64,
    seeded: bool,
    images: Option<crate::verified::VisDevice>,
) -> Result<(), String> {
    if parallel != 1 {
        return Err("embeds texts on one lane: requests that wait are joined into one batch (--parallel <id>=1)".into());
    }
    if seeded || own.draft_model.is_some() || own.own_mtp || own.ple_tier.is_some() {
        return Err("embeds texts, so it takes no drafter, DFusion seed, MTP or PLE options".into());
    }
    if own.vision_patches != Some(0) && own.vision_device.is_none() {
        match images {
            Some(device) => own.vision_device = Some(device),
            None if own.vision_patches.is_none() => own.vision_patches = Some(0),
            None => own.vision_device = Some(crate::verified::VisDevice::VisCard),
        }
    }
    Ok(())
}

/// An alias whose owner reads text only and drafts with nothing but the checkpoint's own drafter
/// (`--draft-model <id>=mtp`), on every one of its lanes.
// TODO(rusty-bends-overhaul): such an alias has 1 to 64 lanes, no drafter from another folder and no images.
fn resolve_plain(own: &mut super::super::ModelRunOptions, parallel: u64, seeded: bool) -> Result<(), String> {
    if !(1..=64).contains(&parallel) {
        return Err("serves 1 to 64 lanes (--parallel <id>=<n>)".into());
    }
    if seeded || own.draft_model.is_some() {
        return Err("drafts with the checkpoint's own drafter alone (--draft-model <id>=mtp)".into());
    }
    if own.ple_tier.is_some() || own.pooling.is_some() || own.embed_batch.is_some()
        || own.vision_device.is_some() || own.vision_patches.is_some_and(|n| n > 0)
    {
        return Err("reads text, so it takes no PLE, embedding or image options".into());
    }
    own.vision_patches = Some(0);
    Ok(())
}

// No Wave precision override crosses into a fresh DSpine owner. Of the server's host memory the
// owner is told only what is left of the budget (`direct_host::tell`).
// The worker derives drafter precision from this alias's own target and the drafter's table.
fn configure_dspine(cfg: &mut Qwen3Config) {
    cfg.prefix_slots = cfg.prefix_slots.min(1);
    cfg.prefix_ram_reservation = Some(0);
    cfg.step.draft_fp8 = None;
    // DFlash2 verifies its own block here. Lookup rows the server set for its other models would
    // need a wider step (`own_lookup` refuses the model's own).
    if let Some(crate::engine::qwen3::spec::SpecConfig { method: crate::engine::qwen3::spec::SpecMethod::DFlash2 { .. }, draft_k }) = &mut cfg.spec {
        let rows = cfg.step.draft_lookup.take().unwrap_or(0);
        if rows > 0 {
            draft_k.retain(|&k| k < DFLASH2_ROWS);
        }
    }
}

/// Rows of a verify step of a DFlash2 block on Direct Qwen3.
const DFLASH2_ROWS: u64 = 8;

/// Refuses lookup rows asked of a Direct Qwen3 model that drafts with DFlash2.
fn own_lookup(cfg: &Qwen3Config, own: Option<u64>) -> Result<(), String> {
    let dflash2 = cfg.spec.as_ref().is_some_and(|s| matches!(s.method, crate::engine::qwen3::spec::SpecMethod::DFlash2 { .. }));
    if dflash2 && own.is_some_and(|rows| rows > 0) {
        return Err("Direct Qwen3 does not support prompt-lookup rows beside a DFlash2 drafter yet".into());
    }
    Ok(())
}

fn validate_dspine(cfg: &Qwen3Config) -> Result<(), String> {
    if !crate::engine::qwen3::direct_context_supported(cfg.max_ctx)
        || cfg.lanes != 1
        || cfg.audio_max_tokens != 0
        || cfg.kv_scales.as_ref().is_some_and(|p| p.as_os_str() != "auto")
        || cfg.moe_cache_mb != 0
        || cfg.moe_cache_host_mb != 0
    {
        return Err(format!(
            "Direct Qwen3 requires one lane, no K/V scale table and a context that is a multiple of 4096 up to {}",
            crate::engine::qwen3::DIRECT_REACH
        ));
    }
    Ok(())
}

/// The Direct options this server started with. A changed context is checked against them the
/// way a start checks it ([`admit`]).
struct Selection {
    /// The aliases, the H6 file and the NIC profile of each family.
    families: PerFamily<Option<(Vec<String>, PathBuf, Option<PathBuf>)>>,
    reader: Option<String>,
    schedule: Option<String>,
}
static SELECTION: std::sync::OnceLock<Selection> = std::sync::OnceLock::new();

/// The family whose Direct owner serves `id`; `None` when no Direct owner serves it.
pub(in crate::server) fn family_of(id: &str) -> Option<ModelFamily> {
    let named = |f: &Option<(Vec<String>, PathBuf, Option<PathBuf>)>| f.as_ref().is_some_and(|(ids, ..)| ids.iter().any(|own| own == id));
    SELECTION.get()?.families.iter().position(named).map(|f| FAMILIES[f].1)
}

/// Whether the Direct owner of `id` takes `cfg`, by the checks of a server start; `None` when no
/// Direct owner serves `id`. `cfg` gets the owner's settings, as at a start.
// TODO(rusty-bends-overhaul): an admitted context passes the same checks at the next start.
pub(in crate::server) fn admit(cfg: &mut ServerConfig, id: &str, capacity: Option<u64>) -> Option<Result<(), String>> {
    let sel = SELECTION.get()?;
    let one = sel.families.each_ref().map(|family| {
        let (ids, h6, profile) = family.as_ref()?;
        let i = ids.iter().position(|own| own == id)?;
        Some(DirectAliases { ids: &ids[i..=i], h6: h6.clone(), profile: profile.clone() })
    });
    if one.iter().all(Option::is_none) {
        return None;
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (cfg, capacity, &sel.reader, &sel.schedule);
        Some(Err("Direct workers require Linux x86-64".into()))
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Some((|| {
        prepare(cfg, one.each_ref().map(Option::as_ref))?;
        let q4 = one[1].is_some();
        let (reader, schedule) = (sel.reader.as_deref(), sel.schedule.as_deref());
        let routes = routes_of(cfg, one, reader.filter(|_| q4), schedule.filter(|_| q4), false)?;
        routes.get(id).map_or(Ok(()), |r| r.fits(id, capacity).map(|_| ()))
    })())
}

/// Whether a one-lane alias may name no drafter: with a DFusion seed, or on Direct Qwen3 and
/// Qwen4, which run their target alone too (K=0).
fn runs_alone(family: crate::model_spec::ModelFamily, seeded: bool) -> bool {
    use crate::model_spec::ModelFamily::{Qwen35Dense, Qwen4Moe};
    seeded || matches!(family, Qwen35Dense | Qwen4Moe)
}

fn prepare(cfg: &mut ServerConfig, owners: PerFamily<Option<&DirectAliases<'_>>>) -> Result<(), String> {
    // Resolve the direct owner before reading the drafter or vision plan.
    // A seed may be the only option supplied for a model.
    for (aliases, (_, family)) in owners.into_iter().zip(FAMILIES) {
        let Some(aliases) = aliases else { continue };
        if aliases.profile.as_ref().is_some_and(|p| !p.is_absolute() || !p.is_dir()) {
            return Err("Direct NIC profile must be an absolute directory".into());
        }
        let images = {
            use crate::verified::VisDevice::{VisCard, VisHost};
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
            own.direct_family = Some(family);
            let parallel = own.parallel.unwrap_or(cfg.parallel);
            if embeds {
                resolve_embedding(own, parallel, selected, images).map_err(|e| format!("Direct alias {id} {e}"))?;
                continue;
            }
            // Gemma 4's admission decides its drafter, and its images and audio.
            if family == ModelFamily::Gemma4 {
                if own.own_mtp || own.pooling.is_some() || own.embed_batch.is_some() || selected {
                    return Err(format!("Direct alias {id} drafts with an -assistant checkpoint alone, and takes no embedding options"));
                }
                continue;
            }
            if family == ModelFamily::Inkling2 {
                resolve_plain(own, parallel, selected).map_err(|e| format!("Direct alias {id} {e}"))?;
                continue;
            }
            if parallel > 1 {
                let tiles = reads_tiles(family, parallel, ctx);
                resolve_lanes(own, family, selected, images, tiles).map_err(|e| format!("Direct alias {id} {e}"))?;
            }
            if parallel == 1 {
                let alone = runs_alone(family, selected);
                if alone || own.draft_model.is_some() {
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
    let Some(file) = o.probes_file.as_deref().filter(|p| !options::probes_auto(p)) else {
        return Ok(());
    };
    if o.probes_by_model.iter().any(|(m, _)| m == id) {
        return Ok(());
    }
    let entry = cfg.models.iter().find(|m| m.id == id).ok_or("missing Direct alias")?;
    let spec = crate::engine::model_spec(&entry.dir)?;
    let (qcfg, _) = engine_config_of(cfg, id, &entry.dir, served_max_ctx(cfg, id, &entry.dir));
    let why = crate::engine::insight::calibrate::foreign(&qcfg, file, crate::engine::insight::hidden_width(&spec), spec.n_layers)?;
    if let (true, Some(why)) = (options::set_own_probes(id, why.is_some()), why) {
        eprintln!("[server] model {id}: {} {} is not for this model ({why}); it makes its own probes at its first load", options::PROBES_FLAG, file.display());
    }
    Ok(())
}

/// The owner of every alias, planned from `cfg`. `preflight` also opens the shared NIC profiles.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(in crate::server) fn routes_of(
    cfg: &ServerConfig,
    [q3, q4, mg, g4, ik2]: PerFamily<Option<DirectAliases<'_>>>,
    reader: Option<&str>,
    schedule: Option<&str>,
    preflight: bool,
) -> Result<Routes, String> {
    use crate::engine::qwen4::direct;
    let mut routes = Routes::new();
    crate::nic::options::set_several_models(cfg.models.len() > 1);
    for id in [&q3, &q4, &mg, &g4, &ik2].into_iter().flatten().flat_map(|a| a.ids) {
        // (no taps, so no probes)
        if !takes_taps(cfg, id) {
            continue;
        }
        choose_probes(cfg, id).map_err(|e| format!("Direct alias {id}: {e}"))?;
    }
    if let Some(DirectAliases { ids, h6, profile }) = q3 {
        if !h6.is_file() {
            return Err("--q3-direct-model needs an H6 file".into());
        }
        let mut profiles = std::collections::BTreeSet::new();
        for id in ids {
            let entry = cfg
                .models
                .iter()
                .find(|m| m.id == *id)
                .ok_or("missing Direct alias")?;
            let par = cfg
                .per_model
                .iter()
                .find(|(k, _)| k == id)
                .and_then(|(_, o)| o.parallel)
                .unwrap_or(cfg.parallel);
            // one lane's share of the model's context (the total of its lanes)
            let budget = super::super::ctx_budget::CtxBudget::of(cfg, id);
            let req_ctx = budget.per_slot().map_err(|e| format!("Direct alias {id}: {e}"))?;
            if par > 1 {
                if par > 64 || !crate::engine::qwen3::direct_context_supported(req_ctx) {
                    return Err(format!(
                        "Direct alias {id} batched mode (--parallel {par}) requires 2..=64 lanes and a context that is a multiple of 4096 up to {} per lane, got {req_ctx} per lane ({} in total)",
                        crate::engine::qwen3::DIRECT_REACH, budget.total
                    ));
                }
                let ctx = served_max_ctx(cfg, id, &entry.dir);
                let (plan, _) = engine_config_of(cfg, id, &entry.dir, ctx);
                validate_batch(&plan).map_err(|e| format!("Direct alias {id}: {e}"))?;
                // (no model that routes experts has lanes here)
                let profile = nic_profile_of(cfg, id, profile.clone());
                profiles.extend(profile.clone().map(|p| (p, false)));
                let bytes = crate::engine::qwen3::direct::serving_bytes(&plan, profile.is_some());
                routes.insert(id.clone(), Route::planned(id, bytes, |bytes| Route::Q3Batch { h6: h6.clone(), profile, bytes })?);
                continue;
            }
            let profile = nic_profile_of(cfg, id, profile.clone());
            let routed = crate::engine::model_spec(&entry.dir)?.is_moe();
            profiles.extend(profile.clone().map(|p| (p, routed)));
            let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
            if !crate::engine::qwen3::direct_context_supported(own.and_then(|o| o.max_ctx).unwrap_or(cfg.max_ctx))
                || own.and_then(|o| o.parallel).unwrap_or(cfg.parallel) != 1
            {
                return Err(format!(
                    "Direct alias {id} requires a context that is a multiple of 4096 up to {} and one lane",
                    crate::engine::qwen3::DIRECT_REACH
                ));
            }
            let ctx = served_max_ctx(cfg, id, &entry.dir);
            let (mut qcfg, _) = engine_config_of(cfg, id, &entry.dir, ctx);
            own_lookup(&qcfg, own.and_then(|o| o.draft_lookup)).map_err(|e| format!("Direct alias {id}: {e}"))?;
            configure_dspine(&mut qcfg);
            validate_dspine(&qcfg).map_err(|e| format!("Direct alias {id}: {e}"))?;
            let bytes = crate::engine::qwen3::direct::serving_bytes(&qcfg, profile.is_some());
            if routed {
                crate::engine::direct_owner::check_routed_images().map_err(|e| format!("Direct alias {id}: {e}"))?;
            }
            let images = qcfg.vision_max_patches > 0;
            routes.insert(
                id.clone(),
                Route::planned(id, bytes, |bytes| Route::DSpine {
                    h6: h6.clone(),
                    profile: profile.clone(),
                    images,
                    bytes,
                })?,
            );
        }
        for (p, routed) in profiles.iter().filter(|_| preflight) {
            direct::worker::preflight_dspine(&h6, p, *routed)?;
        }
    }
    if let Some(DirectAliases { ids, h6, profile }) = q4 {
        if !h6.is_file() {
            return Err("--q4-direct-model needs an H6 file".into());
        }
        let mut need_preflight = false;
        for id in ids {
            let entry = cfg
                .models
                .iter()
                .find(|m| m.id == *id)
                .ok_or("missing Direct alias")?;
            let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
            let par = own.and_then(|o| o.parallel).unwrap_or(cfg.parallel);
            // one lane's share of the model's context (the total of its lanes)
            let req_ctx = super::super::ctx_budget::CtxBudget::of(cfg, id)
                .per_slot()
                .map_err(|e| format!("Direct alias {id}: {e}"))?;
            let fusion = super::super::fusion::selected(cfg, id);
            let requested = fusion || own.is_some_and(|o| o.draft_model.is_some());
            need_preflight = true;
            let ple_reserve = Some(if cfg.prefix_slots == 0 {
                0
            } else {
                cfg.cache_ram_bytes.unwrap_or(0)
            });
            if par > 1 {
                if par > 64
                    || !(KV_CHUNK..=1_048_576).contains(&req_ctx)
                    || req_ctx % KV_CHUNK != 0
                    || own.is_some_and(|o| {
                        o.own_mtp
                            || o.vision_device.is_some()
                            || o.pooling.is_some()
                            || o.embed_batch.is_some()
                    })
                {
                    return Err(format!(
                        "Direct alias {id} batched mode (--parallel {par}, {req_ctx} positions per lane) requires 2..=64 lanes, context 4096..=1048576 (mult 4096) per lane, and no MTP/vision/embedding options"
                    ));
                }
                let (mut plan, _) = engine_config_of(cfg, id, &entry.dir, req_ctx);
                own_format(&mut plan);
                validate_q4_batch(&plan).map_err(|e| format!("Direct alias {id}: {e}"))?;
                crate::engine::qwen4_ple::plan_direct_ple_dir(&entry.dir, plan.ple_tier, ple_reserve)
                    .map_err(|e| format!("Direct alias {id}: {e}"))?;
                let mut spec = crate::engine::model_spec(&entry.dir)?;
                if !crate::engine::mme_moe::v2_model(&spec) {
                    return Err(format!("Direct alias {id} requires Qwen4-35B-A3B"));
                }
                spec.moe_routed = true;
                let plan = Qwen3Config { lanes: par, max_ctx: req_ctx, ..plan };
                direct::resolve_formats(&plan, &mut spec).map_err(|e| format!("Direct alias {id}: {e}"))?;
                let bytes = direct::batch_worker::plan_report(&plan, &spec, profile.is_some()).map(|(_, bytes)| bytes);
                routes.insert(
                    id.clone(),
                    Route::planned(id, bytes, |bytes| Route::Q4Batch {
                        h6: h6.clone(),
                        profile: profile.clone(),
                        bytes,
                    })?,
                );
                continue;
            }
            // Nothing chosen means these two. Another choice is for diagnostic runs.
            if direct::Options::choose(reader, schedule, false)? != direct::Options::TOKEN {
                return Err(
                    "--q4-direct-model (1-lane) runs with --q4-direct-g2r1 reports and --q4-direct-plan token only"
                        .into(),
                );
            }
            let profile = profile.clone();
            if !(KV_CHUNK..=1_048_576).contains(&req_ctx) || !req_ctx.is_multiple_of(KV_CHUNK)
                || own.is_some_and(|o| {
                    o.own_mtp
                        || o.pooling.is_some()
                        || o.embed_batch.is_some()
                })
            {
                return Err(format!("Direct alias {id} requires one lane at multiples of 4096 up to 1048576, and no MTP or embeddings"));
            }
            let ctx = served_max_ctx(cfg, id, &entry.dir);
            let mut spec = crate::engine::model_spec(&entry.dir)?;
            if !crate::engine::mme_moe::v2_model(&spec) {
                return Err(format!("Direct alias {id} requires Qwen4-35B-A3B"));
            }
            let (mut qcfg, _) = engine_config_of(cfg, id, &entry.dir, ctx);
            own_format(&mut qcfg);
            validate_options(&qcfg).map_err(|e| format!("Direct alias {id}: {e}"))?;
            crate::engine::qwen4_ple::plan_direct_ple_dir(&entry.dir, qcfg.ple_tier, ple_reserve)
                .map_err(|e| format!("Direct alias {id}: {e}"))?;
            spec.moe_routed = true;
            if requested != qcfg.spec.is_some() {
                return Err(format!("Direct alias {id} has inconsistent Direct verifier settings"));
            }
            configure_verifier(&mut qcfg);
            direct::resolve_formats(&qcfg, &mut spec).map_err(|e| format!("Direct alias {id}: {e}"))?;
            let bytes = direct::Options::TOKEN.verifier_bytes(&spec, &qcfg, profile.is_some());
            routes.insert(
                id.clone(),
                Route::planned(id, bytes, |bytes| Route::Qwen4 { h6: h6.clone(), profile, bytes })?,
            );
        }
        if need_preflight && preflight {
            if let Some(ref p) = profile {
                direct::worker::preflight(&h6, p)?;
            } else if let Some(id) = ids.iter().find(|id| matches!(routes.get(*id), Some(Route::Q4Batch { .. }))) {
                direct::worker::preflight_lanes().map_err(|e| format!("Direct alias {id}: {e}"))?;
            }
        }
    } else if reader.is_some() || schedule.is_some() {
        return Err("Qwen4 schedule flags require --q4-direct-model".into());
    }
    if let Some(DirectAliases { ids, h6, profile: nic }) = mg {
        if !h6.is_file() {
            return Err("--mg-direct-model needs an H6 file".into());
        }
        for id in ids {
            let entry = cfg
                .models
                .iter()
                .find(|m| m.id == *id)
                .ok_or("missing Direct alias")?;
            let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
            let par = own.and_then(|o| o.parallel).unwrap_or(cfg.parallel);
            // one lane's share of the model's context (the total of its lanes)
            let req_ctx = super::super::ctx_budget::CtxBudget::of(cfg, id)
                .per_slot()
                .map_err(|e| format!("Direct alias {id}: {e}"))?;
            let bad_common = own.is_some_and(|o| {
                o.own_mtp
                    || (par > 1 && o.draft_model.is_some())
                    || o.ple_tier.is_some()
                    || o.pooling.is_some()
                    || o.embed_batch.is_some()
            });
            if par == 0 || par > 64 || bad_common {
                return Err(format!("Direct alias {id} requires 1..=64 lanes, an optional single-lane assistant, no MTP or embedding options"));
            }
            if par == 1 && req_ctx > 1_048_576 {
                return Err(format!("Direct alias {id} requires context at most 1048576 for 1 lane"));
            }
            if par > 1 {
                crate::engine::muse_glimmer::direct::batch::lane_context(par as u32, req_ctx)
                    .map_err(|e| format!("Direct alias {id} batched mode (--parallel {par}): {e}"))?;
            }
            let ctx = served_max_ctx(cfg, id, &entry.dir);
            let (qcfg, _) = engine_config_of(cfg, id, &entry.dir, ctx);
            crate::engine::muse_glimmer::direct::descriptor(&qcfg)
                .map_err(|e| format!("Direct alias {id}: {e}"))?;
            let bytes = crate::engine::muse_glimmer::direct::serving_bytes_for(&qcfg, nic.is_some());
            routes.insert(id.clone(), Route::planned(id, bytes, |bytes| Route::Glimmer { h6: h6.clone(), profile: nic.clone(), bytes })?);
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
            let entry = cfg.models.iter().find(|m| m.id == *id).ok_or("missing Direct alias")?;
            let ctx = served_max_ctx(cfg, id, &entry.dir);
            let (qcfg, _) = engine_config_of(cfg, id, &entry.dir, ctx);
            let bytes = crate::engine::gemma4::direct::serving_bytes(&qcfg, nic.is_some());
            routes.insert(id.clone(), Route::planned(id, bytes, |bytes| Route::Gemma4 { h6: h6.clone(), profile: nic.clone(), bytes })?);
        }
        if let Some(p) = nic.as_ref().filter(|_| preflight) {
            crate::engine::insight::direct::stock::preflight(p)?;
        }
    }
    if let Some(DirectAliases { ids, h6, .. }) = ik2 {
        if !h6.is_file() {
            return Err("--ik2-direct-model needs an H6 file".into());
        }
        for id in ids {
            let entry = cfg.models.iter().find(|m| m.id == *id).ok_or("missing Direct alias")?;
            let ctx = served_max_ctx(cfg, id, &entry.dir);
            let (qcfg, _) = engine_config_of(cfg, id, &entry.dir, ctx);
            crate::engine::direct_owner::check_routed_images().map_err(|e| format!("Direct alias {id}: {e}"))?;
            let bytes = crate::engine::inkling2::direct::worker::serving_bytes(&qcfg);
            routes.insert(id.clone(), Route::planned(id, bytes, |bytes| Route::Inkling2 { h6: h6.clone(), bytes })?);
        }
    }
    Ok(routes)
}

pub fn run_routed_server(
    mut cfg: ServerConfig,
    owners: PerFamily<Option<DirectAliases<'_>>>,
    reader: Option<&str>,
    schedule: Option<&str>,
) -> Result<(), String> {
    let _ = SELECTION.set(Selection {
        families: owners.each_ref().map(|a| {
            a.as_ref().map(|a| (a.ids.to_vec(), a.h6.clone(), a.profile.clone()))
        }),
        reader: reader.map(str::to_string),
        schedule: schedule.map(str::to_string),
    });
    super::super::registry::restore(&mut cfg)?;
    select_families(
        cfg.models.iter().map(|m| m.id.as_str()),
        owners.each_ref().map(|a| a.as_ref().map_or(&[][..], |a| a.ids)),
    )?;
    prepare(&mut cfg, owners.each_ref().map(Option::as_ref))?;
    if cfg
        .card_queue
        .as_ref()
        .is_some_and(|g| g.owner.is_empty() || !g.dir.is_absolute())
    {
        return Err(
            "Direct routing requires a named card owner and absolute queue directory".into(),
        );
    }
    if cfg.mock_engine.is_some() || !cfg.profile.is_empty() || cfg.turn_prefill {
        return Err(
            "Direct routing cannot use mock engines, profile windows or turn prefill".into(),
        );
    }
    let options = crate::nic::options::get();
    if options.watchdog || options.recorder || options.capture_dir.is_some()
    {
        return Err(
            "Direct aliases support context radar, mind reader, observatory and steering".into(),
        );
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (owners, reader, schedule);
        Err("Direct workers require Linux x86-64".into())
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        log_prefill_commit(owners[1].as_ref().map_or(&[], |a| a.ids))?;
        let routes = routes_of(&cfg, owners, reader, schedule, true)?;
        // Only a model on the graph runtime can use the vendor's decoder library.
        cfg.vdec.library &= cfg.models.iter().any(|m| !routes.contains_key(&m.id));
        super::super::run_server_with(cfg, Some(super::Comparison::Aliases(routes)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dflash2_drafter_keeps_its_own_width_beside_lookup_rows_of_the_server() {
        use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};
        let with = |method| {
            let mut cfg = Qwen3Config::new("missing".into(), "missing".into());
            cfg.spec = Some(SpecConfig { method, draft_k: vec![7, 15] });
            cfg.step.draft_lookup = Some(8);
            configure_dspine(&mut cfg);
            (cfg.spec.as_ref().unwrap().draft_k.clone(), cfg.step.draft_lookup, own_lookup(&cfg, Some(8)).is_ok(), own_lookup(&cfg, Some(0)).is_ok())
        };
        assert_eq!(with(SpecMethod::DFlash2 { draft_model: "d".into() }), (vec![7], None, false, true));
        assert_eq!(with(SpecMethod::DSpine { draft_model: "d".into() }), (vec![7, 15], Some(8), true, true));
    }

    #[test]
    fn aliases_select_exactly_one_owner_and_leave_wave_available() {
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
    fn route_selection_leaves_wave_features_enabled_on_the_original_ids() {
        use super::super::Comparison;
        let routes = Comparison::Aliases(Routes::from([(
            "q4-direct".to_owned(),
            Route::Qwen4 {
                h6: "unused-h6".into(),
                profile: Some("unused-profile".into()),
                bytes: 1,
            },
        )]));
        assert!(routes.direct_alias("q4-direct"));
        for id in ["q4", "q4-fp8", "q38", "q38-fp8", "Q4-DIRECT"] {
            assert!(!routes.selects(id));
            assert!(!routes.direct_alias(id));
        }
        assert!(Comparison::WaveSteps.selects("q4"));
        assert!(!Comparison::WaveSteps.direct_alias("q4"));
    }

    #[test]
    fn batch_routes_reject_unwired_precision_and_support_host_readout() {
        use super::super::Comparison;
        for route in [
            Route::Q3Batch { h6: "unused".into(), profile: None, bytes: 1 },
            Route::Q4Batch { h6: "unused".into(), profile: None, bytes: 1 },
            Route::Inkling2 { h6: "unused".into(), bytes: 1 },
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
            cfg.kv_dtype = crate::verified::KvDtype::KvFp8;
            assert!(matches!(route.load(&cfg, None), Err(e) if e.contains("only implements") && e.contains("BF16")));
            let routes = Comparison::Aliases(Routes::from([("batch".into(), route)]));
            assert_eq!(routes.host_readout("batch"), Some(true));
            assert_eq!(routes.host_readout("graph"), None);
        }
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
        let q3 = || Route::Q3Batch { h6: "h6".into(), profile: Some("nic".into()), bytes: 7 };
        let q4 = || Route::Q4Batch { h6: "h6".into(), profile: Some("nic".into()), bytes: 7 };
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
            Route::Glimmer { h6: "h6".into(), profile: None, bytes: 7 },
            Route::Gemma4 { h6: "h6".into(), profile: None, bytes: 7 },
        ] {
            assert!(owner.of_one_lane(&of(1, 0)).is_none());
        }
    }

    /// The lanes of Qwen4 take a DFlash2 drafter and no other; those of Qwen3.8 none.
    #[test]
    fn only_the_qwen4_lanes_draft() {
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
    }

    #[test]
    fn glimmer_reads_rows_at_every_lane_count() {
        // one lane: the request's own picker; batched: the parent's, per lane
        use super::super::Comparison;
        for lanes in [1, 2, 64] {
            let route = Route::Glimmer { h6: "unused".into(), profile: None, bytes: 1 };
            let routes = Comparison::Aliases(Routes::from([("glimmer".into(), route)]));
            assert_eq!(routes.host_readout("glimmer"), Some(true));
            let family = crate::model_spec::ModelFamily::MuseGlimmer;
            assert!(crate::engine::has_logprob_readout(family, lanes));
            assert!(crate::engine::applies_penalties(family, lanes));
        }
    }

    #[test]
    fn direct_rejects_wave_features_before_replacing_an_owner() {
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
            |c| c.kv_dtype = crate::verified::KvDtype::KvFp8,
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
        for precision in [WeightPrecision::Fp8, WeightPrecision::HybridMoeFp8] {
            let mut fp8 = c.clone();
            fp8.precision = precision;
            fp8.fp8_act = Some("scales".into());
            validate_options(&fp8).unwrap();
            // converted weights run on the block verifier, one lane, with a BF16 KV
            fp8.lanes = 2;
            assert!(validate_options(&fp8).is_err());
            fp8.lanes = 1;
            fp8.kv_dtype = crate::verified::KvDtype::KvFp8;
            assert!(validate_options(&fp8).is_err());
            fp8.kv_dtype = c.kv_dtype;
            // with or without a drafter
            fp8.spec = None;
            validate_options(&fp8).unwrap();
        }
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
        assert!(select_families(ids.into_iter(), [&q3, &["q4".into()], &[], &[], &[]]).is_ok());
        assert!(select_families(ids.into_iter(), [&q3, &["bf".into()], &[], &[], &[]]).is_err());
        assert!(select_families(ids.into_iter(), [&["bf".into(), "bf".into()], &[], &[], &[], &[]]).is_err());
        assert!(select_families(ids.into_iter(), [&["FP".into()], &[], &[], &[], &[]]).is_err());
        assert!(select_families(["bf", "fp"].into_iter(), [&q3, &[], &[], &[], &[]]).is_ok());
        // a Gemma 4 alias is one family's alone too
        assert!(select_families(ids.into_iter(), [&q3, &[], &[], &[], &["q4".into()]]).is_ok());
        assert!(select_families(ids.into_iter(), [&q3, &[], &[], &["fp".into()], &[]]).is_err());
    }

    #[test]
    fn image_policy_is_resolved_per_dspine_alias() {
        use super::super::super::ModelRunOptions;
        use crate::verified::VisDevice::{VisCard, VisHost};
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
        use crate::model_spec::ModelFamily::{MuseGlimmer, Qwen35Dense, Qwen4Moe};
        use crate::verified::VisDevice::{VisCard, VisHost};
        let with = |family, patches, device, server, tiles| {
            let mut own = ModelRunOptions { vision_patches: patches, vision_device: device, ..Default::default() };
            resolve_lanes(&mut own, family, false, server, tiles).map(|()| (own.vision_patches, own.vision_device))
        };
        let resolved = |family, patches, device, server| with(family, patches, device, server, true);
        for server in [None, Some(VisCard), Some(VisHost)] {
            for family in [Qwen35Dense, MuseGlimmer] {
                assert_eq!(resolved(family, None, None, server), Ok((None, server)));
                assert_eq!(resolved(family, Some(0), None, server), Ok((Some(0), None)));
                assert_eq!(resolved(family, Some(256), Some(VisHost), server), Ok((Some(256), Some(VisHost))));
                assert_eq!(resolved(family, Some(256), None, server), Ok((Some(256), Some(server.unwrap_or(VisCard)))));
            }
            assert_eq!(resolved(Qwen4Moe, None, None, server), Ok((Some(0), None)));
            assert!(resolved(Qwen4Moe, Some(256), None, server).is_err() && resolved(Qwen4Moe, None, Some(VisHost), server).is_err());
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
        // a drafter: those of Qwen4 alone, and without a seed beside it
        for (family, seeded, runs) in [(Qwen4Moe, false, true), (Qwen4Moe, true, false), (Qwen35Dense, false, false), (MuseGlimmer, false, false)] {
            let mut own = ModelRunOptions { draft_model: Some("draft".into()), ..Default::default() };
            assert_eq!(resolve_lanes(&mut own, family, seeded, None, true).is_ok(), runs);
        }
        let mut own = ModelRunOptions { own_mtp: true, ..Default::default() };
        assert!(resolve_lanes(&mut own, Qwen35Dense, false, None, true).is_err());
    }

    /// Server-wide radar, reader and observatory options leave these aliases alone.
    #[test]
    fn embedding_and_routed_qwen3_aliases_take_no_taps() {
        use crate::model_spec::ModelFamily::{Gemma4, MuseGlimmer, Qwen35Dense, Qwen35Moe, Qwen4Moe};
        assert!([Qwen35Dense, Qwen4Moe, MuseGlimmer, Gemma4].iter().all(|&f| has_taps(f, 1, false, false)));
        assert!(!has_taps(Qwen35Moe, 1, false, false) && has_taps(Qwen35Moe, 1, false, true));
        assert!(!has_taps(Qwen35Dense, 1, true, true));
        assert!(!has_taps(ModelFamily::Inkling2, 1, false, true));
        // (a load without them does not calibrate probes first)
        assert_eq!([(true, true), (true, false), (false, true)].map(|(direct, taps)| super::super::probes_of(direct, taps).is_ok()), [true, false, false]);
        // several lanes
        let four: Vec<_> = [Qwen35Dense, Qwen35Moe, Qwen4Moe, MuseGlimmer, Gemma4].into_iter().filter(|&f| has_taps(f, 4, false, true)).collect();
        assert_eq!(four, [Qwen35Dense, Qwen4Moe, MuseGlimmer, Gemma4]);
    }

    #[test]
    fn an_embedding_alias_runs_alone_on_one_lane() {
        use super::super::super::ModelRunOptions;
        let mut own = ModelRunOptions { embed_batch: Some(1024), pooling: Some(crate::model_spec::PoolingType::Mean), ..Default::default() };
        resolve_embedding(&mut own, 1, false, None).unwrap();
        assert_eq!((own.vision_patches, own.embed_batch), (Some(0), Some(1024)));
        assert!(resolve_embedding(&mut own, 2, false, None).unwrap_err().contains("one lane"));
        assert!(resolve_embedding(&mut own, 1, true, None).is_err());
        // images follow the server, and the alias where it says something itself
        use crate::verified::VisDevice::{VisCard, VisHost};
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
            resolve_plain(&mut own, 1, false).unwrap();
            resolve_plain(&mut own, 4, false).unwrap();
            assert_eq!((own.own_mtp, own.vision_patches), (own_mtp, Some(0)));
            assert!(resolve_plain(&mut own, 1, true).unwrap_err().contains("own drafter alone"));
            assert!([0, 65].iter().all(|&n| resolve_plain(&mut own, n, false).unwrap_err().contains("1 to 64 lanes")));
            own.draft_model = Some("draft".into());
            assert!(resolve_plain(&mut own, 1, false).is_err());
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
        let card = 95 * G + crate::engine::direct_hbm::SCAL_POOLS;
        assert!(q4_of(95 * G).check_memory("df", Some(card)).is_ok());
        assert!(q4_of(200 * G).check_memory("df", None).is_ok(), "an unknown card refuses nothing");
        let e = q4_of(95 * G + 1).check_memory("df", Some(card)).unwrap_err();
        assert!(e.starts_with("df needs 95.00 GiB of card memory with these settings, 1 MiB more than the 95.00 GiB a load may use."), "{e}");
        // kept positions gave way before, so the advice never names a count of them
        assert!(e.contains("a smaller --prefix-cache does not help") && e.contains("Choose a smaller context"), "{e}");
        // a plan that is too large refuses its own model, and any other failure ends the start
        let large = crate::engine::direct_hbm::no_room("1 byte short");
        let none = Route::planned("df", Err(format!("lanes: {large}; none fits")), |_| unreachable!()).unwrap();
        assert_eq!(none.check_memory("df", Some(card)).unwrap_err(), format!("Direct alias df: lanes: {large}; none fits"));
        let e = Route::planned("df", Err("no such option".into()), |_| unreachable!()).err();
        assert_eq!(e.as_deref(), Some("Direct alias df: no such option"));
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
            for device in [crate::verified::VisDevice::VisCard, crate::verified::VisDevice::VisHost] {
                c.vision_device = device;
                validate_dspine(&c).unwrap();
            }
            c.lanes = 2;
            assert!(validate_dspine(&c).is_err());
        }
    }
}
