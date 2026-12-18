//! Select owners by the exact served ID. Two IDs may share a checkpoint
//! and have different capabilities. Ordinary Wave entries keep their options.
use super::super::{engine_config_of, served_max_ctx, CardQueueConfig, ServerConfig};
use super::{GenEngine, Qwen3Config, WeightPrecision, KV_CHUNK};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

pub(in crate::server) type Routes = BTreeMap<String, Route>;

/// A family shares authenticated files, never a model or a card owner.
pub struct DirectAliases<'a> {
    pub ids: &'a [String],
    pub h6: PathBuf,
    pub profile: Option<PathBuf>,
}

pub(in crate::server) enum Route {
    DSpine {
        h6: PathBuf,
        profile: PathBuf,
        bytes: u64,
        images: bool,
    },
    Qwen4 {
        dflash: bool,
        h6: PathBuf,
        profile: PathBuf,
        bytes: u64,
    },
}

impl Route {
    pub(in crate::server) fn check_memory(
        &self,
        id: &str,
        capacity: Option<u64>,
    ) -> Result<(), String> {
        let bytes = match self {
            Self::Qwen4 { bytes, .. } | Self::DSpine { bytes, .. } => *bytes,
        };
        if let Some(cap) = capacity.filter(|&n| n < bytes) {
            return Err(format!(
                "Direct alias {id} needs {bytes} bytes, card has {cap}"
            ));
        }
        eprintln!(
            "[server] Direct-SCAL alias {id} needs {bytes} HBM bytes including SDK reservations"
        );
        Ok(())
    }

    pub(in crate::server) fn configure(&self, cfg: &mut Qwen3Config) {
        if matches!(self, Self::DSpine { .. }) {
            configure_dspine(cfg);
        } else if matches!(self, Self::Qwen4 { dflash: true, .. }) {
            configure_dflash(cfg);
        }
    }

    pub(in crate::server) fn load(
        &self,
        cfg: &Qwen3Config,
        grant: Option<&CardQueueConfig>,
    ) -> Result<Box<dyn GenEngine>, String> {
        match self {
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
                        cfg, h6, profile, lease, *images,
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
                dflash,
                ..
            } => {
                validate_options(cfg)?;
                if *dflash != cfg.spec.is_some() {
                    return Err("Direct DFlash2 configuration changed after admission".into());
                }
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    let lease = grant.map(|g| (g.owner.as_str(), g.dir.as_path()));
                    crate::engine::qwen4::direct::worker::start(cfg, h6, profile, lease)
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                {
                    let _ = (grant, h6, profile);
                    Err("Direct workers require Linux x86-64".into())
                }
            }
        }
    }
}

// TODO(rusty-bends-overhaul): Resolve only named aliases, never a directory
// or a family. A repeated or unknown selector cannot change a Wave owner.
#[cfg(test)]
fn selected<'a>(models: impl Iterator<Item = &'a str>, requested: &[String]) -> Result<(), String> {
    select_families(models, &[], requested)
}

fn select_families<'a>(
    models: impl Iterator<Item = &'a str>,
    q3: &[String],
    q4: &[String],
) -> Result<(), String> {
    let mut available = BTreeSet::new();
    for id in models {
        if id.is_empty() || !available.insert(id) {
            return Err(format!("ambiguous model alias '{id}'"));
        }
    }
    let mut seen = BTreeSet::new();
    for (flag, ids) in [("--q3-direct-model", q3), ("--q4-direct-model", q4)] {
        for id in ids {
            if !available.contains(id.as_str()) || !seen.insert(id) {
                return Err(format!("unknown or repeated {flag} '{id}'"));
            }
        }
    }
    if seen.is_empty() || (q3.is_empty() && seen.len() >= available.len()) {
        return Err(
            "--q4-direct-model needs a distinct Direct alias alongside at least one Wave model"
                .into(),
        );
    }
    Ok(())
}

fn configure_dflash(cfg: &mut Qwen3Config) {
    // The token-only snapshots do not contain the draft context ring.
    cfg.prefix_slots = 0;
    cfg.prefix_ram_reservation = Some(0);
    cfg.host_cache = None;
}

fn validate_options(cfg: &Qwen3Config) -> Result<(), String> {
    use crate::engine::lm_head::LmHeadPrecision;
    use crate::verified::{IkMoeForm, KvDtype};
    if cfg.max_ctx != KV_CHUNK
        || cfg.lanes != 1
        || !matches!(cfg.precision, WeightPrecision::Bf16 | WeightPrecision::Auto)
        || cfg.spec.as_ref().is_some_and(|s| {
            !matches!(
                s.method,
                crate::engine::qwen3::spec::SpecMethod::DFlash2 { .. }
            ) || !s.draft_k.is_empty()
        })
        || cfg.vision_max_patches != 0
        || cfg.audio_max_tokens != 0
        || cfg.embed_mode
        || cfg.weight_patch.is_some()
        || !cfg.live_patches.is_empty()
        || cfg.steer_file.is_some()
        || cfg.fp8_act.is_some()
        || cfg.fp8_cache.is_some()
        || cfg.fp8_calibrate
        || cfg.lm_head != LmHeadPrecision::Bf16
        || cfg.kv_dtype != KvDtype::KvBf16
        || cfg.kv_scales.is_some()
        || cfg.moe_cache_mb != 0
        || cfg.moe_cache_host_mb != 0
        || !matches!(cfg.moe_form, IkMoeForm::IkMoeAuto | IkMoeForm::IkMoeRouted)
    {
        return Err("Direct Qwen4 needs BF16 text, context 4096, one lane, K=0 or adaptive DFlash2, no vision, weight patches, steering or expert cache".into());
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
    run_routed_server(
        cfg,
        None,
        Some(DirectAliases { ids, h6, profile }),
        reader,
        schedule,
    )
}

// Resolve the host tower before registration so metadata, memory planning,
// tokenization and worker startup all see the same alias-specific settings.
fn host_tower(own: &mut super::super::ModelRunOptions, enabled: bool) -> Result<(), String> {
    use crate::verified::VisDevice::{VisCard, VisHost};
    if own.draft_model.is_none()
        || own.own_mtp
        || own.ple_tier.is_some()
        || own.pooling.is_some()
        || own.embed_batch.is_some()
        || own.vision_device == Some(VisCard)
    {
        return Err("needs a DSpine drafter and host or disabled vision".into());
    }
    if own.vision_patches != Some(0) && (enabled || own.vision_patches.is_some()) {
        own.vision_device = Some(VisHost);
    }
    Ok(())
}

// No Wave cache state or precision override crosses into a fresh DSpine owner.
// The worker derives drafter precision from this alias's own target.
fn configure_dspine(cfg: &mut Qwen3Config) {
    cfg.prefix_slots = cfg.prefix_slots.min(1);
    cfg.prefix_ram_reservation = Some(0);
    cfg.host_cache = None;
    cfg.step.draft_fp8 = None;
}

fn validate_dspine(cfg: &Qwen3Config) -> Result<(), String> {
    if !crate::engine::qwen3::direct_context_supported(cfg.max_ctx)
        || cfg.lanes != 1
        || cfg.embed_mode
        || cfg.audio_max_tokens != 0
        || cfg.kv_scales.is_some()
        || cfg.moe_cache_mb != 0
        || cfg.moe_cache_host_mb != 0
        || (cfg.vision_max_patches > 0 && cfg.vision_device != crate::verified::VisDevice::VisHost)
    {
        return Err(
            "Direct DSpine requires one lane, context 4096 or 262144 and host or disabled vision".into(),
        );
    }
    Ok(())
}

pub fn run_routed_server(
    mut cfg: ServerConfig,
    q3: Option<DirectAliases<'_>>,
    q4: Option<DirectAliases<'_>>,
    reader: Option<&str>,
    schedule: Option<&str>,
) -> Result<(), String> {
    select_families(
        cfg.models.iter().map(|m| m.id.as_str()),
        q3.as_ref().map_or(&[], |a| a.ids),
        q4.as_ref().map_or(&[], |a| a.ids),
    )?;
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
    if options.watchdog || options.recorder || options.capture_dir.is_some() || options.asks_steer()
    {
        return Err(
            "Direct aliases support context radar, mind reader and observatory on the NICs".into(),
        );
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (q3, q4, reader, schedule);
        Err("Direct workers require Linux x86-64".into())
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use crate::engine::qwen4::direct;
        let mut routes = Routes::new();
        crate::nic::options::set_several_models(cfg.models.len() > 1);
        if let Some(DirectAliases { ids, h6, profile }) = q3 {
            let profile = profile
                .filter(|p| p.is_absolute() && p.is_dir())
                .ok_or("--q3-direct-model needs an absolute --q3-direct-nic profile directory")?;
            if !h6.is_file() {
                return Err("--q3-direct-model needs an H6 file".into());
            }
            for id in ids {
                let entry = cfg
                    .models
                    .iter()
                    .find(|m| m.id == *id)
                    .ok_or("missing Direct alias")?;
                let own = cfg
                    .per_model
                    .iter_mut()
                    .find(|(k, _)| k == id)
                    .map(|(_, o)| o)
                    .ok_or_else(|| format!("Direct alias {id} needs --draft-model {id}=<path>"))?;
                if !crate::engine::qwen3::direct_context_supported(own.max_ctx.unwrap_or(cfg.max_ctx))
                    || own.parallel.unwrap_or(cfg.parallel) != 1
                {
                    return Err(format!(
                        "Direct alias {id} requires context 4096 or 262144 and one lane"
                    ));
                }
                host_tower(own, cfg.vision).map_err(|e| format!("Direct alias {id} {e}"))?;
                let ctx = served_max_ctx(&cfg, id, &entry.dir);
                let (mut qcfg, _) = engine_config_of(&cfg, id, &entry.dir, ctx);
                configure_dspine(&mut qcfg);
                validate_dspine(&qcfg).map_err(|e| format!("Direct alias {id}: {e}"))?;
                let bytes = crate::engine::qwen3::direct::serving_bytes(&qcfg, true)
                    .map_err(|e| format!("Direct alias {id}: {e}"))?;
                let images = qcfg.vision_max_patches > 0;
                routes.insert(
                    id.clone(),
                    Route::DSpine {
                        h6: h6.clone(),
                        profile: profile.clone(),
                        images,
                        bytes,
                    },
                );
            }
            direct::worker::preflight_dspine(&h6, &profile)?;
        }
        if let Some(DirectAliases { ids, h6, profile }) = q4 {
            if reader != Some("reports") || schedule != Some("token") {
                return Err(
                    "--q4-direct-model needs --q4-direct-g2r1 reports --q4-direct-plan token"
                        .into(),
                );
            }
            let profile = profile
                .filter(|p| p.is_absolute() && p.is_dir())
                .ok_or("--q4-direct-model needs an absolute --q4-direct-nic profile directory")?;
            if !h6.is_file() {
                return Err("--q4-direct-model needs an H6 file".into());
            }
            let options = direct::Options::parse(reader, schedule)?;
            for id in ids {
                let entry = cfg
                    .models
                    .iter()
                    .find(|m| m.id == *id)
                    .ok_or("missing Direct alias")?;
                let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
                if own.and_then(|o| o.max_ctx).unwrap_or(cfg.max_ctx) != KV_CHUNK
                    || own.and_then(|o| o.parallel).unwrap_or(cfg.parallel) != 1
                    || own.is_some_and(|o| {
                        o.own_mtp
                            || o.ple_tier.is_some()
                            || o.vision_device.is_some()
                            || o.pooling.is_some()
                            || o.embed_batch.is_some()
                    })
                {
                    return Err(format!("Direct alias {id} requires context 4096, one lane, no MTP, vision or embedding options"));
                }
                let ctx = served_max_ctx(&cfg, id, &entry.dir);
                let mut spec = crate::engine::model_spec(&entry.dir)?;
                if !crate::engine::mme_moe::v2_model(&spec) || spec.fp8_quantized {
                    return Err(format!("Direct alias {id} requires Qwen4-35B-A3B BF16"));
                }
                let (mut qcfg, _) = engine_config_of(&cfg, id, &entry.dir, ctx);
                validate_options(&qcfg).map_err(|e| format!("Direct alias {id}: {e}"))?;
                spec.moe_routed = true;
                let requested = own.is_some_and(|o| o.draft_model.is_some());
                if requested != qcfg.spec.is_some() {
                    return Err(format!("Direct alias {id} requires an explicit matching DFlash2 profile for speculation"));
                }
                let bytes = if requested {
                    configure_dflash(&mut qcfg);
                    options.dflash_bytes(&spec, &qcfg)?
                } else {
                    options.serving_bytes(&spec, 0, qcfg.probes_file.as_deref(), true)?
                };
                routes.insert(
                    id.clone(),
                    Route::Qwen4 {
                        dflash: requested,
                        h6: h6.clone(),
                        profile: profile.clone(),
                        bytes,
                    },
                );
            }
            direct::worker::preflight(&h6, &profile)?;
        } else if reader.is_some() || schedule.is_some() {
            return Err("Qwen4 schedule flags require --q4-direct-model".into());
        }
        super::super::run_server_with(cfg, Some(super::Comparison::Aliases(routes)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(check(&["q4", "q4-fp8", "q4-direct"]).is_err());
        assert!(selected(["a", "a"].into_iter(), &["a".into()]).is_err());
    }

    #[test]
    fn route_selection_leaves_wave_features_enabled_on_the_original_ids() {
        use super::super::Comparison;
        let routes = Comparison::Aliases(Routes::from([(
            "q4-direct".to_owned(),
            Route::Qwen4 {
                dflash: false,
                h6: "unused-h6".into(),
                profile: "unused-profile".into(),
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
    fn direct_rejects_wave_features_before_replacing_an_owner() {
        let cfg = || Qwen3Config::new("missing-model".into(), "missing-kernels".into());
        validate_options(&cfg()).unwrap();
        for mutate in [
            (|c: &mut Qwen3Config| c.lanes = 2) as fn(&mut Qwen3Config),
            |c| c.vision_max_patches = 256,
            |c| c.max_ctx = 8192,
            |c| c.embed_mode = true,
            |c| c.fp8_act = Some("scales".into()),
            |c| c.kv_dtype = crate::verified::KvDtype::KvFp8,
            |c| c.moe_cache_mb = 128,
        ] {
            let mut c = cfg();
            mutate(&mut c);
            assert!(validate_options(&c).is_err());
        }
    }

    #[test]
    fn direct_dflash_profile_leaves_token_and_dspine_settings_untouched() {
        use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};
        let mut c = Qwen3Config::new("model".into(), "kernels".into());
        c.prefix_slots = 3;
        let q4 = Route::Qwen4 {
            dflash: false,
            h6: "h".into(),
            profile: "nic".into(),
            bytes: 16,
        };
        q4.configure(&mut c);
        assert_eq!(c.prefix_slots, 3);
        let q4 = Route::Qwen4 {
            dflash: true,
            h6: "h".into(),
            profile: "nic".into(),
            bytes: 16,
        };
        c.spec = Some(SpecConfig {
            method: SpecMethod::DFlash2 {
                draft_model: "draft".into(),
            },
            draft_k: vec![],
        });
        validate_options(&c).unwrap();
        q4.configure(&mut c);
        assert_eq!(c.prefix_slots, 0);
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
        assert!(select_families(ids.into_iter(), &q3, &["q4".into()]).is_ok());
        assert!(select_families(ids.into_iter(), &q3, &["bf".into()]).is_err());
        assert!(select_families(ids.into_iter(), &["bf".into(), "bf".into()], &[]).is_err());
        assert!(select_families(ids.into_iter(), &["FP".into()], &[]).is_err());
        assert!(select_families(["bf", "fp"].into_iter(), &q3, &[]).is_ok());
    }

    #[test]
    fn image_policy_is_resolved_per_dspine_alias() {
        use super::super::super::ModelRunOptions;
        use crate::verified::VisDevice::{VisCard, VisHost};
        let mut own = ModelRunOptions::default();
        assert!(host_tower(&mut own, true).is_err());
        own.draft_model = Some("draft".into());
        host_tower(&mut own, false).unwrap();
        assert!(own.vision_device.is_none());
        host_tower(&mut own, true).unwrap();
        assert!(own.vision_device == Some(VisHost));
        own.vision_patches = Some(2048);
        host_tower(&mut own, false).unwrap();
        assert_eq!(own.vision_patches, Some(2048));
        own.vision_device = Some(VisCard);
        assert!(host_tower(&mut own, true).is_err());
        own.vision_patches = Some(0);
        own.vision_device = None;
        host_tower(&mut own, true).unwrap();
        assert!(own.vision_device.is_none());
        assert_eq!(own.vision_patches, Some(0));
    }

    #[test]
    fn only_direct_dspine_can_select_the_full_context() {
        let mut cfg = Qwen3Config::new("model".into(), "kernels".into());
        for (ctx, ok) in [(4096, true), (8192, false), (262_144, true), (262_145, false)] {
            cfg.max_ctx = ctx;
            assert_eq!(validate_dspine(&cfg).is_ok(), ok);
        }
        cfg.max_ctx = 262_144;
        assert!(validate_options(&cfg).is_err());
        cfg.lanes = 2;
        assert!(validate_dspine(&cfg).is_err());
    }

    #[test]
    fn dspine_cache_settings_are_local_and_repeatable() {
        let q4 = Route::Qwen4 {
            dflash: false,
            h6: "h6".into(),
            profile: "q4".into(),
            bytes: 9,
        };
        let q3 = Route::DSpine {
            h6: "h6".into(),
            profile: "q3".into(),
            bytes: 11,
            images: true,
        };
        assert!(q3.check_memory("bf", Some(10)).is_err());
        assert!(q3.check_memory("bf", Some(11)).is_ok());
        for precision in [WeightPrecision::Bf16, WeightPrecision::Fp8] {
            let mut c = Qwen3Config::new("model".into(), "kernels".into());
            c.precision = precision;
            c.prefix_slots = 4;
            c.prefix_ram_reservation = Some(65536);
            c.step.draft_fp8 = Some(false);
            q4.configure(&mut c);
            assert_eq!(c.prefix_slots, 4);
            assert_eq!(c.prefix_ram_reservation, Some(65536));
            assert_eq!(c.step.draft_fp8, Some(false));
            q3.configure(&mut c);
            q3.configure(&mut c);
            assert_eq!(c.prefix_slots, 1);
            assert_eq!(c.prefix_ram_reservation, Some(0));
            assert!(c.step.draft_fp8.is_none());
            assert!(c.precision == precision);
            validate_dspine(&c).unwrap();
            c.vision_max_patches = 256;
            c.vision_device = crate::verified::VisDevice::VisCard;
            assert!(validate_dspine(&c).is_err());
            c.vision_device = crate::verified::VisDevice::VisHost;
            validate_dspine(&c).unwrap();
            c.lanes = 2;
            assert!(validate_dspine(&c).is_err());
        }
    }
}
