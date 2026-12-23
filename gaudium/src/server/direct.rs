//! Matched externally leased Direct owners behind the ordinary HTTP server.
//! All requests use the same admission, tokenizer, queue and response code.
use super::{GenEngine, Qwen3Config, ServerConfig, KV_CHUNK};
use crate::engine::fp8_graph::WeightPrecision;
use std::path::PathBuf;

mod aliases;
#[cfg(test)]
pub(super) use aliases::Route;
pub(super) use aliases::{admit, family_of};
pub use aliases::{run_alias_server, run_routed_server, DirectAliases};

pub(super) enum Comparison {
    Aliases(aliases::Routes),
    Direct(Direct),
    DSpine { h6: PathBuf, nic: Option<PathBuf>, resident_bytes: u64 },
    WaveSteps,
}

impl Comparison {
    // None delegates to the graph engine. Require each new route to
    // declare whether the server can score and mask its target rows.
    pub(super) fn host_readout(&self, id: &str) -> Option<bool> {
        use aliases::Route;
        match self {
            Self::WaveSteps => None,
            Self::Direct(_) | Self::DSpine { .. } => Some(true),
            Self::Aliases(routes) => routes.get(id).map(|route| match route {
                Route::Q3Batch { .. } | Route::Q4Batch { .. }
                | Route::Qwen4 { .. } | Route::DSpine { .. }
                // one lane: the request's own picker; batched: the parent's
                | Route::Glimmer { .. }
                // the parent picks every row a request controls
                | Route::Gemma4 { .. } => true,
            }),
        }
    }

    pub(super) fn dspine_worker(&self, id: &str) -> bool {
        matches!(self, Self::Aliases(routes) if matches!(routes.get(id), Some(aliases::Route::DSpine { .. })))
    }

    pub(super) fn q4_verifier(&self, id: &str) -> bool {
        matches!(self, Self::Aliases(routes) if matches!(routes.get(id),
            Some(aliases::Route::Qwen4 { verifier: true, .. })))
    }

    // A DFlash2 worker can preview a greedy or sampled block without
    // accepting a grammar or penalty inside that block.
    pub(super) fn preview_worker(&self, id: &str) -> bool {
        self.dspine_worker(id) || self.q4_verifier(id)
    }

    // The DSpine owners and the Qwen4 block verifiers (in process, or a worker whose parent
    // picks) compare each proposal with the actual target pick, including a grammar or
    // penalty applied on the host.
    pub(super) fn verifies_host_picks(&self, id: &str) -> bool {
        matches!(self, Self::DSpine { .. } | Self::Direct(_))
            || self.dspine_worker(id)
            || self.q4_verifier(id)
    }

    pub(super) fn direct_alias(&self, id: &str) -> bool {
        !matches!(self, Self::WaveSteps) && self.selects(id)
    }

    pub(super) fn selects(&self, id: &str) -> bool {
        match self {
            Self::Aliases(routes) => routes.contains_key(id),
            Self::WaveSteps | Self::Direct(_) | Self::DSpine { .. } => true,
        }
    }
}

pub(super) struct Direct {
    h6: PathBuf,
    nic: Option<PathBuf>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    options: crate::engine::qwen4::direct::Options,
    pub(super) resident_bytes: u64,
}

impl Direct {
    pub(super) fn load(&self, cfg: &Qwen3Config) -> Result<Box<dyn GenEngine>, String> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            crate::engine::qwen4::direct::load_with_profile(
                cfg,
                &self.h6,
                None,
                self.options,
                None,
                self.nic.as_deref(),
            )
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            let _ = (cfg, &self.h6, &self.nic);
            Err("--q4-direct requires Linux x86-64".into())
        }
    }
}

// Keep endpoint options shared. A hardware, model or recipe switch needs
// explicit support before either comparison process may accept it.
fn shared(flag: &str) -> bool {
    matches!(
        flag,
        "--serve"
            | "--host"
            | "--port"
            | "--model"
            | "--kernels"
            | "--ui-dir"
            | "--max-ctx"
            | "--model-ctx"
            | "--parallel"
            | "--precision"
            | "--no-cache"
            | "--no-vision"
            | "--lazy"
            | "--verbose"
            | "--idle-park"
            | "--api-key"
            | "--loop-guard"
            | "--response-store"
            | "--response-store-mb"
            | "--max-choices"
            | "--tls-cert"
            | "--tls-key"
            | "--tls-http"
            | "--hsts-max-age"
            | "--a2ui"
            | "--a2ui-prompt"
            | "--effort-levels"
            | "--debug-endpoints"
            | "--mcp-proxy"
            | "--mcp-proxy-allow"
            | "--mcp-proxy-allow-private"
            | "--mcp-proxy-ca"
            | "--mcp-proxy-max-mb"
            | "--mcp-proxy-timeout"
            | "--server-name"
            | "--pdf-max-mb"
            | "--pdf-max-pages"
            | "--pdf-max-inflate-mb"
            | "--pdf-max-heap-mb"
            | "--pdf-max-docs"
            | "--pdf-max-forms"
            | "--pdf-max-work"
            | "--files-dir"
            | "--files-quota-gb"
            | "--files-max-mb"
            | "--files-max-count"
    )
}

fn allowed(flag: &str) -> bool {
    shared(flag)
        || matches!(
            flag,
            "--q4-direct"
                | "--q4-direct-g2r1"
                | "--q4-direct-plan"
                | "--q4-direct-nic"
                | "--prefix-cache"
        )
}

fn allowed_step(flag: &str) -> bool {
    shared(flag) || matches!(flag, "--q4-step-prefill" | "--cache-dir")
}

fn check_server(
    cfg: &ServerConfig,
    flags: &[&str],
    mode: &str,
    supports: fn(&str) -> bool,
) -> Result<(), String> {
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return Err(format!("{mode} requires Linux x86-64"));
    }
    if let Some(flag) = flags.iter().find(|f| !supports(f)) {
        return Err(format!("--serve {mode} does not support {flag}"));
    }
    let [model] = cfg.models.as_slice() else {
        return Err(format!("--serve {mode} requires one Qwen4-35B-A3B model"));
    };
    if cfg.max_ctx != KV_CHUNK
        || cfg.parallel != 1
        || cfg.card_queue.is_some()
        || cfg.mock_engine.is_some()
        || cfg.ghost_drafts
        || cfg.turn_prefill
        || cfg.embeddings
        || cfg.per_model.iter().any(|(id, opts)| {
            id != &model.id
                || opts.parallel.is_some_and(|n| n != 1)
                || opts.max_ctx.is_some_and(|n| n != KV_CHUNK)
                || opts.own_mtp
                || opts.draft_model.is_some()
                || !matches!(
                    opts.precision,
                    None | Some(WeightPrecision::Bf16 | WeightPrecision::Auto)
                )
        })
    {
        return Err(format!(
            "--serve {mode} requires BF16, K=0, one lane, context 4096 and an external lease"
        ));
    }
    Ok(())
}

fn text_only(cfg: &mut ServerConfig) {
    cfg.vision = false;
    // Opening the hardware codec would also load libSynapse in a Direct owner.
    cfg.vdec.mode = crate::verified::VdecMode::VdecModeCpu;
    cfg.vdec.hbm_bps = 0;
    cfg.cache_ram_bytes = Some(0);
    cfg.prefix_slots = 0;
    cfg.recipe_preparation = super::RecipePreparation::OnDemand;
}

/// Use the ordinary Wave engine, running its K=0 graph on every prompt row.
/// Disable all prefix reuse so each request can be compared with Direct-SCAL.
pub fn run_step_server(mut cfg: ServerConfig, flags: &[&str]) -> Result<(), String> {
    check_server(&cfg, flags, "--q4-step-prefill", allowed_step)?;
    if !crate::mme::start::started().is_some_and(|s| s.is_v2() && s.buckets_requested) {
        return Err("--serve --q4-step-prefill requires --mme-firmware and --mme-buckets-v2".into());
    }
    let model = &cfg.models[0];
    let spec = crate::engine::model_spec(&model.dir)?;
    if !crate::engine::mme_moe::v2_model(&spec) || spec.fp8_quantized {
        return Err("--serve --q4-step-prefill requires the Qwen4-35B-A3B BF16 checkpoint".into());
    }
    let id = Some(model.id.as_str());
    let patches = crate::weight_patch::options();
    let nic = crate::nic::options::get();
    if patches.for_model(id).is_some()
        || !patches.live_for(&model.id).is_empty()
        || nic.probes_for(id).is_some()
        || nic.steer_for(id).is_some()
    {
        return Err("--q4-step-prefill requires unmodified weights and no probes or steering".into());
    }
    text_only(&mut cfg);
    super::run_server_with(cfg, Some(Comparison::WaveSteps))
}

/// Run a single Qwen4 text server on the diagnostic engine that reads one row a step, for a
/// schedule or reader other than token with reports, inside an existing external card lease.
pub fn run_direct_server(
    mut cfg: ServerConfig,
    flags: &[&str],
    h6: PathBuf,
    nic: Option<PathBuf>,
    reader: Option<&str>,
    schedule: Option<&str>,
) -> Result<(), String> {
    if cfg.max_ctx != KV_CHUNK {
        return Err(format!("a --q4-direct-plan or --q4-direct-g2r1 other than token with reports runs the diagnostic engine that reads one row a step: text at context {KV_CHUNK} only. Leave them out for a longer context"));
    }
    check_server(&cfg, flags, "--q4-direct", allowed)?;
    let model = &cfg.models[0];
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let options = crate::engine::qwen4::direct::Options::parse(reader, schedule)?;
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let _ = (reader, schedule);
    if !h6.is_file()
        || nic
            .as_ref()
            .is_some_and(|p| !p.is_absolute() || !p.is_dir())
    {
        return Err(
            "--serve --q4-direct needs an H6 file and an absolute directory for any NIC profile"
                .into(),
        );
    }
    let mut spec = crate::engine::model_spec(&model.dir)?;
    if !crate::engine::mme_moe::v2_model(&spec) || spec.fp8_quantized {
        return Err("--serve --q4-direct requires the Qwen4-35B-A3B BF16 checkpoint".into());
    }
    spec.moe_routed = true;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    aliases::choose_probes(&cfg, &model.id)?;
    // Existing Direct comparisons start from zero state unless explicitly
    // requested. Never inherit the service's regular multi-model default.
    let slots = if flags.contains(&"--prefix-cache") {
        cfg.prefix_slots
    } else {
        0
    };
    let owner = Direct {
        h6,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        options,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        resident_bytes: {
            let probes = crate::nic::options::get().probes_for(Some(&model.id));
            let ask = crate::prefix_park::config_for(Some(&model.id));
            let park = options.park_with(&spec, slots, ask.as_ref(), None, false, probes.as_deref(), nic.is_some())?;
            options.serving_bytes(&spec, slots, park, probes.as_deref(), nic.is_some())?
        },
        nic,
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        resident_bytes: 0,
    };
    text_only(&mut cfg);
    cfg.prefix_slots = slots;
    cfg.no_cache = true;
    super::run_server_with(cfg, Some(Comparison::Direct(owner)))
}

#[cfg(test)]
mod tests {
    #[test]
    fn host_picks_keep_the_direct_dspine_method_only_on_the_selected_route() {
        use super::{aliases::Route, Comparison};
        let single = Comparison::DSpine {
            h6: "coefficients".into(),
            nic: None,
            resident_bytes: 1,
        };
        assert!(single.verifies_host_picks("standalone"));
        assert!(!single.dspine_worker("standalone"));
        let routed = Comparison::Aliases(
            [
                (
                    "draft".into(),
                    Route::DSpine {
                        h6: "coefficients".into(),
                        profile: Some("stock".into()),
                        bytes: 1,
                        images: true,
                    },
                ),
                (
                    "dflash".into(),
                    Route::Qwen4 {
                        verifier: true,
                        h6: "coefficients".into(),
                        profile: Some("reports".into()),
                        bytes: 1,
                        kept: [0; 2],
                    },
                ),
                (
                    "token".into(),
                    Route::Qwen4 {
                        verifier: false,
                        h6: "coefficients".into(),
                        profile: Some("reports".into()),
                        bytes: 1,
                        kept: [0; 2],
                    },
                ),
            ]
            .into(),
        );
        assert!(routed.verifies_host_picks("draft"));
        assert!(routed.dspine_worker("draft"));
        assert!(routed.preview_worker("draft"));
        assert!(routed.q4_verifier("dflash"));
        for id in ["draft", "token", "wave", "DFLASH"] {
            assert!(!routed.q4_verifier(id));
        }
        assert!(routed.preview_worker("dflash"));
        assert!(routed.verifies_host_picks("dflash"));
        assert!(!routed.preview_worker("token"));
        assert!(!routed.preview_worker("wave"));
        assert!(!routed.verifies_host_picks("token"));
        assert!(!routed.verifies_host_picks("wave"));
        assert!(!Comparison::WaveSteps.verifies_host_picks("draft"));
    }

    #[test]
    fn one_row_wave_uses_its_own_recipes_and_no_direct_controls() {
        for flag in ["--q4-step-prefill", "--cache-dir"] {
            assert!(super::allowed_step(flag));
            assert!(!super::allowed(flag));
        }
        for flag in [
            "--q4-direct",
            "--q4-direct-g2r1",
            "--q4-direct-plan",
            "--q4-direct-nic",
            "--prefix-cache",
            "--turn-prefill",
            "--draft-model",
            "--build-cache",
            "--model-vision",
        ] {
            assert!(!super::allowed_step(flag));
        }
    }

    #[test]
    fn direct_options_reject_unwired_modes() {
        for f in [
            "--mock-engine",
            "--cache-dir",
            "--turn-prefill",
            "--card-queue",
            "--vision-host",
            "--draft-model",
            "--kv-cache",
            "--profile-steps",
            "--xray",
            "--new-feature",
        ] {
            assert!(!super::allowed(f), "{f}");
        }
        for f in [
            "--model",
            "--q4-direct",
            "--q4-direct-nic",
            "--q4-direct-plan",
            "--q4-direct-g2r1",
            "--prefix-cache",
            "--tls-cert",
            "--api-key",
            "--a2ui",
            "--mcp-proxy",
            "--no-vision",
        ] {
            assert!(super::allowed(f), "{f}");
        }
    }
}

/// Single externally leased Direct model. The image tower runs in the SCAL owner's session, or
/// on the host. The CPU decoder shares no Synapse runtime with that owner.
pub fn run_dspine_server(
    mut cfg: ServerConfig, flags: &[&str], h6: PathBuf, nic: Option<PathBuf>,
) -> Result<(), String> {
    if let Some(flag)=flags.iter().find(|flag| !shared(flag) && !matches!(**flag,
        "--q3-direct" | "--q3-direct-nic" | "--prefix-cache" | "--draft-model" | "--draft-k" | "--draft-fp8"
        | "--fp8-act" | "--fp8-cache" | "--cache-dir" | "--vision-host" | "--vision-host-mb"
        | "--model-vision" | "--vision-max-patches" | "--vision-max-tokens"
        | "--embeddings" | "--embed-batch" | "--pooling"
    )){
        return Err(format!("--serve --q3-direct does not support {flag}"))
    }
    let [model]=cfg.models.as_slice() else{
        return Err("--serve --q3-direct needs one Qwen3 or Qwen3.8 model".into())
    };
    if !crate::engine::qwen3::direct_context_supported(cfg.max_ctx) || cfg.parallel!=1 || cfg.card_queue.is_some()||cfg.mock_engine.is_some()||
        cfg.turn_prefill||cfg.ghost_drafts||cfg.per_model.iter().any(|(key,o)|{
            key!=&model.id||o.own_mtp||o.parallel.is_some_and(|v|v!=1)||o.max_ctx.is_some_and(|v|v!=cfg.max_ctx)
        }){
        return Err("--serve --q3-direct requires an external lease, a context that is a multiple of 4096 up to 262144, and one lane".into())
    }
    cfg.audio_max_tokens=0;
    cfg.vdec.mode=crate::verified::VdecMode::VdecModeCpu;
    cfg.vdec.hbm_bps=0;
    cfg.prefix_slots=cfg.prefix_slots.min(1);
    cfg.cache_ram_bytes=Some(0);
    cfg.recipe_preparation=super::RecipePreparation::OnDemand;
    #[cfg(all(target_os="linux",target_arch="x86_64"))]
    if !aliases::embeds(&cfg, &model.id) {
        aliases::choose_probes(&cfg, &model.id)?;
    }
    let qcfg=super::engine_config_of(&cfg,&model.id,&model.dir,cfg.max_ctx).0;
    // an embedding model has no taps for a NIC profile
    let nic=nic.filter(|_|!qcfg.embed_mode);
    #[cfg(all(target_os="linux",target_arch="x86_64"))]
    {
        let resident_bytes=crate::engine::qwen3::direct::serving_bytes(&qcfg,nic.is_some())?;
        super::run_server_with(cfg,Some(Comparison::DSpine{h6,nic,resident_bytes}))
    }
    #[cfg(not(all(target_os="linux",target_arch="x86_64")))]
    {let _=(qcfg,h6,nic);Err("--q3-direct requires Linux x86-64".into())}
}
