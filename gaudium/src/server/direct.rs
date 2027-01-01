//! Matched externally leased Direct owners behind the ordinary HTTP server.
//! All requests use the same admission, tokenizer, queue and response code.
use super::{GenEngine, Qwen3Config, ServerConfig, KV_CHUNK};
use crate::engine::fp8_graph::WeightPrecision;
use std::path::PathBuf;

mod aliases;
#[cfg(test)]
pub(super) use aliases::Route;
pub(super) use aliases::ONE_QUEUE;
pub(super) use aliases::{
    family_of, install_selection, load_as_run, plan, run_managed_server, scales_to_come,
    scope_selection, scoped_selection_snapshot, selection_snapshot, settings, Refusal, Selection,
};
#[cfg(test)]
pub(super) use aliases::{lanes_widths, select_for_tests};
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
pub(super) use aliases::{
    leave_out_images, measure_first, measure_first_unpreflighted, planned_routes, prepare, routes_of,
};
pub use aliases::{
    complete_direct_selection, complete_direct_selection_for, run_alias_server,
    run_managed_server_with_defaults, run_routed_server, run_routed_server_with_defaults,
    DirectAliases, DirectDefaults,
};

#[cfg(test)]
thread_local! {
    /// How often this thread asked [`makes_probes`].
    pub(super) static PROBES_ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether a load of model `id` may make the probes it reads
/// (`--mind-reader auto`), or why not. It reads the description of the checkpoint, which takes milliseconds.
pub(super) fn makes_probes(cfg: &ServerConfig, id: &str) -> Result<(), &'static str> {
    #[cfg(test)]
    PROBES_ASKED.with(|n| n.set(n.get() + 1));
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let taps = aliases::takes_taps(cfg, id);
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let taps = { let _ = (cfg, id); true };
    probes_of(taps)
}

// TODO(proof #1217): a load that gives no readouts never waits for a calibration.
fn probes_of(taps: bool) -> Result<(), &'static str> {
    if taps { Ok(()) } else { Err("it is served without readouts") }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use aliases::check_q4_choice;
pub use aliases::check_routed_options;

pub(super) enum Comparison {
    Aliases(aliases::Routes),
    Direct(Direct),
    DSpine { h6: PathBuf, nic: Option<PathBuf>, resident_bytes: u64 },
}

impl Comparison {
    // A missing alias has no readout. Each route declares whether the
    // server can score and mask its target rows.
    pub(super) fn host_readout(&self, id: &str) -> Option<bool> {
        use aliases::Route;
        match self {
            Self::Direct(_) | Self::DSpine { .. } => Some(true),
            Self::Aliases(routes) => routes.get(id).map(|route| match route {
                Route::Q3Batch { .. } | Route::Q4Batch { .. }
                | Route::Qwen4 { .. } | Route::DSpine { .. }
                // one lane: the request's own picker; batched: the parent's
                | Route::Glimmer { .. }
                // the parent picks every row a request controls
                | Route::Gemma4 { .. } | Route::Inkling2 { .. } | Route::NemoChonk { .. }
                // (no request reaches it)
                | Route::Refused(_) => true,
            }),
        }
    }

    // A worker that drafts hands over the drafts of each step, on one lane and on several
    // (`LaneOut::Drafts`): ahead of the pass that verifies them, or on Gemma 4 and Inkling 2, whose
    // drafts and pass are one submission, ahead of its tokens.
    pub(super) fn ghost_drafts_off(&self, id: &str) -> Option<&'static str> {
        use aliases::Route;
        match self {
            Self::Aliases(routes) => match routes.get(id) {
                Some(
                    Route::DSpine { .. }
                    | Route::Qwen4 { .. }
                    | Route::Q3Batch { .. }
                    | Route::Q4Batch { .. }
                    | Route::Glimmer { .. }
                    | Route::Gemma4 { .. }
                    | Route::Inkling2 { .. },
                ) => None,
                Some(Route::NemoChonk { .. }) => {
                    use crate::engine::option_support::{direct_honours, DirectEngine, LoadOption};
                    direct_honours(DirectEngine::NemoChonk, LoadOption::GhostDrafts).err()
                }
                // (no request reaches it)
                Some(Route::Refused(_)) | None => {
                    Some("This engine does not stream speculative step drafts.")
                }
            },
            _ => Some("This engine does not stream speculative step drafts."),
        }
    }

    #[cfg(test)]
    pub(super) fn preview_worker(&self, id: &str) -> bool {
        self.ghost_drafts_off(id).is_none()
    }


    // A Direct lane verifies a drafted block against the actual target picks, row by row and
    // in order: the request's own picker applies its penalties, bias and grammar to each row
    // and records the row's log probabilities. So such a request keeps the drafter.
    // (a route whose lanes have no drafter is not asked)
    // TODO(proof #1217): a route is listed only when a block stops at the first pick
    // that differs from its draft, so a host-picked stream equals its K=0 stream.
    pub(super) fn verifies_host_picks(&self, id: &str) -> bool {
        use aliases::Route;
        match self {
            Self::DSpine { .. } | Self::Direct(_) => true,
            Self::Aliases(routes) => routes.get(id).is_some_and(|route| match route {
                Route::Qwen4 { .. } | Route::Q4Batch { .. } | Route::DSpine { .. } | Route::Q3Batch { .. } | Route::Glimmer { .. } | Route::Gemma4 { .. } | Route::Inkling2 { .. } | Route::NemoChonk { .. } => true,
                Route::Refused(_) => false,
            }),
        }
    }

    pub(super) fn nemo_formats(&self, id: &str) -> Option<crate::engine::nemochonk::cards::stage_loader::StageFormats> {
        let Self::Aliases(routes) = self else { return None };
        let aliases::Route::NemoChonk { formats, .. } = routes.get(id)? else { return None };
        Some(*formats)
    }

    pub(super) fn options_off(&self, id: &str) -> Option<&[crate::nic::options::Unavailable]> {
        match self {
            Self::Aliases(routes) => routes.get(id).and_then(aliases::Route::options_off),
            _ => None,
        }
    }

    pub(super) fn no_spare_nic(&self, id: &str) -> bool {
        matches!(
            self,
            Self::Aliases(routes)
                if matches!(routes.get(id), Some(aliases::Route::NemoChonk { cards, profile: None, .. }) if cards.len() > 1)
        )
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

// Keep endpoint options shared. A hardware or model switch needs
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
            | "--exit-on-card-fault"
            | "--stop-limit"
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
                | "--ple-tier"
        )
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
    cfg.vdec.mode = crate::decisions::VdecMode::VdecModeCpu;
    cfg.vdec.hbm_bps = 0;
    cfg.cache_ram_bytes = Some(0);
    cfg.prefix_slots = 0;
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
    if super::registry::managed() {
        return Err(
            "--serve --q4-direct diagnostic mode does not support GAUDIUM_MODEL_REGISTRY".into(),
        );
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let options = crate::engine::qwen4::direct::Options::parse(reader, schedule)?;
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let _ = (reader, schedule);
    if cfg.max_ctx != KV_CHUNK {
        return Err(format!("a --q4-direct-plan or --q4-direct-g2r1 other than token with reports runs the diagnostic engine that reads one row a step: text at context {KV_CHUNK} only. Leave them out for a longer context"));
    }
    check_server(&cfg, flags, "--q4-direct", allowed)?;
    cfg.draft_step.check_direct_step_flags("Direct Qwen4")?;
    let model = &cfg.models[0];
    let qcfg = crate::nic::options::with_configured_for(&model.id, || {
        super::engine_config_of(&cfg, &model.id, &model.dir, cfg.max_ctx).0
    });
    crate::engine::direct_hbm::check_in_process_placement(&qcfg)?;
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
    let ple_tier = cfg
        .per_model
        .iter()
        .find(|(id, _)| id == &model.id)
        .and_then(|(_, o)| o.ple_tier)
        .or(cfg.ple_tier);
    crate::engine::qwen4_ple::plan_direct_ple_dir(&model.dir, ple_tier, Some(0))?;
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
        resident_bytes: crate::nic::options::with_configured_for(&model.id, || {
            let probes = crate::nic::options::get().probes_for(Some(&model.id));
            crate::engine::insight::direct::profile::with_profile(nic.as_deref(), || {
                options.serving_bytes(&spec, slots, probes.as_deref(), nic.is_some())
            })
        })?,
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
        assert!(!single.preview_worker("standalone"));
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
                        h6: "coefficients".into(),
                        profile: Some("reports".into()),
                        bytes: 1,
                    },
                ),
                ("glimmer".into(), Route::Glimmer { h6: "coefficients".into(), profile: None, bytes: 1, beside: None }),
                ("gemma".into(), Route::Gemma4 { h6: "coefficients".into(), profile: None, bytes: 1, beside: None }),
                ("batch".into(), Route::Q3Batch { h6: "coefficients".into(), profile: None, bytes: 1, beside: None }),
                ("lanes".into(), Route::Q4Batch { h6: "coefficients".into(), profile: None, bytes: 1, beside: None }),
            ]
            .into(),
        );
        // (a load without a drafter offers no previews, whatever its route: `offers_ghosts`)
        for id in ["draft", "dflash", "glimmer", "gemma", "batch", "lanes"] {
            assert!(routed.preview_worker(id), "{id}");
        }
        for id in ["wave", "DFLASH"] {
            assert!(!routed.preview_worker(id), "{id}");
        }
        assert!(routed.verifies_host_picks("glimmer") && routed.verifies_host_picks("gemma"));
        // Lanes that draft: a request the host picks keeps the drafter.
        assert!(routed.verifies_host_picks("batch") && routed.verifies_host_picks("lanes"));
        assert!(routed.verifies_host_picks("draft"));
        assert!(routed.verifies_host_picks("dflash"));
        assert!(!routed.verifies_host_picks("wave"));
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

    /// Unmanaged standalone `--serve --q3-direct` and diagnostic `--serve --q4-direct` open
    /// in-process on the process's default card (bypassing `seat::program`). When `GAUDIUM_CARDS`
    /// names a PCI card (e.g. a different card than `GAUDI_CARD_ACCEL_INDEX=0`), both server entry
    /// points and the underlying in-process loaders fail closed before planning or device open.
    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn standalone_direct_rejects_env_pci_cards_before_card_open() {
        use crate::engine::direct_hbm::{with_test_probes, TestFixture, TEST_CARD_BYTES};
        use crate::engine::EngineConfig;
        use std::path::{Path, PathBuf};

        if std::env::var_os("TEST_STANDALONE_CARDS_ALONE").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .env("TEST_STANDALONE_CARDS_ALONE", "1")
                .env("GAUDIUM_CARDS", "02:00.0")
                .env(crate::media::probe::ACCEL_INDEX_ENV, "0")
                .args(["--exact", std::thread::current().name().unwrap()])
                .output()
                .unwrap();
            assert!(
                out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
                "{out:?}"
            );
            return;
        }

        let dir = std::env::temp_dir().join(format!("gaudium-standalone-cards-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let q3_dir = dir.join("q3");
        std::fs::create_dir_all(&q3_dir).unwrap();
        std::fs::write(
            q3_dir.join("config.json"),
            r#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":4096,"intermediate_size":12288,"vocab_size":151936,"num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128}"#,
        )
        .unwrap();
        let h6 = dir.join("h6");
        std::fs::write(&h6, b"h6").unwrap();

        let e = super::super::http_tests::embed_http_tests::build_embed_harness(
            &[("q3", true, Some("last"))],
            4096,
            64,
            1,
            Vec::new(),
            None,
        );
        let mut cfg = e.server_config();
        cfg.mock_engine = None;
        cfg.models = vec![super::super::ModelSpecEntry { id: "q3".into(), dir: q3_dir.clone() }];
        cfg.per_model.clear();
        cfg.max_ctx = 4096;
        cfg.parallel = 1;
        cfg.card_queue = None;

        // accel0 (01:00.0) has 48 GiB while GAUDIUM_CARDS=02:00.0 has 96 GiB.
        let fixture = TestFixture::from_cards(
            &[("01:00.0", 0, Some(48u64 << 30)), ("02:00.0", 1, Some(TEST_CARD_BYTES))],
            Ok(Some(PathBuf::from("/dev/accel/accel_controlD0"))),
        );
        with_test_probes(fixture, || {
            let err_q3 = super::run_dspine_server(cfg.clone(), &["--q3-direct"], h6.clone(), None).unwrap_err();
            assert!(
                err_q3.contains("GAUDIUM_CARDS") && err_q3.contains("02:00.0"),
                "standalone --q3-direct must refuse GAUDIUM_CARDS: {err_q3}"
            );

            let err_q4 = super::run_direct_server(cfg.clone(), &["--q4-direct"], h6.clone(), None, None, None).unwrap_err();
            assert!(
                err_q4.contains("GAUDIUM_CARDS") && err_q4.contains("02:00.0"),
                "diagnostic --q4-direct must refuse GAUDIUM_CARDS: {err_q4}"
            );

            // In-process engine loaders also fail closed via the same shared check.
            let mut eng = EngineConfig::new(q3_dir.clone(), PathBuf::from("kernels"));
            assert_eq!(eng.cards.as_deref(), Some("02:00.0"));
            assert!(crate::engine::qwen3::direct::load(&eng, &h6, None, false).err().unwrap().contains("GAUDIUM_CARDS"));
            assert!(crate::engine::qwen4::direct::load_with_profile(&eng, &h6, None, Default::default(), None, None).err().unwrap().contains("GAUDIUM_CARDS"));
            assert!(crate::engine::muse_glimmer::direct::load(&eng, &h6, None).err().unwrap().contains("GAUDIUM_CARDS"));
            eng.fp8_calibrate = true;
            assert!(crate::engine::gemma4::direct::calibrate(&eng, Path::new("h6"), None).err().unwrap().contains("GAUDIUM_CARDS"));
        });
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Single externally leased Direct model. The image tower runs in the SCAL owner's session, or
/// on the host.
pub fn run_dspine_server(
    mut cfg: ServerConfig, flags: &[&str], h6: PathBuf, nic: Option<PathBuf>,
) -> Result<(), String> {
    if super::registry::managed() {
        return Err(
            "--serve --q3-direct standalone mode does not support GAUDIUM_MODEL_REGISTRY".into(),
        );
    }
    if let Some(flag)=flags.iter().find(|flag| !shared(flag) && !matches!(**flag,
        "--q3-direct" | "--q3-direct-nic" | "--prefix-cache" | "--draft-model" | "--draft-k" | "--draft-tokens" | "--draft-fp8"
        | "--fp8-act" | "--fp8-cache" | "--cache-dir" | "--vision-host" | "--vision-host-mb"
        | "--model-vision" | "--vision-max-patches" | "--vision-max-tokens"
        | "--embeddings" | "--embed-batch" | "--pooling" | "--turn-prefill"
    )){
        return Err(format!("--serve --q3-direct does not support {flag}"))
    }
    let [model]=cfg.models.as_slice() else{
        return Err("--serve --q3-direct needs one Qwen3, Qwen3.6 or Qwen3.8 model".into())
    };
    if !crate::engine::qwen3::direct_context_supported(cfg.max_ctx) || cfg.parallel!=1 || cfg.card_queue.is_some()||cfg.mock_engine.is_some()||
        cfg.ghost_drafts||cfg.per_model.iter().any(|(key,o)|{
            key!=&model.id||o.own_mtp||o.parallel.is_some_and(|v|v!=1)||o.max_ctx.is_some_and(|v|v!=cfg.max_ctx)
        }){
        return Err("--serve --q3-direct requires an external lease, a context that is a multiple of 4096 up to 262144, and one lane".into())
    }
    cfg.draft_step.check_direct_step_flags("Direct Qwen3")?;
    cfg.audio_max_tokens=0;
    cfg.vdec.hbm_bps=0;
    cfg.prefix_slots=cfg.prefix_slots.min(1);
    #[cfg(all(target_os="linux",target_arch="x86_64"))]
    let taps=aliases::takes_taps(&cfg, &model.id);
    #[cfg(all(target_os="linux",target_arch="x86_64"))]
    if taps {
        aliases::choose_probes(&cfg, &model.id)?;
    }
    let qcfg=crate::nic::options::with_configured_for(&model.id, || {
        super::engine_config_of(&cfg,&model.id,&model.dir,cfg.max_ctx).0
    });
    crate::engine::direct_hbm::check_in_process_placement(&qcfg)?;
    // (a model without taps opens no NIC profile)
    #[cfg(all(target_os="linux",target_arch="x86_64"))]
    let nic=nic.and_then(|p| aliases::nic_profile_of(&cfg, &model.id, Some(p)));
    #[cfg(all(target_os="linux",target_arch="x86_64"))]
    {
        let resident_bytes=crate::nic::options::with_configured_for(&model.id, || {
            let _profile = crate::engine::insight::direct::profile::enter_profile(nic.as_deref());
            crate::engine::qwen3::direct::serving_bytes(&qcfg, nic.is_some())
        })?;
        super::run_server_with(cfg,Some(Comparison::DSpine{h6,nic,resident_bytes}))
    }
    #[cfg(not(all(target_os="linux",target_arch="x86_64")))]
    {let _=(qcfg,h6,nic);Err("--q3-direct requires Linux x86-64".into())}
}
