//! Model admission, lane/context/vision/drafter planning, engine config, and recipe cache build.

use super::*;

/// The host-RAM tier's store of a server with this configuration (`None`: off): its budget
/// from `--cache-ram`, or the default share of the host memory available now, checked against
/// what the host and its control groups can give beside what a loaded engine takes for its
/// copies (the pinned transfer ring, and the buffer of its first copies at each load). A
/// budget that was asked for and cannot be honoured is an error with the numbers. This is the
/// plan; each of those allocations is asked for again when it is made
/// (`hostmem::Admitted`).
pub(super) fn host_cache_of(cfg: &ServerConfig) -> Result<Option<Arc<crate::cache_ram::SharedCache>>, String> {
    use crate::synapse::xfer::{XferRing, RING_BUFS, RING_BUF_BYTES};
    if cfg.prefix_slots == 0 {
        if cfg.cache_ram_bytes.is_some_and(|b| b > 0) {
            eprintln!("[server] cache-ram: off (--prefix-cache 0: no engine keeps a position to resume a prefill from)");
        }
        return Ok(None);
    }
    let ring = XferRing::planned_bytes(RING_BUFS, RING_BUF_BYTES);
    let first_copies = crate::engine::qwen3::host_tier::first_copies_bytes();
    let mem = crate::hostmem::HostMemory::read();
    let (budget, how) =
        crate::cache_ram::resolve_budget(cfg.cache_ram_bytes, ring + first_copies, &mem)?;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    if budget == 0 {
        eprintln!("[server] cache-ram: {how}");
        return Ok(None);
    }
    eprintln!(
        "[server] cache-ram: {:.2} GiB of host memory for prefixes the card no longer holds ({how}); taken as prefixes are saved, plus {} MiB of pinned transfer buffers while a model is loaded and {} MiB for the first copies at each load",
        gib(budget),
        ring >> 20,
        first_copies >> 20,
    );
    // a budget the operator named stays theirs when a limit stops being readable later
    Ok(Some(Arc::new(
        crate::cache_ram::SharedCache::new(budget, ring, cfg.verbose, true)
            .budget_named(cfg.cache_ram_bytes.is_some()),
    )))
}

/// Starts the Gaudium HTTP/SSE + Web UI server (blocks until terminated).
/// The drafter the configuration gives the served model `id`: `(checkpoint, kind, draft widths)`.
/// The drafter kind is read off the checkpoint directory name: a block drafter (`dflash2`,
/// one width; for Gemma 4 the block and half of it), a model's own per-token drafter (`mtp`, a `-assistant` checkpoint: 4 drafts, alone on one Direct Gemma 4 lane 6 or 3) or a
/// DSpine drafter (`dspine`, an adaptive pair of widths). `--draft-k` sets the DSpine widths.
///
/// A model configured to draft with its own MTP head has no checkpoint (`None`): 4 drafts
/// per launch, 3 in the routed mixture-of-experts form (its measured best widths).
pub(super) fn planned_drafter_of(
    cfg: &ServerConfig,
    id: &str,
) -> Option<(Option<PathBuf>, &'static str, Vec<u64>)> {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let family = own.and_then(|o| o.direct_family);
    if fusion::selected(cfg, id) && !own.is_some_and(|o| o.own_mtp || o.draft_model.is_some()) {
        // Direct batch workers emit K=0 labels. Keep their lane admission
        // and advertised methods independent of the single-lane verifier.
        if family.is_some() && own.and_then(|o| o.parallel).unwrap_or(cfg.parallel) > 1 {
            return None;
        }
        let default = if family == Some(ModelFamily::MuseGlimmer) { 15 } else { 7 };
        let widths = if cfg.draft_k.is_empty() { vec![default] } else { cfg.draft_k.clone() };
        return Some((None, "dfusion", widths));
    }
    let opts = own?;
    if opts.own_mtp {
        let dir = cfg.models.iter().find(|m| m.id == id).map(|m| m.dir.as_path());
        let form = opts.moe_form.unwrap_or(crate::verified::IkMoeForm::IkMoeAuto);
        return Some((None, "mtp", vec![own_mtp_width(dir, form)]));
    }
    let dir = opts.draft_model.as_ref()?;
    match family {
        Some(ModelFamily::MuseGlimmer) => return Some((Some(dir.clone()), "dflash2", vec![15])),
        Some(ModelFamily::Qwen4Moe) => return Some((Some(dir.clone()), "dflash2", vec![7])),
        Some(ModelFamily::Qwen35Dense) if crate::engine::qwen3::spec::dflash2::DFlash2Cfg::names_itself(dir) => {
            return Some((Some(dir.clone()), "dflash2", vec![7]));
        }
        Some(ModelFamily::Qwen35Dense) => {
            let widths = if cfg.draft_k.is_empty() { vec![7, 15] } else { cfg.draft_k.clone() };
            return Some((Some(dir.clone()), "dspine", widths));
        }
        _ => {}
    }
    let name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    // (a DFlash2 drafter's GGUF file is known by its architecture, whatever its name)
    let (kind, draft_k) = if name.contains("dflash") || crate::gguf::dflash2::is_dflash_gguf(dir) {
        let gemma = family == Some(ModelFamily::Gemma4);
        ("dflash2", if gemma { crate::engine::gemma4::spec::dflash::G4DFlash::widths(dir) } else { vec![7] })
    } else if name.ends_with("-assistant") {
        // (lanes that share a step have one width, and so has an assistant beside a block drafter)
        let alone = family == Some(ModelFamily::Gemma4) && opts.parallel.unwrap_or(cfg.parallel) <= 1 && opts.draft_beside.is_none();
        ("mtp", if alone { crate::engine::gemma4::spec::ASSISTANT_ALONE.to_vec() } else { vec![4] })
    } else if !cfg.draft_k.is_empty() {
        ("dspine", cfg.draft_k.clone())
    } else {
        ("dspine", vec![7, 15])
    };
    Some((Some(dir.clone()), kind, draft_k))
}

/// Validates cross-model drafter settings (`--draft-k`, `--draft-fp8`, `--draft-beside`)
/// shared by server startup (`run_server_with`, `run_routed_server_inner`, `measure_first`)
/// and off-card cache builds (`build_cache`).
// TODO(rusty-bends-overhaul): invalid drafter settings are rejected by one shared check
// before any first-load calibration, card open, or recipe build.
pub(super) fn check_startup_drafters(cfg: &ServerConfig) -> Result<(), String> {
    check_draft_k_target(cfg)?;
    check_draft_format(cfg)?;
    check_second_drafter(cfg)?;
    Ok(())
}

/// Check the entire serving configuration even when an offline build
/// selects only a subset of models. MTP and block drafters own their widths.
pub(super) fn check_draft_k_target(cfg: &ServerConfig) -> Result<(), String> {
    // (a DFusion seed left out of this load may be what the widths are for)
    if cfg.draft_k.is_empty()
        || cfg.dfusion.as_ref().is_some_and(|o| o.off.is_some())
        || cfg
            .models
            .iter()
            .any(|m| matches!(planned_drafter_of(cfg, &m.id), Some((_, "dspine" | "dfusion", _))))
    {
        return Ok(());
    }
    Err("--draft-k under --serve requires DSpine or a DFusion seed. Omit it for MTP, DFlash2 or an assistant checkpoint.".into())
}

/// `--draft-beside` reaches only a load that hands over between two drafters.
// TODO(rusty-bends-overhaul): a configured second drafter is one the load of its model reads.
pub(super) fn check_second_drafter(cfg: &ServerConfig) -> Result<(), String> {
    for (id, own) in cfg.per_model.iter().filter(|(_, o)| o.draft_beside.is_some()) {
        if own.direct_family != Some(ModelFamily::Gemma4) || own.draft_model.is_none() || own.parallel.unwrap_or(cfg.parallel) > 1 {
            return Err(format!("--draft-beside {id}: only a Direct Gemma 4 model on one lane, with its first drafter in --draft-model, takes a second one"));
        }
    }
    Ok(())
}

/// `--draft-fp8` reaches only a drafter whose layers load in either format.
// TODO(rusty-bends-overhaul): an accepted drafter format is the format the load reads.
pub(super) fn check_draft_format(cfg: &ServerConfig) -> Result<(), String> {
    cfg.per_model.iter().try_for_each(|(id, _)| check_draft_format_of(cfg, id))
}

/// [`check_draft_format`] of model `only`: where a single model is planned, the families of the others are
/// not settled yet.
pub(super) fn check_draft_format_of(cfg: &ServerConfig, only: &str) -> Result<(), String> {
    for (id, own) in cfg.per_model.iter().filter(|(id, o)| id == only && o.draft_fp8.is_some()) {
        let dir = cfg.models.iter().find(|m| &m.id == id).map(|m| m.dir.as_path());
        let family = own.direct_family;
        let ok = match planned_drafter_of(cfg, id) {
            Some((Some(_), "dflash2", _)) => family.is_some_and(|f| {
                use ModelFamily::{MuseGlimmer, Qwen3, Qwen35Dense, Qwen35Moe};
                matches!(f, MuseGlimmer | Qwen3 | Qwen35Dense | Qwen35Moe)
            }),
            Some((Some(_), "mtp", _)) => family == Some(ModelFamily::Gemma4),
            Some((Some(_), "dspine", _)) => family.is_none(),
            Some((None, "mtp", _)) => dir
                .and_then(|d| ModelText::open(d).and_then(|t| t.spec()).ok())
                .is_some_and(|s| s.family == ModelFamily::Inkling2),
            _ => false,
        };
        if !ok {
            return Err(match (planned_drafter_of(cfg, id), family) {
                (Some((_, "dspine", _)), Some(_)) => format!(
                    "--draft-fp8 {id}: the DSpine drafter of a Direct model takes its format from the model, so it cannot be chosen. Leave the option out"
                ),
                _ => format!(
                    "--draft-fp8 {id}: only the DSpine drafter of a graph model, the Inkling 2 MTP head, the DFlash2 drafter of a Direct Muse Glimmer or Qwen3 model and the assistant of a Direct Gemma 4 model have a choice of format"
                ),
            });
        }
    }
    Ok(())
}

/// The speculative method of a planned drafter ([`planned_drafter_of`]): what a load runs, and
/// what the lane rule judges.
pub(super) fn planned_method(
    kind: &str,
    dir: Option<PathBuf>,
) -> Option<crate::engine::qwen3::spec::SpecMethod> {
    use crate::engine::qwen3::spec::SpecMethod;
    Some(match (kind, dir) {
        ("dfusion", None) => SpecMethod::DFusion,
        ("dflash2", Some(draft_model)) => SpecMethod::DFlash2 { draft_model },
        ("mtp", Some(draft_model)) => SpecMethod::Assistant { draft_model },
        ("mtp", None) => SpecMethod::Mtp {
            tree: None,
            reference: Vec::new(),
            draft_vocab: OWN_MTP_DRAFT_VOCAB,
        },
        (_, Some(draft_model)) => SpecMethod::DSpine { draft_model },
        (_, None) => return None,
    })
}

/// Lanes the configuration serves model `id` with (`--parallel`): its engine and its drafter must
/// have batched steps, else one lane, with the reason.
pub(super) fn served_lanes(cfg: &ServerConfig, id: &str, spec: &ModelSpec) -> (usize, Option<&'static str>) {
    let step_opts = crate::engine::step_opts::StepOpts::from_env();
    served_lanes_with_opts(cfg, id, spec, &step_opts)
}

/// Validate `id`'s card count against its embedding and card-queue constraints.
/// Shared across startup (`run_server_with`, `run_routed_server`) and speculative
/// registration/load admission (`admit_added`, `plan_as_set_with`).
// TODO(rusty-bends-overhaul): startup and registry preflight enforce identical card-count
// and embedding single-card rules before any calibration or card open.
pub(super) fn check_model_cards(
    cfg: &ServerConfig,
    id: &str,
    spec: &ModelSpec,
) -> Result<(bool, u64, crate::model_spec::PoolingType, usize), String> {
    let (is_embedding, embed_batch, pooling) = embed_settings_of(cfg, id, spec)?;
    let cards = cards_of(cfg, id).map_err(|e| format!("model '{id}': {e}"))?;
    if cards > 1 && is_embedding {
        return Err(format!(
            "model '{id}': an embedding model runs on one card, not on the {cards} of --cards"
        ));
    }
    if cfg.card_queue.is_some() && spec.family == ModelFamily::NemoChonk
        && stage_cards_of(cfg, id).map_err(|e| format!("model '{id}': {e}"))? > 1
    {
        return Err(format!("model '{id}': {}", direct::ONE_QUEUE));
    }
    Ok((is_embedding, embed_batch, pooling, cards))
}

/// The cards that each hold the whole of Direct model `id` and serve users of their own
/// (`--cards`, or `GAUDIUM_CARDS` when `--cards` is omitted on a Direct non-NemoChonk model).
/// A family split over its cards is one engine.
// TODO(rusty-bends-overhaul): no model gets more than one card that its route does not load on each,
// and an explicit `--cards` always overrides `GAUDIUM_CARDS`.
pub(super) fn cards_of(cfg: &ServerConfig, id: &str) -> Result<usize, String> {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let family = own.and_then(|o| o.direct_family).or_else(|| direct::family_of(id));
    let explicit = own.and_then(|o| o.cards.as_deref());
    match (explicit, family) {
        (_, Some(ModelFamily::NemoChonk)) => Ok(1),
        (Some(_), None) => Err("--cards needs a Direct model".into()),
        (None, None) => Ok(1),
        #[cfg(target_os = "linux")]
        (explicit, Some(_)) => {
            let env_cards;
            let list = match explicit {
                Some(list) => Some(list),
                None => {
                    env_cards = std::env::var("GAUDIUM_CARDS")
                        .ok()
                        .filter(|s| !s.trim().is_empty());
                    env_cards.as_deref()
                }
            };
            let Some(list) = list else { return Ok(1) };
            let cards = crate::engine::multi_card::seat::served(Some(list))?;
            if cards > 1 && cfg.card_queue.is_some() {
                return Err(direct::ONE_QUEUE.into());
            }
            Ok(cards)
        }
        #[cfg(not(target_os = "linux"))]
        (Some(_), Some(_)) => Err("--cards needs Linux".into()),
        #[cfg(not(target_os = "linux"))]
        (None, Some(_)) => {
            if std::env::var("GAUDIUM_CARDS").ok().is_some_and(|s| !s.trim().is_empty()) {
                return Err("--cards needs Linux".into());
            }
            Ok(1)
        }
    }
}

/// The cards that hold the parts of NemoChonk model `id`, one engine: those of its `--cards`, else those the
/// environment names. ([`cards_of`] counts engines and says 1.)
// TODO(rusty-bends-overhaul): this is the number of cards a load of `id` opens.
pub(super) fn stage_cards_of(cfg: &ServerConfig, id: &str) -> Result<usize, String> {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.cards.as_deref());
    let list = crate::engine::nemochonk::runtime::engine::resolve_cards_list(own)?;
    Ok(crate::engine::nemochonk::cards::pci::parse_pci_list(&list)?.len())
}

/// Resolved anti-thrash switch hold for model `id`.
pub(super) fn switch_hold_of(cfg: &ServerConfig, id: &str) -> Duration {
    let secs = cfg
        .per_model
        .iter()
        .find(|(k, _)| k == id)
        .and_then(|(_, o)| o.switch_hold_secs)
        .unwrap_or(cfg.switch_hold_secs)
        .min(MAX_SWITCH_HOLD_SECS);
    Duration::from_secs(secs)
}

/// Resolved embedding settings for model `id`: `(is_embedding, embed_batch, pooling)`.
pub(super) fn embed_settings_of(
    cfg: &ServerConfig,
    id: &str,
    spec: &ModelSpec,
) -> Result<(bool, u64, crate::model_spec::PoolingType), String> {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let is_embedding = spec.is_embedding || cfg.embeddings;
    let raw_batch = own.and_then(|o| o.embed_batch).unwrap_or(cfg.embed_batch);
    let embed_batch = crate::engine::embed::normalize_embed_batch(raw_batch)?;
    let asked_pooling = own.and_then(|o| o.pooling).or(cfg.pooling);
    if asked_pooling.is_some() && !is_embedding {
        return Err(format!(
            "model '{id}': --pooling requires an embedding model (or --embeddings)"
        ));
    }
    let pooling = asked_pooling.unwrap_or(spec.pooling);
    Ok((is_embedding, embed_batch, pooling))
}

pub(super) fn served_lanes_with_opts(
    cfg: &ServerConfig,
    id: &str,
    spec: &ModelSpec,
    step_opts: &crate::engine::step_opts::StepOpts,
) -> (usize, Option<&'static str>) {
    use crate::verified::{ln_lanes_ok, ln_served_lanes};
    let defaults = ModelRunOptions::default();
    let own = cfg
        .per_model
        .iter()
        .find(|(k, _)| k == id)
        .map_or(&defaults, |(_, o)| o);
    let parallel = own.parallel.unwrap_or(cfg.parallel);
    if embed_settings_of(cfg, id, spec).is_ok_and(|(is_emb, _, _)| is_emb) {
        return (
            parallel.clamp(1, crate::engine::MAX_EMBED_LANES) as usize,
            None,
        );
    }
    let method = planned_drafter_of(cfg, id).and_then(|(dir, kind, _)| planned_method(kind, dir));
    // Inkling 2 MTP does not use DeltaNet verify forms, so bypass `step_opts.gdn_verify`;
    // Gemma 4 uses checkpoint verify.
    let verify = match spec.family {
        ModelFamily::Inkling2 => crate::engine::step_opts::GdnVerify::Replay,
        ModelFamily::Gemma4 => crate::engine::step_opts::GdnVerify::Checkpoint,
        _ => crate::engine::lane_verify(step_opts, parallel),
    };
    let draft_kind = method.as_ref().map(|m| m.lane_kind());
    let drafter = crate::engine::lane_drafter(draft_kind, verify);
    let form = own.moe_form.unwrap_or(crate::verified::IkMoeForm::IkMoeAuto);
    let (step_prefill, verify_check, dump_on, mtp_dump_on) = if spec.family == ModelFamily::Inkling2 {
        (
            crate::engine::inkling2::step_prefill_from_env(),
            crate::engine::inkling2::verify_check_from_env(),
            crate::engine::inkling2::dump_dir_from_env().is_some(),
            crate::engine::inkling2::mtp_dump_dir_from_env().is_some(),
        )
    } else {
        (false, 0, false, false)
    };
    let moe = crate::engine::MoeLanes {
        asked: own.moe_lanes,
        routed: planned_moe_routed(spec, form),
        cached: own.moe_cache_mb > 0,
        cache_batches: crate::engine::moe_pack::tier_batches(
            spec,
            own.moe_cache_tier,
            own.moe_cache_mb,
        ),
        fp8_calibrate: false,
        draft_fp8_calibrate: false,
        step_prefill,
        verify_check,
        dump_on,
        mtp_dump_on,
        draft_kind,
    };
    let mut engine_ok = crate::engine::lanes_supported(spec, moe, drafter);
    if spec.family == ModelFamily::Gemma4 {
        use crate::engine::qwen3::spec::SpecMethod;
        let g4_drafter = match &method {
            None => crate::verified::G4LaneDrafter::G4LdNone,
            Some(SpecMethod::DFlash2 { .. }) => crate::verified::G4LaneDrafter::G4LdDFlash,
            Some(SpecMethod::Assistant { .. }) => crate::verified::G4LaneDrafter::G4LdAssist,
            Some(_) => crate::verified::G4LaneDrafter::G4LdOther,
        };
        let drafter_kind = match &method {
            Some(SpecMethod::DFlash2 { .. }) => Some("dflash2"),
            Some(SpecMethod::Assistant { .. }) => Some("mtp"),
            _ => None,
        };
        // at the context of the lanes asked for: this decides the lanes
        let has_vision = cfg.models.iter().find(|m| m.id == id).is_some_and(|m| {
            let ctx = served_max_ctx_over(cfg, id, &m.dir, ctx_budget::CtxBudget::asked(cfg, id));
            vision_plan_of(cfg, id, &m.dir, ctx).is_some()
        });
        engine_ok = engine_ok
            && (!has_vision || crate::core::vision::drafter_runs_with_vision(drafter_kind, spec.family))
            && crate::verified::g4l_lanes_allowed(false, g4_drafter);
    }
    // (the server never calibrates; the route of a Direct alias refuses more lanes than its engine runs)
    let max_lanes = if own.direct_family.is_some()
        || matches!(
            spec.family,
            ModelFamily::MuseGlimmer
                | ModelFamily::Qwen35Dense
                | ModelFamily::Qwen4Moe
                | ModelFamily::NemoChonk
        )
    {
        crate::engine::MAX_EMBED_LANES
    } else {
        crate::engine::MAX_LANES
    };
    let n = ln_served_lanes(
        parallel,
        max_lanes,
        ln_lanes_ok(engine_ok, drafter, false),
    ) as usize;
    let why = (parallel > 1 && n <= 1).then_some(
        if spec.family == ModelFamily::Inkling2
            && crate::verified::ikl_single_stream_only(
                false,
                false,
                step_prefill,
                verify_check,
                dump_on,
                mtp_dump_on,
            )
        {
            "GAUDIUM_IK_STEP_PREFILL, GAUDIUM_IK_VERIFY_CHECK, GAUDIUM_IK_DUMP, or GAUDIUM_IK_MTP_DUMP requires one lane"
        } else if engine_ok || (spec.family == ModelFamily::Inkling2 && moe.asked) {
        "its drafter has no batched steps yet"
    } else if spec.family == ModelFamily::Qwen4Moe {
        if !moe.asked {
            "parallel lanes disabled by --moe-lanes <id>=off"
        } else if moe.cached {
            "Qwen4-MoE refuses --moe-cache-mb with parallel lanes"
        } else {
            "its drafter has no batched steps yet"
        }
    } else if spec.is_moe() {
        "a mixture-of-experts model takes lanes without --moe-lanes <id>=off, with K=0, \
         its MTP head or a DFlash2 drafter, and without host-spilled expert slots"
    } else {
        "its engine has no batched steps"
    });
    (n, why)
}

/// [`served_lanes`] at registration, saying why a model asked for lanes gets one.
pub(super) fn lanes_of(cfg: &ServerConfig, id: &str, spec: &ModelSpec) -> usize {
    let (n, why) = served_lanes(cfg, id, spec);
    if let Some(why) = why {
        let parallel = cfg
            .per_model
            .iter()
            .find(|(k, _)| k == id)
            .and_then(|(_, o)| o.parallel)
            .unwrap_or(cfg.parallel);
        eprintln!(
            "[server] model '{id}': served with one lane (--parallel {parallel}: {why})",
        );
    }
    n
}

pub(super) fn planned_moe_routed(spec: &ModelSpec, form: crate::verified::IkMoeForm) -> bool {
    let default_routed = matches!(
        spec.family,
        ModelFamily::Inkling2 | ModelFamily::Qwen4Moe | ModelFamily::NemoChonk
    ) || spec.autoround.is_some();
    let dims_ok = match spec.family {
        ModelFamily::Inkling2 => crate::engine::inkling2::inkling2_routed_ok(spec),
        ModelFamily::Qwen4Moe => crate::engine::moe::supported_shape(spec),
        _ => spec.is_moe(),
    };
    crate::verified::ikr_use_routed(default_routed, form, dims_ok)
}

/// Drafts per launch of a model's own MTP drafter (`--draft-model <id>=mtp`): delegates routed vs
/// dense width selection for Inkling 2 to `verified::ikr_mtp_width`.
pub(super) fn own_mtp_width(dir: Option<&Path>, moe_form: crate::verified::IkMoeForm) -> u64 {
    use crate::engine::inkling2::mtp::MtpConfig;
    use crate::verified::{ikr_mtp_width, ikr_use_routed, IkMoeForm};
    let (inkling, nemochonk, dims_ok, block) = dir
        .map(|d| {
            let spec = ModelText::open(d).and_then(|t| t.spec()).ok();
            let is_ik = spec
                .as_ref()
                .is_some_and(|s| s.family == ModelFamily::Inkling2);
            let is_nc = spec
                .as_ref()
                .is_some_and(|s| s.family == ModelFamily::NemoChonk);
            let ok = spec
                .as_ref()
                .is_some_and(crate::engine::inkling2::inkling2_routed_ok);
            let block = if is_ik {
                std::fs::read_to_string(d.join("config.json"))
                    .ok()
                    .and_then(|t| MtpConfig::from_config_json(&t).ok())
                    .map(|c| c.block)
                    .or_else(|| {
                        crate::gguf::looks_like_gguf(d)
                            .then(|| {
                                crate::gguf::Gguf::open(d)
                                    .ok()
                                    .and_then(|g| {
                                        crate::engine::inkling2::mtp::gguf::model_drafter(d, &g)
                                            .ok()
                                    })
                                    .map(|c| c.block)
                            })
                            .flatten()
                    })
                    .unwrap_or(8)
            } else {
                8
            };
            (is_ik, is_nc, ok, block)
        })
        .unwrap_or((false, false, false, 8));
    if nemochonk {
        crate::engine::nemochonk::runtime::drafter::DEFAULT_MTP_DEPTH as u64
    } else if inkling {
        let routed = ikr_use_routed(true, moe_form, dims_ok);
        ikr_mtp_width(routed, block)
    } else if matches!(moe_form, IkMoeForm::IkMoeRouted) {
        3
    } else {
        4
    }
}

/// `--effort-levels`: the model's reasoning-effort levels instead of the ones read from its chat
/// template. A level the template raises on is refused.
pub(super) fn effort_override(
    chat: Option<&mut ChatTemplate>,
    levels: EffortLevels,
) -> Result<(), String> {
    let Some(t) = chat else {
        return match levels.supported() {
            true => Err("the model has no chat template".into()),
            false => Ok(()),
        };
    };
    if let Some(bad) = levels
        .advertised()
        .into_iter()
        .find(|l| !t.effort_renders(l))
    {
        return Err(format!(
            "the model's chat template raises on reasoning_effort '{bad}'"
        ));
    }
    t.effort = levels;
    Ok(())
}

/// The `architecture.input_modalities` of a model list entry: text and documents (a PDF's text
/// layer and text files, read for any model) always, images and videos when the model is served
/// with its vision tower, audio when it is served with its audio encoder.
/// A JSON array of strings.
pub(super) fn jq_list(items: &[String]) -> String {
    format!("[{}]", items.iter().map(|s| jq(s)).collect::<Vec<_>>().join(","))
}

pub(super) fn input_modalities_json(m: &RegisteredModel) -> String {
    let mut out = String::from("[\"text\",\"file\"");
    if let Some(v) = &m.vision {
        out.push_str(",\"image\"");
        if v.spec.video.is_some() {
            out.push_str(",\"video\"");
        }
    }
    if m.audio.is_some() {
        out.push_str(",\"audio\"");
    }
    out.push(']');
    out
}

/// The `chat_template` family name `/props` reports.
pub(super) fn template_family(family: ModelFamily) -> &'static str {
    match family {
        ModelFamily::Qwen3 | ModelFamily::Qwen3Moe => "qwen3",
        ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe => "qwen3.5",
        ModelFamily::Qwen4Moe => "qwen4",
        ModelFamily::Gemma4 | ModelFamily::Gemma4Assistant => "gemma4",
        ModelFamily::Inkling2 => "inkling2",
        ModelFamily::MuseGlimmer => "muse_glimmer",
        ModelFamily::NemoChonk => "nemochonk",
    }
}

/// The context each request of the served model `id` runs at: its slot's share of `--max-ctx`
/// (or the model's own `--model-ctx`, the total of its `--parallel` slots, `ctx_budget`) in whole
/// KV chunks, clamped to the longest context the model offers (with its `--rope-scaling`). An
/// embedding model's context is its input limit and is not split.
pub(super) fn served_max_ctx(cfg: &ServerConfig, id: &str, dir: &Path) -> u64 {
    served_max_ctx_over(cfg, id, dir, ctx_budget::CtxBudget::of(cfg, id))
}

/// The lanes model `id` is served with: the one resolution that admission, the memory plan, the
/// worker start and the advertised context share. A Direct alias gets the lanes asked for (its
/// route refuses a lane count it cannot run, it never falls back); a Synapse model the lanes
/// [`served_lanes`] grants, one when its engine or drafter has no batched steps.
// TODO(rusty-bends-overhaul): 1 <= resolved_lanes <= asked lanes, and == served_lanes(..).0 for
// a Synapse model whose checkpoint reads.
pub(super) fn resolved_lanes(cfg: &ServerConfig, id: &str) -> u64 {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let asked = own.and_then(|o| o.parallel).unwrap_or(cfg.parallel).max(1);
    if asked == 1 || own.is_some_and(|o| o.direct_family.is_some()) {
        return asked;
    }
    let spec = cfg
        .models
        .iter()
        .find(|m| m.id == id)
        .and_then(|m| ModelText::open(&m.dir).and_then(|t| t.spec()).ok());
    // a checkpoint that does not read fails its load with the reason; the split stands until then
    spec.map_or(asked, |s| (served_lanes(cfg, id, &s).0 as u64).clamp(1, asked))
}

/// [`served_max_ctx`] over a given budget.
pub(super) fn served_max_ctx_over(
    cfg: &ServerConfig,
    id: &str,
    dir: &Path,
    budget: ctx_budget::CtxBudget,
) -> u64 {
    if let Ok(mt) = ModelText::open(dir) {
        if let Ok(spec) = mt.spec() {
            if let Ok((true, embed_batch, _)) = embed_settings_of(cfg, id, &spec) {
                let own_ctx = cfg
                    .per_model
                    .iter()
                    .find(|(k, _)| k == id)
                    .and_then(|(_, o)| o.max_ctx);
                let asked = own_ctx.unwrap_or(cfg.max_ctx);
                let cap_pos = mt.max_positions();
                let clamped = cap_pos.map_or(asked, |mp| asked.min(mp));
                return if clamped > embed_batch {
                    let up = crate::verified::align_up(clamped, KV_CHUNK);
                    match cap_pos {
                        Some(mp) if mp >= KV_CHUNK => up.min((mp / KV_CHUNK) * KV_CHUNK),
                        _ => up,
                    }
                } else {
                    clamped.max(crate::engine::embed::MIN_EMBED_BATCH)
                };
            }
        }
    }
    // The configured context is the model's total; each parallel slot gets its share
    // (`ctx_budget`). A budget too small to split is refused at registration.
    let per_slot = budget.per_slot().unwrap_or(KV_CHUNK);
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    crate::engine::clamp_ctx_to_model(
        crate::verified::align_up(per_slot.max(KV_CHUNK), KV_CHUNK),
        dir,
        own.map_or_else(Default::default, |o| o.rope_scaling),
    )
}

/// Whether the engine of a model family runs its checkpoint's image path (the Qwen3.5 / 3.8,
/// Qwen4-MoE, Inkling 2 and Gemma 4 families).
pub(super) fn engine_runs_tower(family: ModelFamily) -> bool {
    matches!(
        family,
        ModelFamily::Qwen35Dense
            | ModelFamily::Qwen35Moe
            | ModelFamily::Qwen4Moe
            | ModelFamily::Inkling2
            | ModelFamily::Gemma4
            | ModelFamily::MuseGlimmer
            | ModelFamily::NemoChonk
    )
}

/// Whether a model family's vision tower supports host-CPU execution (`VisDevice::VisHost`):
/// Qwen4-MoE and Qwen3.5 / 3.8 (all of which share `vision::vit::VisionTower`).
pub(super) fn engine_supports_host_vision(family: ModelFamily) -> bool {
    matches!(
        family,
        ModelFamily::Qwen4Moe
            | ModelFamily::Qwen35Dense
            | ModelFamily::Qwen35Moe
            | ModelFamily::MuseGlimmer
    )
}

/// Resolved `(largest image in patches, image tokens per request, execution device)` for a served
/// model, or `None` for text only.
pub(super) fn vision_plan_of(
    cfg: &ServerConfig,
    id: &str,
    dir: &Path,
    max_ctx: u64,
) -> Option<(u64, u64, crate::verified::VisDevice)> {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let own_patches = own.and_then(|o| o.vision_patches);
    let own_device = own.and_then(|o| o.vision_device);
    if own_patches == Some(0) {
        return None;
    }
    if own_patches.is_none() && own_device.is_none() && !cfg.vision {
        return None;
    }
    // (only the Direct engine embeds images)
    let embeds = ModelText::open(dir).and_then(|mt| mt.spec()).is_ok_and(|spec| embed_settings_of(cfg, id, &spec).is_ok_and(|(on, ..)| on));
    if embeds && own.is_none_or(|o| o.direct_family.is_none()) {
        return None;
    }
    // vision: a checkpoint with a tower, or a GGUF model with a projector file beside it
    let spec = crate::vision::model_with_tower(dir)?;
    if !engine_runs_tower(spec.family) && !(embeds && spec.family == ModelFamily::Qwen3) {
        return None;
    }
    let drafter = planned_drafter_of(cfg, id).map(|(_, kind, _)| kind);
    if !drafter_runs_with_vision(drafter, spec.family) {
        return None;
    }
    let device = match own_device {
        Some(d) => d,
        None if cfg.vision_host && engine_supports_host_vision(spec.family) => {
            crate::verified::VisDevice::VisHost
        }
        None => crate::verified::VisDevice::VisCard,
    };
    let patches = match own_patches {
        Some(p) => p,
        None if device == crate::verified::VisDevice::VisHost => {
            // In host-vision mode without an explicit `:N` cap, do not artificially cap images at
            // the card's 4096-patch HBM default: allow up to the checkpoint's native pixel cap
            // (bounded per request by the verified host-memory budget).
            if let Ok(vs) = VisionSpec::from_model_dir(dir) {
                let p2 = vs.patch.saturating_mul(vs.patch).max(1);
                let ppt = vs.patches_per_token().max(1);
                let native = (vs.max_pixels / p2) / ppt * ppt;
                native.max(cfg.vision_max_patches)
            } else {
                cfg.vision_max_patches
            }
        }
        None => cfg.vision_max_patches,
    };
    if patches == 0 {
        return None;
    }
    let tokens = planned_image_tokens(
        cfg.vision_max_tokens,
        crate::core::budget::advertised_served_ctx(max_ctx),
    );
    (tokens > 0).then_some((patches, tokens, device))
}

/// What requests to the served model `id` may carry as images and videos (`None`: text only).
/// An error is a configuration the tower cannot be loaded with.
pub(super) fn vision_serve_of(
    cfg: &ServerConfig,
    id: &str,
    dir: &Path,
    max_ctx: u64,
) -> Result<Option<VisionServe>, String> {
    let Some((patches, tokens, device)) = vision_plan_of(cfg, id, dir, max_ctx) else {
        return Ok(None);
    };
    if device == crate::verified::VisDevice::VisHost {
        if let Some(ms) = crate::vision::model_with_tower(dir) {
            if !engine_supports_host_vision(ms.family) {
                return Err(format!(
                    "--model-vision {id}=host is supported on Qwen4-MoE, Qwen3.5/3.8 and Muse Glimmer models only"
                ));
            }
        }
    }
    let spec = VisionSpec::from_model_dir(dir)?;
    let ppt = spec.patches_per_token();
    // a model whose tokens are 3 x 3 patches (Gemma 4) plans whole tokens of the patch count
    let patches = if matches!(spec.processor, crate::vision::ImageProcessor::Gemma4 { .. }) {
        crate::verified::g4v_whole_token_patches(patches, ppt)
    } else {
        patches
    };
    if !patches.is_multiple_of(ppt) {
        return Err(format!(
            "the largest image ({patches} patches) must be a multiple of {ppt} patches"
        ));
    }
    let mut serve = VisionServe::new(spec, patches, tokens, MediaLimits::default())?;
    if device == crate::verified::VisDevice::VisHost {
        serve = serve.with_host_budget(cfg.vision_host_mb.saturating_mul(1 << 20));
    }
    Ok(Some(serve))
}

/// The engine configuration the served model `id` is loaded with, and its drafter checkpoint.
/// The widths of `ks` (drafts per launch) a plain DSpine drafter of block `block` (rows: the
/// anchor and its drafts) takes: those with a row for every draft. All of `ks` when none is left
/// or the block is not known here (the load then reports what it refuses).
pub(super) fn widths_within_block(ks: &[u64], block: Option<u64>) -> Vec<u64> {
    let within: Vec<u64> = match block {
        Some(b) => ks
            .iter()
            .copied()
            .filter(|&k| crate::verified::ds_width_in_step(k.saturating_add(1), b, 0))
            .collect(),
        None => Vec::new(),
    };
    if within.is_empty() {
        ks.to_vec()
    } else {
        within
    }
}

/// The widths of a chain drafter with `rows` lookup rows after its block: its own, and one that
/// verifies the rows too.
pub(super) fn widths_with_lookup(mut ks: Vec<u64>, rows: u64) -> Vec<u64> {
    if let (Some(&k), true) = (ks.iter().max(), rows > 0) {
        // (the step that verifies the root, the widest width's drafts and every lookup row)
        ks.push(crate::verified::ds_step_ids(k.saturating_add(1), rows).saturating_sub(1));
    }
    ks
}

/// The server's draft options as model `id` takes them: its own lookup rows
/// (`--draft-lookup <id=L>`) win over the server-wide ones.
// TODO(rusty-bends-overhaul): an own value, 0 included, is never replaced by the server-wide one.
pub(super) fn draft_step_of(cfg: &ServerConfig, id: &str) -> crate::engine::step_opts::StepOpts {
    let mut step = cfg.draft_step.clone();
    let own = cfg.per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.draft_lookup);
    step.draft_lookup = own.or(step.draft_lookup);
    step
}

/// The one place that turns the server's options into an engine configuration: a model load and
/// [`build_cache`] both take it from here, so the recipes one compiles are the recipes the
/// other looks up.
pub(super) fn engine_config_of(
    cfg: &ServerConfig,
    id: &str,
    dir: &Path,
    max_ctx: u64,
) -> (Qwen3Config, Option<PathBuf>) {
    let mut qcfg = Qwen3Config::new(dir.to_path_buf(), cfg.kernels_dir.clone());
    let dir_of_model = dir;
    qcfg.max_ctx = max_ctx;
    qcfg.mixed_bucket_server = serves_several_models(cfg);
    qcfg.probes_file = crate::nic::options::get().probes_for(Some(id));
    qcfg.steer_file = crate::nic::options::get().steer_for(Some(id));
    qcfg.park = crate::prefix_park::config_for(Some(id));
    qcfg.cache_dir = cfg.cache_dir.clone();
    qcfg.no_cache = cfg.no_cache;
    qcfg.verbose = cfg.verbose;
    qcfg.step.profile = cfg.profile.clone();
    qcfg.prefix_slots = cfg.prefix_slots;
    qcfg.prefix_cache_asked = cfg.prefix_cache_asked;
    qcfg.prefix_ram_reservation = cfg.cache_ram_bytes;
    qcfg.ple_tier = cfg
        .per_model
        .iter()
        .find(|(k, _)| k == id)
        .and_then(|(_, opts)| opts.ple_tier)
        .or(cfg.ple_tier);
    let spec = ModelText::open(dir).and_then(|t| t.spec()).ok();
    qcfg.lanes = spec
        .as_ref()
        .map_or(1, |s| served_lanes(cfg, id, s).0 as u64);
    if let Some(s) = &spec {
        if let Ok((is_emb, eb, pool)) = embed_settings_of(cfg, id, s) {
            qcfg.embed_mode = is_emb;
            qcfg.embed_batch = eb;
            if is_emb {
                qcfg.embed_pooling = Some(pool);
            }
        }
    }
    let is_inkling2 = spec
        .as_ref()
        .is_some_and(|s| s.family == ModelFamily::Inkling2);
    let is_qwen4 = spec
        .as_ref()
        .is_some_and(|s| s.family == ModelFamily::Qwen4Moe);
    if let Some((patches, tokens, device)) = vision_plan_of(cfg, id, dir, max_ctx) {
        qcfg.vision_max_patches = patches;
        qcfg.vision_max_tokens = tokens;
        qcfg.vision_device = device;
        qcfg.vision_host_budget_bytes = cfg.vision_host_mb.saturating_mul(1 << 20);
        if device == crate::verified::VisDevice::VisCard {
            // The card tower's buffers are planned for the largest image. Its recipes are compiled
            // at load for that size (so the shared workspace covers them); other image sizes
            // compile on their first use and stay in the recipe cache.
            qcfg.vision_precompile = vec![patches];
            // `--build-cache` also compiles the sizes that usual pictures come to
            if let Ok(Some(serve)) = vision_serve_of(cfg, id, dir, max_ctx) {
                qcfg.vision_cache_sizes = serve.common_patch_counts();
            }
        }
        // audio input (the encoder's soft tokens land in the image path's feature buffer): the
        // registration's rule, so a load plans what the server advertises
        if let Ok(Some(_)) = audio_in::audio_serve_of(dir, cfg.audio_max_tokens, true) {
            qcfg.audio_max_tokens = cfg.audio_max_tokens;
        }
    }
    if let Some(s) = &spec {
        qcfg.kv_dtype = s.kv_dtype;
    }
    if let Some((_, opts)) = cfg.per_model.iter().find(|(k, _)| k == id) {
        qcfg.fp8_act = opts.fp8_act.clone();
        qcfg.fp8_cache = opts.fp8_cache.clone();
        if opts.draft_fp8.is_some() {
            qcfg.step.draft_fp8 = opts.draft_fp8;
        }
        let form = opts.moe_form.unwrap_or(crate::verified::IkMoeForm::IkMoeAuto);
        qcfg.moe_form = form;
        qcfg.moe_routed = spec
            .as_ref()
            .map_or(matches!(form, crate::verified::IkMoeForm::IkMoeRouted), |s| {
                planned_moe_routed(s, form)
            });
        qcfg.moe_cache_mb = opts.moe_cache_mb;
        qcfg.moe_cache_host_mb = opts.moe_cache_host_mb;
        qcfg.moe_cache_tier = opts.moe_cache_tier;
        qcfg.moe_lanes = opts.moe_lanes;
        if let Some(d) = opts.kv_dtype {
            qcfg.kv_dtype = d;
            qcfg.kv_fp8_values = opts.kv_fp8_values;
        } else if opts.kv_fp8_values.is_some() {
            qcfg.kv_fp8_values = opts.kv_fp8_values;
        }
        if let Some(d) = opts.indexer_kv_dtype {
            qcfg.indexer_kv_dtype = Some(d);
        }
        qcfg.kv_scales = opts.kv_scales.clone();
        qcfg.rope_scaling = opts.rope_scaling;
        if let Some(p) = opts.precision {
            qcfg.precision = p;
        }
        if let Some(p) = opts.lm_head {
            qcfg.lm_head = p;
        }
        if let Some(cards) = &opts.cards {
            qcfg.cards = Some(cards.clone());
        }
        if let Some(tr) = opts.nemochonk_transport {
            qcfg.nemochonk_transport = tr;
        }
    }
    let drafter_dir = planned_drafter_of(cfg, id).and_then(|(dir, kind, mut draft_k)| {
        use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};
        let method = planned_method(kind, dir.clone())?;
        // Leave Inkling 2's own MTP default empty so `Inkling2Engine::load` resolves
        // `ikr_mtp_width` identically for both CLI and server.
        if is_inkling2 && matches!(method, SpecMethod::Mtp { .. }) {
            draft_k.clear();
        }
        // and Qwen4-MoE drafters their engine's set of verify widths
        if is_qwen4 && matches!(method, SpecMethod::DFlash2 { .. } | SpecMethod::Mtp { .. }) {
            draft_k.clear();
        }
        let mut draft_k = draft_k;
        let draft_step = draft_step_of(cfg, id);
        if let SpecMethod::DSpine { draft_model } = &method {
            let hybrid = ModelText::open(dir_of_model)
                .and_then(|t| t.spec())
                .is_ok_and(|spec| spec.n_linear_layers() > 0);
            let applied = draft_step.apply_draft_options(&mut qcfg.step, hybrid, qcfg.lanes <= 1);
            // a model that opted out of the server's lookup rows leaves out the widths that
            // only those rows fill
            let opted_out = draft_step.draft_lookup == Some(0) && draft_step.draft_block.is_none();
            if !applied || opted_out {
                // (a width past the checkpoint's block needs the lookup rows or the longer
                // block of the draft options, which this model does not take)
                let block = std::fs::read_to_string(draft_model.join("config.json"))
                    .ok()
                    .and_then(|t| {
                        crate::engine::qwen3::spec::dspine::DSpineCfg::from_json(&t).ok()
                    })
                    .map(|c| c.block);
                draft_k = widths_within_block(&draft_k, block);
            }
        }
        // the other chain drafters take the lookup rows: one wider step beside their own
        let takes_rows = spec
            .as_ref()
            .is_some_and(|s| crate::engine::chain_takes_lookup_rows(s.family));
        let chain = takes_rows
            && match &method {
                SpecMethod::DFlash2 { .. } => true,
                SpecMethod::Mtp { tree, .. } => tree.is_none(),
                _ => false,
            };
        if chain {
            // the drafts before the rows: the widest width, or the checkpoint's whole block
            let block = match &method {
                // (a checkpoint directory or a GGUF drafter, read as the load reads it)
                SpecMethod::DFlash2 { draft_model } => {
                    crate::engine::qwen3::spec::dflash2::DFlash2Cfg::of_drafter(draft_model)
                        .map_or(0, |c| c.block.saturating_sub(1))
                }
                _ => 0,
            };
            let widest = draft_k.iter().copied().max().unwrap_or(1).max(block);
            let rows = draft_step
                .apply_lookup_options(&mut qcfg.step, qcfg.lanes <= 1, widest);
            draft_k = widths_with_lookup(draft_k, rows);
        }
        qcfg.spec = Some(SpecConfig { method, draft_k });
        qcfg.draft_beside = cfg.per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.draft_beside.clone());
        dir
    });
    (qcfg, drafter_dir)
}

/// The start's check of every served model's context (`engine::launch_check`), with the engine
/// configuration a load of the model takes ([`engine_config_of`]): a context the engine's
/// kernels do not reach, or whose smallest device-memory plan is larger than the card's whole
/// user HBM (`card_hbm`, `None` when no card is visible), is refused with the numbers. So is a
/// Direct model whose plan is larger than a load may use. The server starts without the refused
/// models and says why; it does not start when no model is left. A graph model whose configuration
/// cannot be planned here is left to its load, which reports it.
// TODO(rusty-bends-overhaul): the start fails only when every model is refused.
#[cfg(test)]
pub(super) fn launch_checks(cfg: &ServerConfig, card_hbm: Option<u64>, selection: Option<&direct::Comparison>) -> Result<Refusals, String> {
    launch_checks_with(cfg, selection, &|_, _| Ok(card_hbm))
}

/// [`launch_checks`] resolving stated card HBM capacity per text alias (`cap_of`), so disjoint
/// aliases on different cards are checked against their own placement.
// TODO(rusty-bends-overhaul): every text alias is checked against its own resolved card capacity,
// and the start fails only when every model is refused (or a selected card cannot be resolved).
pub(super) fn launch_checks_with(
    cfg: &ServerConfig,
    selection: Option<&direct::Comparison>,
    cap_of: &dyn Fn(&ServerConfig, &str) -> Result<Option<u64>, String>,
) -> Result<Refusals, String> {
    use crate::engine::LaunchCheck;
    let mut refused = Refusals::new();
    // (the engine decides the NIC-core features as the server it starts in does)
    crate::nic::options::set_several_models(serves_several_models(cfg));
    for entry in &cfg.models {
        if entry.dir.join("model_index.json").is_file() {
            continue;
        }
        let card_hbm = cap_of(cfg, &entry.id)
            .map_err(|e| format!("model '{}': {e}", entry.id))?;
        if let Some(direct::Comparison::Aliases(routes)) = selection {
            if let Some(owner) = routes.get(&entry.id) {
                if let Err(why) = owner.check_memory(&entry.id, card_hbm) {
                    refused.insert(entry.id.clone(), why);
                }
                continue;
            }
        }
        let max_ctx = served_max_ctx(cfg, &entry.id, &entry.dir);
        let (qcfg, _) = engine_config_of(cfg, &entry.id, &entry.dir, max_ctx);
        match crate::engine::launch_check(&qcfg, card_hbm) {
            Ok(Some(LaunchCheck::Passed(line))) => {
                eprintln!("[server] model '{}': {line}", entry.id)
            }
            Ok(Some(LaunchCheck::Refused(why))) => {
                refused.insert(entry.id.clone(), format!("model '{}' cannot be served as configured: {why}", entry.id));
            }
            Ok(None) => {}
            Err(e) => eprintln!(
                "[server] model '{}': its context could not be checked at the start ({e}); its load reports it",
                entry.id
            ),
        }
    }
    if refused.len() == cfg.models.len() {
        return Err(refused.into_values().collect::<Vec<_>>().join("\n"));
    }
    for (id, why) in &refused {
        eprintln!("[server] WARNING: model '{id}' is not served, the others are: {why}");
    }
    Ok(refused)
}

/// Models that are not served, by id, and why.
pub(super) type Refusals = std::collections::BTreeMap<String, String>;

/// Whether this server serves several models: the input of the NIC-core feature decision
/// (`nic::options::set_several_models`), set the same way by the server and by its off-card build.
pub(super) fn serves_several_models(cfg: &ServerConfig) -> bool {
    cfg.models.len() > 1
}

// Validate the entire model set before an off-card build or a lazy server start.
// A build filtered to a secondary model still uses the serving configuration.
pub(super) fn check_bucket_targets(cfg: &ServerConfig) -> Result<(), String> {
    if !crate::mme::start::started().is_some_and(|s| s.buckets_requested) {
        return Ok(());
    }
    let ids = bucket_targets(cfg)?;
    eprintln!("[server] --mme-buckets-v2 targets {}", ids.join(", "));
    Ok(())
}

/// Whether a Direct worker process serves `id` (`server/direct/aliases.rs`, `prepare`), never a graph engine.
// TODO(rusty-bends-overhaul): an alias passes the V2 geometry check unchecked only if no graph engine can load it.
pub(super) fn is_direct_alias(cfg: &ServerConfig, id: &str) -> bool {
    cfg.per_model.iter().any(|(own, o)| own == id && o.direct_family.is_some())
}

pub(super) fn bucket_targets(cfg: &ServerConfig) -> Result<Vec<&str>, String> {
    use crate::engine::mme_moe::{bucket_target_allowed, v2_model};
    if cfg.mock_engine.is_some() {
        return Err("--mme-buckets-v2 cannot run on a mock engine".into());
    }
    let mut ids = Vec::new();
    for m in &cfg.models {
        let spec = crate::engine::model_spec(&m.dir).map_err(|e| format!("model '{}': {e}", m.id))?;
        // A Direct worker takes neither this flag nor the graph path's expert windows.
        if !is_direct_alias(cfg, &m.id) && !bucket_target_allowed(&spec, serves_several_models(cfg)) {
            return Err(format!("model '{}': incompatible with --mme-buckets-v2", m.id));
        }
        if v2_model(&spec) {
            ids.push(m.id.as_str());
        }
    }
    if ids.is_empty() {
        return Err("--mme-buckets-v2 requires a served Qwen4-35B-A3B model".into());
    }
    Ok(ids)
}

/// `--serve ... --build-cache`: compiles the off-card set of recipes for the served models
/// into the recipe cache without opening the card or listening. `only`
/// limits it to those model ids. Each model takes the engine configuration a load of it takes
/// ([`engine_config_of`]). A model family without an off-card build is skipped with a note.
pub fn build_cache(cfg: &ServerConfig, only: &[String]) -> Result<(), String> {
    if cfg.models.is_empty() {
        return Err("at least one --model <dir> is required for --serve --build-cache".into());
    }
    if let Some(id) = only
        .iter()
        .find(|o| !cfg.models.iter().any(|m| &m.id == *o))
    {
        return Err(format!(
            "--build-cache-only '{id}': no --model with that id"
        ));
    }
    check_startup_drafters(cfg)?;
    check_bucket_targets(cfg)?;
    let cache = server_recipe_cache(cfg);
    if !cache.is_enabled() && crate::synapse::placement::dir().is_none() {
        return Err("--serve --build-cache requires a recipe cache (--cache-dir or GAUDIUM_RECIPE_CACHE)".into());
    }
    reclaim_recipe_staging(&cache);
    // the off-card build decides the NIC-core features as the server it prepares does: on a
    // server of several models a feature a model cannot take is off for it (and its recipes are
    // those of an engine without it), so it must not fail that model's build. The count is that
    // of the served models, not of the ones `only` picks.
    crate::nic::options::set_several_models(serves_several_models(cfg));
    let mut failed: Vec<String> = Vec::new();
    for entry in cfg
        .models
        .iter()
        .filter(|m| only.is_empty() || only.contains(&m.id))
    {
        let max_ctx = served_max_ctx(cfg, &entry.id, &entry.dir);
        let (qcfg, _) = engine_config_of(cfg, &entry.id, &entry.dir, max_ctx);
        eprintln!(
            "[server] build-cache: model '{}' at context {max_ctx}",
            entry.id
        );
        let family = ModelText::open(&entry.dir)
            .and_then(|t| t.spec())
            .map(|s| s.family)
            .map_err(|e| format!("model description of '{}': {e}", entry.id))?;
        if !crate::engine::has_offcard_build(family) {
            eprintln!(
                "[server] build-cache: model '{}' skipped: no off-card build for family {family:?} (its recipes compile on its first load)",
                entry.id
            );
            continue;
        }
        if let Err(e) = crate::engine::build_cache(&qcfg, &[]) {
            eprintln!("[server] build-cache: model '{}' FAILED: {e}", entry.id);
            failed.push(entry.id.clone());
        }
    }
    if failed.is_empty() {
        Ok(())
    } else {
        Err(format!("build-cache failed for: {}", failed.join(", ")))
    }
}
