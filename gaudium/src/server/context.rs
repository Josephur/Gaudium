//! The context a registered model runs at, changed from the model screen. The largest one is not
//! a number kept here: every size offered passes the checks a server start runs.
use super::*;

/// `cfg` with model `id` at `ctx` positions, in whole KV chunks and within the model's own limit.
// TODO(rusty-bends-overhaul): the stored context is a positive multiple of KV_CHUNK that no
// later step has to clamp to the model's positions.
pub(super) fn with(cfg: &ServerConfig, id: &str, ctx: u64) -> Result<(ServerConfig, u64), String> {
    let dir = &cfg.models.iter().find(|m| m.id == id).ok_or("Unknown model")?.dir;
    let cap = cap_of(cfg, id, offered(cfg, id, dir));
    if !(1..=cap).contains(&ctx) {
        return Err(format!("Choose a context between 1 and {cap} tokens. This model supports no more."));
    }
    let ctx = ctx.checked_next_multiple_of(KV_CHUNK).ok_or("Enter a smaller context length.")?;
    let mut cfg = cfg.clone();
    match cfg.per_model.iter_mut().find(|(k, _)| k == id) {
        Some((_, own)) => own.max_ctx = Some(ctx),
        None => cfg.per_model.push((id.into(), ModelRunOptions { max_ctx: Some(ctx), ..Default::default() })),
    }
    Ok((cfg, ctx))
}

/// The longest context model `id` offers with its own `--rope-scaling` (`engine::offered_ctx`):
/// past its stated positions for a model whose card extends them.
pub(super) fn offered(cfg: &ServerConfig, id: &str, dir: &std::path::Path) -> Option<u64> {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    crate::engine::offered_ctx(dir, own.map_or_else(Default::default, |o| o.rope_scaling))
}

/// The longest context per lane the Direct owner of a `family` model serves.
fn direct_limit(family: ModelFamily) -> u64 {
    match family {
        ModelFamily::Qwen4Moe => crate::engine::qwen4::direct::planner::MAX_CTX,
        ModelFamily::MuseGlimmer => u64::from(crate::engine::muse_glimmer::direct::MAX_CTX),
        ModelFamily::NemoChonk => crate::engine::nemochonk::runtime::engine::NEMOCHONK_MAX_CTX,
        _ => crate::engine::qwen3::DIRECT_REACH,
    }
}

/// The model's own limit (`positions`, from [`offered`]) in whole KV chunks, once for each slot it
/// is served in (the configured context is the total of the slots: `ctx_budget`). A Direct alias
/// is also held to its owner's limit per lane. A model that states none is held to the context
/// the server was started with.
// TODO(rusty-bends-overhaul): the cap is a positive multiple of KV_CHUNK, and a Direct alias's
// cap per slot never exceeds its owner's limit.
pub(super) fn cap_of(cfg: &ServerConfig, id: &str, positions: Option<u64>) -> u64 {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let slots = ctx_budget::CtxBudget::of(cfg, id).slots;
    let direct = own.and_then(|o| o.direct_family).or_else(|| direct::family_of(id)).map(direct_limit);
    let per_slot = match (positions, direct) {
        (Some(n), Some(d)) => Some(n.min(d)),
        (n, d) => n.or(d),
    };
    match per_slot {
        Some(n) => model_cap(n).saturating_mul(slots),
        None => model_cap(cfg.max_ctx.max(own.and_then(|o| o.max_ctx).unwrap_or(0)).next_multiple_of(KV_CHUNK)),
    }
}

fn model_cap(positions: u64) -> u64 {
    (positions / KV_CHUNK).max(1) * KV_CHUNK
}

/// The memory of the card a load of `cfg` gets. The mock engine has one of the usual size, and so have
/// host tests, whatever cards their machine has.
pub(super) fn capacity(cfg: &ServerConfig) -> Result<Option<u64>, String> {
    if cfg!(test) || cfg.mock_engine.is_some() {
        return Ok(Some(crate::engine::direct_hbm::TEST_CARD_BYTES));
    }
    match crate::media::probe::card_hbm() {
        Ok(v) => Ok(v),
        Err(single_err) => {
            // Multi-card NemoChonk servers open one isolated worker per PCI address rather than
            // opening a card in the coordinator process. Probe the minimum HBM across the
            // explicitly configured PCI cards (or IG_PCI for a NemoChonk alias).
            if let Some(hbm) = multi_card_pci_hbm(cfg) {
                Ok(Some(hbm))
            } else {
                Err(single_err)
            }
        }
    }
}

fn multi_card_pci_hbm(cfg: &ServerConfig) -> Option<u64> {
    let explicit = cfg
        .per_model
        .iter()
        .find_map(|(_, o)| o.cards.as_deref())
        .map(str::to_owned);
    let list = explicit.or_else(|| {
        let has_nc = cfg.models.iter().any(|m| {
            crate::engine::nemochonk::spec::NemoChonkSpec::from_dir(&m.dir).is_ok()
        });
        if has_nc {
            crate::engine::nemochonk::runtime::engine::resolve_cards_list(None).ok()
        } else {
            None
        }
    })?;
    let parsed = crate::engine::nemochonk::cards::pci::parse_pci_list(&list).ok()?;
    let resolved = crate::engine::nemochonk::cards::pci::resolve_pci_cards(&parsed).ok()?;
    let mut min_dram = u64::MAX;
    for info in resolved {
        let dram = info.probe_hw().map(|p| p.dram_size_bytes).filter(|&b| b > 0)?;
        min_dram = min_dram.min(dram);
    }
    (min_dram < u64::MAX).then_some(min_dram)
}

/// Runs the checks of a server start for model `id` as `cfg` has it. Gives why the model would be served
/// without the images it has by default, if so.
pub(super) fn check(cfg: &ServerConfig, id: &str) -> Result<Option<String>, String> {
    check_with(cfg, id, capacity(cfg))
}

/// [`check`] with a pre-probed card HBM result so wrong options are reported before an
/// ambiguous multi-card control-node error, while valid options still fail closed on it.
pub(super) fn check_with(
    cfg: &ServerConfig,
    id: &str,
    cap: Result<Option<u64>, String>,
) -> Result<Option<String>, String> {
    let checked = check_on(cfg, id, cap.clone().ok().flatten())?;
    // (a wrong option is told first: it needs no card)
    cap?;
    Ok(checked.images_left_out)
}

/// Refuses a change that leaves the widths of `--draft-k` without a drafter. `cfg` is the whole configuration of the
/// next start: one that is still put together may pass through states without such a drafter.
// TODO(rusty-bends-overhaul): a change that the start would refuse for `--draft-k` is refused before the restart.
pub(super) fn check_draft_k(cfg: &ServerConfig) -> Result<(), String> {
    let mut cfg = cfg.clone();
    // (the start knows the families by then, and with them the kind of a drafter; `off` names none)
    for (id, own) in &mut cfg.per_model {
        own.draft_model.take_if(|d| d.as_os_str() == "off");
        own.direct_family = own.direct_family.or_else(|| direct::family_of(id));
    }
    check_draft_k_target(&cfg)
        .map_err(|_| "The server was started with --draft-k, and no other model drafts with it. Keep this model's drafter, or start the server without --draft-k.".into())
}

/// What a passed check knows of the load.
struct Checked {
    /// The device memory of the load was planned in full. A graph engine plans it only while it loads,
    /// so there a passed check does not promise that the size fits.
    planned: bool,
    images_left_out: Option<String>,
}

fn check_on(cfg: &ServerConfig, id: &str, hbm: Option<u64>) -> Result<Checked, String> {
    crate::nic::options::planned_apart(|| {
        let mut cfg = cfg.clone();
        let dir = cfg.models.iter().find(|m| m.id == id).ok_or("Unknown model")?.dir.clone();
        crate::nic::options::set_several_models(serves_several_models(&cfg));
        let direct = direct::admit(&mut cfg, id, hbm).transpose()?.is_some();
        if let Ok(spec) = ModelText::open(&dir).and_then(|t| t.spec()) {
            if !embed_settings_of(&cfg, id, &spec).is_ok_and(|(emb, _, _)| emb) {
                ctx_budget::CtxBudget::of(&cfg, id).per_slot()?;
            }
        }
        let ctx = served_max_ctx(&cfg, id, &dir);
        vision_serve_of(&cfg, id, &dir, ctx)?;
        if direct || cfg.mock_engine.is_some() {
            let images_left_out = cfg.per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.images_left_out.clone());
            return Ok(Checked { planned: direct, images_left_out });
        }
        let (engine, _) = engine_config_of(&cfg, id, &dir, ctx);
        match crate::engine::launch_check(&engine, hbm) {
            Ok(Some(crate::engine::LaunchCheck::Refused(why))) => Err(why),
            // a plan that cannot be made here is reported by the load, as at a start
            _ => Ok(Checked { planned: false, images_left_out: None }),
        }
    })
}

/// The contexts a model offers, and what is known about them before a load.
#[derive(Debug, PartialEq)]
struct Limits {
    /// Ascending sizes for the slider, up to the model's own limit. All can be asked for.
    stops: Vec<u64>,
    /// The largest size that passed the checks (0: none did).
    fits: u64,
    /// Why the next larger size is refused.
    reason: Option<String>,
}

/// Sizes tried at once between the largest one admitted and the next one refused.
const TRIES: u64 = 7;

/// Offers the powers of two and `cap`, and finds the largest admitted size to one KV chunk.
// TODO(rusty-bends-overhaul): `cap` is always offered, and `fits` was admitted.
fn limits(cap: u64, admit: impl Fn(u64) -> Result<(), String> + Sync) -> Limits {
    let mut stops: Vec<u64> =
        std::iter::successors(Some(KV_CHUNK), |n| n.checked_mul(2)).take_while(|&n| n < cap).collect();
    stops.push(cap);
    let (mut fits, mut refused) = (0, None);
    for &n in stops.iter().rev() {
        match admit(n) {
            Ok(()) => {
                fits = n;
                break;
            }
            Err(e) => refused = Some((n, e)),
        }
    }
    if let Some((next, why)) = refused.as_mut() {
        // TODO(rusty-bends-overhaul): every round leaves `fits` admitted and `next` refused, both
        // whole chunks, and closer together.
        while *next - fits > KV_CHUNK {
            let chunks = (*next - fits) / KV_CHUNK;
            let tries = TRIES.min(chunks - 1);
            let sizes = (1..=tries).map(|i| fits + chunks * i / (tries + 1) * KV_CHUNK);
            let answers: Vec<_> = std::thread::scope(|scope| {
                let asked: Vec<_> = sizes.map(|n| (n, scope.spawn({ let admit = &admit; move || admit(n) }))).collect();
                asked.into_iter().map(|(n, t)| (n, t.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))).collect()
            });
            for (n, answer) in answers {
                match answer {
                    Ok(()) => fits = n,
                    Err(e) => {
                        (*next, *why) = (n, e);
                        break;
                    }
                }
            }
        }
    }
    Limits { stops, fits, reason: refused.map(|r| r.1) }
}

/// What the model screen needs to offer contexts for model `id`.
pub(super) fn describe(state: &AppState, base: &ServerConfig, id: &str) -> Result<String, String> {
    let idx = state.model_named(id).ok_or("Unknown model")?;
    let m = &state.models[idx];
    let hbm = capacity(base)?;
    let cap = cap_of(base, &m.id, offered(base, &m.id, &m.dir));
    let planned = AtomicBool::new(true);
    // (what each size it tries would leave out is no news: no load has that size)
    let tried = |n| crate::engine::quietly(|| {
        let (cfg, _) = with(base, &m.id, n)?;
        check_on(&cfg, &m.id, hbm)
    });
    let l = limits(cap, |n| tried(n).map(|c| {
        planned.fetch_and(c.planned, Ordering::Relaxed);
    }));
    // where the largest size leaves no room for images, the largest one that does
    let text = |n| tried(n).and_then(|c| c.images_left_out.map_or(Ok(()), Err));
    let images = (l.fits > 0 && text(l.fits).is_err()).then(|| limits(l.fits, text));
    Ok(format!(
        r#"{{"id":{},"step":{KV_CHUNK},"model":{cap},"stops":[{}],"fits":{},"planned":{},"reason":{},"images":{},"images_reason":{}}}"#,
        jq(&m.id),
        l.stops.iter().map(u64::to_string).collect::<Vec<_>>().join(","),
        l.fits,
        planned.load(Ordering::Relaxed) && hbm.is_some(),
        l.reason.as_deref().map_or("null".into(), jq),
        images.as_ref().map_or("null".into(), |i| i.fits.to_string()),
        images.as_ref().and_then(|i| i.reason.as_deref()).map_or("null".into(), jq),
    ))
}

#[test]
fn every_size_up_to_the_models_own_limit_is_offered() {
    let k = KV_CHUNK;
    let under = |top: u64| move |n: u64| if n <= top { Ok(()) } else { Err(format!("{n} needs memory")) };
    let all = limits(10 * k, under(u64::MAX));
    assert_eq!(all, Limits { stops: vec![k, 2 * k, 4 * k, 8 * k, 10 * k], fits: 10 * k, reason: None });
    let some = limits(256 * k, under(41 * k + 5));
    assert_eq!((some.stops.last(), some.fits), (Some(&(256 * k)), 41 * k), "the model's limit stays on offer");
    assert_eq!(some.reason, Some(format!("{} needs memory", 42 * k)), "the reason is the next chunk's own");
    for top in 0..=70 {
        assert_eq!(limits(64 * k, under(top * k)).fits, top.min(64) * k);
    }
    let none = limits(4 * k, |_| Err("no".into()));
    assert_eq!(none, Limits { stops: vec![k, 2 * k, 4 * k], fits: 0, reason: Some("no".into()) });
    assert_eq!(limits(k, under(k)), Limits { stops: vec![k], fits: k, reason: None });
    assert_eq!([100, 3 * k + 1].map(model_cap), [k, 3 * k]);
}

