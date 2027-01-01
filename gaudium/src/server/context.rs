//! The context a registered model runs at, changed from the model screen. The largest one is not
//! a number kept here: every size offered passes the checks a server start runs.
use super::*;

/// `cfg` with model `id` at `ctx` positions, in whole KV chunks and within the model's own limit.
// TODO(proof #1217): the stored context is a positive multiple of KV_CHUNK that no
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
// TODO(proof #1217): the cap is a positive multiple of KV_CHUNK, and a Direct alias's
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

/// The PCI card list for alias `id` alone (plus whether `id` is NemoChonk), if it selects cards
/// explicitly (`--cards`) or via environment (`GAUDIUM_CARDS`, plus `IG_PCI` for NemoChonk).
/// Never inspects any other alias.
fn cards_list_for(cfg: &ServerConfig, id: &str) -> Result<(Option<String>, bool), String> {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
    let entry = cfg.models.iter().find(|m| m.id == id);
    let is_nemochonk = own.and_then(|o| o.direct_family) == Some(ModelFamily::NemoChonk)
        || direct::family_of(id) == Some(ModelFamily::NemoChonk)
        || entry.is_some_and(|m| crate::engine::nemochonk::spec::NemoChonkSpec::from_dir(&m.dir).is_ok());
    if let Some(explicit) = own.and_then(|o| o.cards.as_deref()) {
        if is_nemochonk && !explicit.trim().is_empty() {
            return Ok((Some(explicit.split_whitespace().collect::<Vec<_>>().join(",")), true));
        }
        return Ok((Some(explicit.to_owned()), is_nemochonk));
    }
    if is_nemochonk {
        return crate::engine::nemochonk::runtime::engine::resolve_cards_list(None).map(|l| (Some(l), true));
    }
    Ok((std::env::var("GAUDIUM_CARDS").ok().filter(|s| !s.trim().is_empty()), false))
}

/// Whether the cards alias `id` names, if any, are PCI addresses at all. (Whether they are there is for
/// [`capacity_for`].)
pub(super) fn cards_well_formed(cfg: &ServerConfig, id: &str) -> bool {
    cards_list_for(cfg, id).is_ok_and(|(list, _)| {
        list.is_none_or(|l| crate::engine::multi_card::pci::parse_pci_list(&l).is_ok())
    })
}

/// The stated user HBM (bytes) of the card(s) alias `id` in `cfg` gets. Uses only `id`'s own
/// placement (never another alias's `--cards` list), takes the minimum when `id` spans cards,
/// validates launcher substitutions (`{module}`) for every selected card of seat-launched families,
/// and refuses any missing, unknown, duplicate, or unreadable selected card before device open.
/// A machine without a readable default card is such an error too ([`default_capacity`]).
// TODO(proof #1217): capacity resolution for `id` depends only on `id`'s own placement.
pub(super) fn capacity_for(cfg: &ServerConfig, id: &str) -> Result<Option<u64>, String> {
    if cfg.mock_engine.is_some() {
        return Ok(Some(crate::engine::direct_hbm::TEST_CARD_BYTES));
    }
    let (list, is_nemochonk) = cards_list_for(cfg, id)?;
    match list.as_deref() {
        Some(cards) => {
            let (resolved, dram) = crate::engine::direct_hbm::pci_placement_for(cards)?;
            if !is_nemochonk {
                #[cfg(target_os = "linux")]
                crate::engine::multi_card::seat::check_launch_for(
                    std::env::var(crate::engine::multi_card::seat::LAUNCH).ok().as_deref(),
                    &resolved,
                )?;
                #[cfg(not(target_os = "linux"))]
                let _ = resolved;
            }
            Ok(Some(dram))
        }
        None => default_capacity(cfg),
    }
}

/// The stated user HBM (bytes) of this process's default card. A server never goes on without it: `None`
/// stands for a plan without a size, which only offline planning makes.
// TODO(proof #1217): every live check of a load (start, restore, registration, change of context or
// formats, model screen) gets the size of a card that is there or an error, never a skipped HBM check.
pub(super) fn default_capacity(cfg: &ServerConfig) -> Result<Option<u64>, String> {
    if cfg.mock_engine.is_some() {
        return Ok(Some(crate::engine::direct_hbm::TEST_CARD_BYTES));
    }
    use crate::engine::direct_hbm::{card_dram_for, Placement, NO_CARD};
    card_dram_for(Placement::Default)?.map(Some).ok_or_else(|| NO_CARD.into())
}

/// Runs the checks of a server start for model `id` as `cfg` has it. Gives why the model would be served
/// without the images it has by default, if so.
pub(super) fn check(cfg: &ServerConfig, id: &str) -> Result<Option<String>, String> {
    check_with(cfg, id, capacity_for(cfg, id))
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
// TODO(proof #1217): a change that the start would refuse for `--draft-k` is refused before the restart.
pub(super) fn check_draft_k(cfg: &ServerConfig) -> Result<(), String> {
    let mut cfg = cfg.clone();
    // (the start knows the families by then, and with them the kind of a drafter; `off` names none)
    for (id, own) in &mut cfg.per_model {
        own.draft_model.take_if(|d| d.as_os_str() == "off");
        own.direct_family = own.direct_family.or_else(|| direct::family_of(id));
    }
    check_draft_k_target(&cfg)
        .map_err(|_| "The server was started with --draft-k, and no other model drafts with it. Keep this model's drafter, or start the server without --draft-k.")?;
    // TODO(proof #1217): a change that the start would refuse for `--draft-tokens` is refused before the restart.
    super::draft_tokens::check_start(&cfg)
}

/// What a passed check knows of the load.
struct Checked {
    /// The device memory of the load was planned in full, which the Direct owner of an alias does.
    /// Without one a passed check does not promise that the size fits.
    planned: bool,
    images_left_out: Option<String>,
}

fn check_on(cfg: &ServerConfig, id: &str, hbm: Option<u64>) -> Result<Checked, String> {
    crate::nic::options::planned_apart(|| {
        let mut cfg = cfg.clone();
        let dir = cfg.models.iter().find(|m| m.id == id).ok_or("Unknown model")?.dir.clone();
        crate::nic::options::set_several_models(serves_several_models(&cfg));
        let plan = direct::plan(&mut cfg, id, hbm).transpose().map_err(direct::Refusal::text)?;
        let direct = plan.is_some();
        if cfg.mock_engine.is_none()
            || ModelText::open(&dir)
                .and_then(|t| t.spec())
                .ok()
                .is_none_or(|spec| !embed_settings_of(&cfg, id, &spec).is_ok_and(|(emb, _, _)| emb))
        {
            ctx_budget::CtxBudget::of(&cfg, id).per_slot()?;
        }
        let ctx = served_max_ctx(&cfg, id, &dir);
        vision_serve_of(&cfg, id, &dir, ctx)?;
        room::has_its_images(&cfg, id, &dir, ctx)?;
        room::has_its_kept(&cfg, id, plan.as_ref().map(|p| p.kept))?;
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
pub(super) struct Limits {
    /// Ascending sizes for the slider, up to the model's own limit. All can be asked for.
    stops: Vec<u64>,
    /// The largest size that passed the checks (0: none did).
    pub(super) fits: u64,
    /// Why the next larger size is refused.
    pub(super) reason: Option<String>,
}

/// Sizes tried at once between the largest one admitted and the next one refused.
const TRIES: u64 = 7;

/// Offers the powers of two and `cap`, and finds the largest admitted size to one KV chunk.
// TODO(proof #1217): `cap` is always offered, and `fits` was admitted.
pub(super) fn limits(cap: u64, admit: impl Fn(u64) -> Result<(), String> + Sync) -> Limits {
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
        // TODO(proof #1217): every round leaves `fits` admitted and `next` refused, both
        // whole chunks, and closer together.
        while *next - fits > KV_CHUNK {
            let chunks = (*next - fits) / KV_CHUNK;
            let tries = TRIES.min(chunks - 1);
            let sizes = (1..=tries).map(|i| fits + chunks * i / (tries + 1) * KV_CHUNK);
            let answers: Vec<_> = std::thread::scope(|scope| {
                let asked: Vec<_> = sizes.map(|n| (n, scope.spawn({ let admit = &admit; move || admit(n) }))).collect();
                asked.into_iter().map(|(n, t)| (n, crate::joined(t.join()))).collect()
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
    let hbm = capacity_for(base, &m.id)?;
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

#[cfg(test)]
mod capacity_tests {
    use super::*;
    use crate::engine::direct_hbm::{with_test_probes, TestFixture, SCAL_OVERHEAD, TEST_CARD_BYTES};
    use std::path::PathBuf;

    fn server_cfg(entries: &[(&str, Option<&str>)]) -> ServerConfig {
        let mut cfg = crate::server::http_tests::embed_http_tests::build_embed_harness(
            &[("seed", true, Some("last"))],
            4096,
            64,
            1,
            Vec::new(),
            None,
        )
        .server_config();
        cfg.mock_engine = None;
        cfg.models.clear();
        cfg.per_model.clear();
        for &(id, cards) in entries {
            cfg.models.push(ModelSpecEntry {
                id: id.into(),
                dir: PathBuf::from(format!("/nonexistent/{id}")),
            });
            cfg.per_model.push((
                id.into(),
                ModelRunOptions {
                    cards: cards.map(str::to_owned),
                    ..Default::default()
                },
            ));
        }
        cfg
    }

    /// Two disjoint aliases resolve their own cards independently; an unplaced alias never
    /// borrows another alias's PCI list; unequal spanning cards take the minimum; missing devices
    /// and missing control nodes fail closed; and the existing single-card route keeps working.
    #[test]
    fn per_alias_capacity_isolates_disjoint_aliases_and_rejects_missing_devices() {
        const G: u64 = 1 << 30;
        let card96 = TEST_CARD_BYTES;
        let card48 = 48 * G;
        let ambiguous = "this machine has 8 cards: name the control node in GAUDIUM_CARD_CONTROL";

        let multi = TestFixture::from_cards(
            &[
                ("01:00.0", 0, Some(card96)),
                ("02:00.0", 1, Some(card48)),
                ("03:00.0", 2, None),
            ],
            Err(ambiguous.into()),
        );
        with_test_probes(multi, || {
            let cfg = server_cfg(&[
                ("big", Some("01:00.0")),
                ("small", Some("02:00.0")),
                ("span", Some("01:00.0,02:00.0")),
                ("unplaced", None),
                ("missing", Some("09:00.0")),
                ("dead", Some("03:00.0")),
            ]);
            assert_eq!(capacity_for(&cfg, "big"), Ok(Some(card96)));
            assert_eq!(capacity_for(&cfg, "small"), Ok(Some(card48)));
            assert_eq!(capacity_for(&cfg, "span"), Ok(Some(card48)));
            assert!(capacity_for(&cfg, "unplaced").unwrap_err().contains(ambiguous));
            let p_miss = crate::engine::multi_card::pci::PciAddr::parse("09:00.0").unwrap().canonical();
            let p_dead = crate::engine::multi_card::pci::PciAddr::parse("03:00.0").unwrap().canonical();
            let miss = capacity_for(&cfg, "missing").unwrap_err();
            assert!(miss.contains(&p_miss) && miss.contains("not found"), "{miss}");
            let dead = capacity_for(&cfg, "dead").unwrap_err();
            assert!(dead.contains(&p_dead) && dead.contains("HBM size unknown"), "{dead}");

            // `launch_checks_with` evaluates each alias against its own card: a 60 GiB route
            // fits `big` (96 GiB) and is refused ONLY for `small` (48 GiB).
            let disjoint = server_cfg(&[("big", Some("01:00.0")), ("small", Some("02:00.0"))]);
            let need = 60 * G;
            let routes = direct::Comparison::Aliases(std::collections::BTreeMap::from([
                ("big".into(), direct::Route::Qwen4 { h6: "h6".into(), profile: None, bytes: need }),
                ("small".into(), direct::Route::Qwen4 { h6: "h6".into(), profile: None, bytes: need }),
            ]));
            let refused = launch_checks_with(&disjoint, Some(&routes), &capacity_for).unwrap();
            assert_eq!(refused.keys().collect::<Vec<_>>(), vec!["small"]);
            assert!(!refused.contains_key("big"));

            // A missing card on one alias fails closed before any device open and names the alias.
            let broken = server_cfg(&[("big", Some("01:00.0")), ("missing", Some("09:00.0"))]);
            let broken_routes = direct::Comparison::Aliases(std::collections::BTreeMap::from([
                ("big".into(), direct::Route::Qwen4 { h6: "h6".into(), profile: None, bytes: 1 }),
                ("missing".into(), direct::Route::Qwen4 { h6: "h6".into(), profile: None, bytes: 1 }),
            ]));
            let err = launch_checks_with(&broken, Some(&broken_routes), &capacity_for).unwrap_err();
            assert!(
                err.contains("missing") && err.contains(&p_miss) && err.contains("not found"),
                "expected alias name and missing PCI error, got: {err}"
            );
        });

        // Existing single-card route (no --cards): resolves the host's single card cleanly,
        // reflects driver-reordered sizes on the same control node, and refuses an explicit
        // missing --cards instead of borrowing the default card.
        let single = TestFixture::from_cards(
            &[("01:00.0", 0, Some(64 * G + SCAL_OVERHEAD))],
            Ok(Some(PathBuf::from("/dev/accel/accel_controlD0"))),
        );
        with_test_probes(single, || {
            let p_miss = crate::engine::multi_card::pci::PciAddr::parse("09:00.0").unwrap().canonical();
            let cfg = server_cfg(&[("plain", None), ("missing", Some("09:00.0"))]);
            assert_eq!(capacity_for(&cfg, "plain"), Ok(Some(64 * G + SCAL_OVERHEAD)));
            assert!(capacity_for(&cfg, "missing").unwrap_err().contains(&p_miss));
        });
        let reordered = TestFixture::from_cards(
            &[("02:00.0", 0, Some(card48))],
            Ok(Some(PathBuf::from("/dev/accel/accel_controlD0"))),
        );
        with_test_probes(reordered, || {
            let cfg = server_cfg(&[("plain", None)]);
            assert_eq!(capacity_for(&cfg, "plain"), Ok(Some(card48)));
        });

        // Missing default control node fails closed before any device open.
        let missing_ctrl = TestFixture::from_cards(
            &[],
            Ok(Some(PathBuf::from("/dev/accel/accel_controlD99"))),
        );
        with_test_probes(missing_ctrl, || {
            let cfg = server_cfg(&[("plain", None)]);
            let err = capacity_for(&cfg, "plain").unwrap_err();
            assert!(err.contains("accel_controlD99") && err.contains("did not answer"), "{err}");
        });
    }
}

