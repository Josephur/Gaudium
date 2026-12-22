//! The context a registered model runs at, changed from the model screen. The largest one is not
//! a number kept here: every size offered passes the checks a server start runs.
use super::*;

/// `cfg` with model `id` at `ctx` positions, in whole KV chunks and within the model's own limit.
// TODO(rusty-bends-overhaul): the stored context is a positive multiple of KV_CHUNK that no
// later step has to clamp to the model's positions.
pub(super) fn with(cfg: &ServerConfig, id: &str, ctx: u64) -> Result<(ServerConfig, u64), String> {
    let dir = &cfg.models.iter().find(|m| m.id == id).ok_or("Unknown model")?.dir;
    let cap = cap_of(cfg, id, ModelText::open(dir)?.max_positions());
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

/// The model's own limit in whole KV chunks, once for each slot it is served in (the configured
/// context is the total of the slots: `ctx_budget`). A model that states none is held to the context the
/// server was started with.
fn cap_of(cfg: &ServerConfig, id: &str, positions: Option<u64>) -> u64 {
    let own = cfg.per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.max_ctx);
    let slots = ctx_budget::CtxBudget::of(cfg, id).slots;
    let positions = lane_positions(positions, direct::reach(id));
    match positions {
        Some(n) => model_cap(n).saturating_mul(slots),
        None => model_cap(cfg.max_ctx.max(own.unwrap_or(0)).next_multiple_of(KV_CHUNK)),
    }
}

/// The positions a lane offers: the model's own, and no more than its Direct owner reaches.
// TODO(rusty-bends-overhaul): no size past a Direct owner's reach is offered for its lanes.
fn lane_positions(own: Option<u64>, reach: Option<u64>) -> Option<u64> {
    own.map(|n| reach.map_or(n, |r| n.min(r)))
}

fn model_cap(positions: u64) -> u64 {
    (positions / KV_CHUNK).max(1) * KV_CHUNK
}

fn card_hbm() -> Option<u64> {
    crate::media::probe::probe_hw_media().map(|p| p.dram_size_bytes).filter(|&n| n > 0)
}

/// Runs the checks of a server start for model `id` as `cfg` has it.
pub(super) fn check(cfg: &ServerConfig, id: &str) -> Result<(), String> {
    check_on(cfg, id, card_hbm()).map(|_| ())
}

/// `true` when the device memory of the load was planned in full. A graph engine plans it only
/// while it loads, so there a passed check does not promise that the size fits.
fn check_on(cfg: &ServerConfig, id: &str, hbm: Option<u64>) -> Result<bool, String> {
    let mut cfg = cfg.clone();
    let dir = cfg.models.iter().find(|m| m.id == id).ok_or("Unknown model")?.dir.clone();
    crate::nic::options::set_several_models(serves_several_models(&cfg));
    let direct = direct::admit(&mut cfg, id, hbm).transpose()?.is_some();
    let ctx = served_max_ctx(&cfg, id, &dir);
    vision_serve_of(&cfg, id, &dir, ctx)?;
    if direct || cfg.mock_engine.is_some() {
        return Ok(direct);
    }
    let (engine, _) = engine_config_of(&cfg, id, &dir, ctx);
    match crate::engine::launch_check(&engine, hbm) {
        Ok(Some(crate::engine::LaunchCheck::Refused(why))) => Err(why),
        // a plan that cannot be made here is reported by the load, as at a start
        _ => Ok(false),
    }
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

/// Offers the powers of two and `cap`, and finds the largest admitted size to one KV chunk.
// TODO(rusty-bends-overhaul): `cap` is always offered, and `fits` was admitted.
fn limits(cap: u64, admit: impl Fn(u64) -> Result<(), String>) -> Limits {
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
        while *next - fits > KV_CHUNK {
            let mid = fits + (*next - fits) / 2 / KV_CHUNK * KV_CHUNK;
            match admit(mid) {
                Ok(()) => fits = mid,
                Err(e) => (*next, *why) = (mid, e),
            }
        }
    }
    Limits { stops, fits, reason: refused.map(|r| r.1) }
}

/// What the model screen needs to offer contexts for model `id`.
pub(super) fn describe(state: &AppState, base: &ServerConfig, id: &str) -> Result<String, String> {
    let idx = state.model_named(id).ok_or("Unknown model")?;
    let m = &state.models[idx];
    let hbm = card_hbm();
    let cap = cap_of(base, &m.id, m.n_ctx_train);
    let planned = std::cell::Cell::new(true);
    let l = limits(cap, |n| {
        let (cfg, _) = with(base, &m.id, n)?;
        check_on(&cfg, &m.id, hbm).map(|full| planned.set(planned.get() && full))
    });
    Ok(format!(
        r#"{{"id":{},"step":{KV_CHUNK},"model":{cap},"stops":[{}],"fits":{},"planned":{},"reason":{}}}"#,
        jq(&m.id),
        l.stops.iter().map(u64::to_string).collect::<Vec<_>>().join(","),
        l.fits,
        planned.get() && hbm.is_some(),
        l.reason.as_deref().map_or("null".into(), jq)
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
    let none = limits(4 * k, |_| Err("no".into()));
    assert_eq!(none, Limits { stops: vec![k, 2 * k, 4 * k], fits: 0, reason: Some("no".into()) });
    assert_eq!(limits(k, under(k)), Limits { stops: vec![k], fits: k, reason: None });
    assert_eq!([100, 3 * k + 1].map(model_cap), [k, 3 * k]);
    // a Direct owner's reach caps what its lanes offer, never what the model states alone
    assert_eq!(lane_positions(Some(1_048_576), Some(262_144)), Some(262_144));
    assert_eq!(lane_positions(Some(40_960), Some(262_144)), Some(40_960));
    assert_eq!(lane_positions(Some(1_048_576), None), Some(1_048_576));
    assert_eq!(lane_positions(None, Some(262_144)), None);
}
