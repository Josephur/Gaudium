//! The model screen's requests: what can be loaded, and the start of a load.
//!
//! The engine admin endpoint exposes registered choices only. A load always
//! resolves an existing id, never a filesystem path supplied by the client.
use super::*;

/// The taps model `idx` can load with: what the options asked for and its last load did not
/// leave off.
pub(super) fn available(state: &AppState, idx: usize) -> u8 {
    let m = &state.models[idx];
    if m.is_embedding {
        return 0;
    }
    // (the process's own options: a tap switched off at start or for the last load can be switched on again)
    let o = crate::nic::options::configured();
    let own = crate::nic::probes::of_when_enabled(Some(&m.id)).map(|p| p.hidden);
    let width = crate::engine::insight::hidden_width(&m.spec);
    let mut asked = asked(o, &m.id, width, own);
    if state.comparison.as_ref().is_some_and(|c| c.no_spare_nic(&m.id)) {
        asked &= !spare_nic_bits();
    }
    state.insight_off(idx).unwrap_or_default().iter().fold(asked, |bits, note| bits & !tap_bit(note.flag))
}

/// The taps switched off at start for model `id` (`--mind-reader <id>=off` or `--mind-reader off`).
pub(super) fn initial_disabled(o: &crate::nic::options::Options, id: &str) -> u8 {
    if o.probes_off_for(id) { tap_bit(crate::nic::options::PROBES_FLAG) } else { 0 }
}

/// The taps currently switched off for model `idx`: what the model screen (or `first_load`) chose,
/// or the start option's default.
pub(super) fn disabled(state: &AppState, idx: usize) -> u8 {
    let s = state.slot.lock().unwrap();
    disabled_in(&s, &state.models, idx)
}

pub(super) fn disabled_in(slot: &EngineSlot, models: &[RegisteredModel], idx: usize) -> u8 {
    slot.disabled_taps
        .get(&idx)
        .copied()
        .unwrap_or_else(|| models.get(idx).map_or(0, |m| initial_disabled(crate::nic::options::configured(), &m.id)))
}

/// What the options give model `id` when its switches on the model screen are on: `probes` is
/// the hidden width of the probes it has.
// TODO(proof #1217): a tap is offered only to a model the options name it for.
fn asked(o: &crate::nic::options::Options, id: &str, hidden: u64, probes: Option<u64>) -> u8 {
    // a model without a file makes its probes at its first load
    let own = o.probes_when_enabled(Some(id)).is_some_and(|p| crate::nic::options::probes_auto(&p));
    let mind = probes.map_or(own, |width| width == hidden);
    o.radar as u8 | (o.observatory as u8) << 1 | (mind as u8) << 2
}

/// The features that run on a NIC engine the machine leaves free. In a server whose cards are
/// linked to each other the links use those engines, so the model screen marks these features.
/// A feature that gains a path without a NIC engine leaves this list.
const SPARE_NIC_FLAGS: [&str; 3] = {
    use crate::nic::options as n;
    [n::RADAR_FLAG, n::OBSERVATORY_FLAG, n::PROBES_FLAG]
};

/// [`SPARE_NIC_FLAGS`] as the bits of `taps`.
fn spare_nic_bits() -> u8 {
    SPARE_NIC_FLAGS.iter().fold(0, |bits, flag| bits | tap_bit(flag))
}

/// Bits of `live_views` / `views` in the model screen's catalog.
pub(super) const VIEW_XRAY: u8 = 1;
pub(super) const VIEW_GHOSTS: u8 = 2;
pub(super) const VIEW_A2UI: u8 = 4;

fn tap_bit(flag: &str) -> u8 {
    use crate::nic::options as n;
    match flag {
        n::RADAR_FLAG => 1,
        n::OBSERVATORY_FLAG => 2,
        n::PROBES_FLAG => 4,
        _ => 0,
    }
}

fn sentence(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut chars = trimmed.chars();
    let mut out = match chars.next() {
        Some(c) => c.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    };
    if !out.ends_with(['.', '!', '?']) {
        out.push('.');
    }
    out
}

/// Why each NIC feature (`Context radar`, `Observatory`, `Mind reader`) is unavailable on model `idx`.
pub(super) fn tap_reasons(state: &AppState, idx: usize, taps: u8) -> [Option<String>; 3] {
    use crate::nic::options as n;
    let m = &state.models[idx];
    if m.is_embedding {
        return [
            Some("Embeddings do not write replies.".into()),
            Some("Embeddings do not write replies.".into()),
            Some("Embeddings do not write replies.".into()),
        ];
    }
    let o = n::configured();
    let own = crate::nic::probes::of_when_enabled(Some(&m.id)).map(|p| p.hidden);
    let width = crate::engine::insight::hidden_width(&m.spec);
    let no_spare = state.comparison.as_ref().is_some_and(|c| c.no_spare_nic(&m.id));
    let notes = state.insight_off(idx).unwrap_or_default();
    [(1u8, n::RADAR_FLAG), (2, n::OBSERVATORY_FLAG), (4, n::PROBES_FLAG)].map(|(bit, flag)| {
        if taps & bit != 0 {
            return None;
        }
        if let Some(note) = notes.iter().find(|u| u.flag == flag) {
            return Some(sentence(&note.why));
        }
        if no_spare {
            return Some("No spare NIC engine on this multi-card link.".into());
        }
        match flag {
            n::RADAR_FLAG => Some("The server was started without --context-radar.".into()),
            n::OBSERVATORY_FLAG => Some("The server was started without --observatory.".into()),
            _ => {
                if o.probes_when_enabled(Some(&m.id)).is_none() {
                    Some("The server was started without --mind-reader.".into())
                } else if let Some(found) = own.filter(|&w| w != width) {
                    Some(format!("Probes file has hidden width {found}, model needs {width}."))
                } else {
                    Some("Probes file could not be read at start.".into())
                }
            }
        }
    })
}

/// The live views (`--xray`, `--ghost-drafts`, `--a2ui`) model `idx` can offer, and why any unavailable view is off.
pub(super) fn views_of(state: &AppState, idx: usize) -> (u8, [Option<String>; 3]) {
    let m = &state.models[idx];
    if m.is_embedding {
        return (
            0,
            [
                Some("Embeddings do not write replies.".into()),
                Some("Embeddings do not write replies.".into()),
                Some("Embeddings do not write replies.".into()),
            ],
        );
    }
    let xray_why = (!state.host_readout(idx))
        .then(|| "This model load does not report per-token log-probabilities.".to_string());
    let ghosts_why = if state.run_facts(idx).drafter.is_none() {
        Some("This model is loaded without a drafter.".to_string())
    } else {
        match state.comparison.as_ref() {
            Some(c) => c.ghost_drafts_off(&m.id).map(sentence),
            None => Some("This engine does not stream speculative step drafts.".to_string()),
        }
    };
    let a2ui_why: Option<String> = None;
    let bits = if xray_why.is_none() { VIEW_XRAY } else { 0 }
        | if ghosts_why.is_none() { VIEW_GHOSTS } else { 0 }
        | if a2ui_why.is_none() { VIEW_A2UI } else { 0 };
    (bits, [xray_why, ghosts_why, a2ui_why])
}

pub(super) fn views_available(state: &AppState, idx: usize) -> u8 {
    views_of(state, idx).0
}

pub(super) fn initial_views(cfg: &ServerConfig) -> u8 {
    (cfg.xray as u8) * VIEW_XRAY
        | (cfg.ghost_drafts as u8) * VIEW_GHOSTS
        | (cfg.a2ui as u8) * VIEW_A2UI
}

pub(super) fn views_on(state: &AppState, idx: usize) -> u8 {
    let avail = views_available(state, idx);
    let raw = state
        .slot
        .lock()
        .unwrap()
        .live_views
        .get(&idx)
        .copied()
        .unwrap_or_else(|| initial_views(&state.cfg));
    raw & avail
}

fn reasons_json(reasons: &[Option<String>; 3]) -> String {
    format!(
        "[{},{},{}]",
        reasons[0].as_deref().map_or("null".into(), jq),
        reasons[1].as_deref().map_or("null".into(), jq),
        reasons[2].as_deref().map_or("null".into(), jq),
    )
}

#[test]
fn a_tap_is_offered_where_the_options_give_it() {
    use crate::nic::options::Options;
    let auto = Options { radar: true, observatory: true, probes_file: Some("auto".into()), ..Options::default() };
    assert_eq!(asked(&auto, "m", 64, None), 7, "a model makes its own probes");
    assert_eq!(asked(&auto, "m", 64, Some(64)), 7);
    let named = Options { probes_by_model: vec![("m".into(), "p.json".into())], ..Options::default() };
    assert_eq!(asked(&named, "m", 64, None), 0, "a named file that was not read");
    assert_eq!(asked(&named, "m", 64, Some(64)), 4);
    assert_eq!(asked(&named, "m", 64, Some(32)), 0, "probes of another width");
    let start_off = Options {
        radar: true,
        probes_file: Some("auto".into()),
        probes_by_model: vec![("b".into(), "off".into())],
        ..Options::default()
    };
    assert_eq!((asked(&start_off, "a", 64, None), initial_disabled(&start_off, "a")), (5, 0));
    assert_eq!((asked(&start_off, "b", 64, None), initial_disabled(&start_off, "b")), (5, 4));
    let only_off = Options {
        probes_by_model: vec![("b".into(), "off".into())],
        ..Options::default()
    };
    assert_eq!((asked(&only_off, "b", 64, None), initial_disabled(&only_off, "b")), (0, 4));
    assert_eq!(asked(&Options::default(), "m", 64, None), 0);
    assert_eq!(["--context-radar", "--observatory", "--mind-reader", "--steer"].map(tap_bit), [1, 2, 4, 0]);
    assert_eq!(spare_nic_bits(), 7, "each of the three runs on a NIC engine");
    assert_eq!(sentence("Direct NemoChonk drafts, but does not report its drafts yet"), "Direct NemoChonk drafts, but does not report its drafts yet.");
    assert_eq!(sentence("already ended."), "Already ended.");
}

/// Names this server process: its first use in milliseconds since 1970. A process id would come
/// back after a restart of the container.
fn instance() -> u128 {
    static AT: std::sync::OnceLock<u128> = std::sync::OnceLock::new();
    *AT.get_or_init(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis())
    })
}

pub(super) fn catalog(state: &AppState) -> String {
    let rows = state.models.iter().enumerate().map(|(idx, m)| {
        let (path, kind, _) = state.planned_drafter(idx).unwrap_or_default();
        // the size the picker changes: the model's total over its slots
        let budget = ctx_budget::CtxBudget::of(&state.cfg, &m.id);
        let total = if budget.slots > 1 { budget.total } else { m.max_ctx };
        // the largest size that can be asked for (over the slots) and what the checkpoint offers one request
        let cap = context::cap_of(registry::served(state), &m.id, m.n_ctx_max);
        let taps = available(state, idx);
        let disabled = disabled(state, idx);
        let tap_why = reasons_json(&tap_reasons(state, idx, taps));
        let (views, view_reasons) = views_of(state, idx);
        let views_start = initial_views(&state.cfg) & views;
        let active_views = state
            .slot
            .lock()
            .unwrap()
            .live_views
            .get(&idx)
            .copied()
            .unwrap_or_else(|| initial_views(&state.cfg))
            & views;
        let view_why = reasons_json(&view_reasons);
        format!(r#"{{"id":{},"path":{},"drafter":{},"draftPath":{},"direct":true,"embedding":{},"fusion":{},"fusionOff":{},"taps":{},"disabled":{},"tapWhy":{tap_why},"views":{views},"viewsOn":{active_views},"viewsStart":{views_start},"viewWhy":{view_why},"context":{},"contextMax":{cap},"modelMax":{},"slots":{},{},{},"refused":{}}}"#,
            jq(&m.id), jq(&m.dir.to_string_lossy()), jq(kind),
            jq(&path.unwrap_or_default().to_string_lossy()),
            m.is_embedding, fusion::selected(&state.cfg, &m.id), fusion::off(&state.cfg, &m.id).map_or("null".into(), jq), taps, disabled & taps, total,
            m.n_ctx_max.map_or("null".into(), |n| n.to_string()), budget.slots, room::catalog(registry::served(state), &m.id), formats::catalog(registry::served(state), &m.id), state.refusal(idx).map_or("null".into(), jq))
    }).collect::<Vec<_>>();
    format!(r#"{{"profiles":[{}],"spareNic":{},"management":{},"storage":{},"instance":{}}}"#, rows.join(","), spare_nic_bits(), std::env::var_os("GAUDIUM_MODEL_REGISTRY").is_some(), state.cfg.dfusion.is_some(), instance())
}
