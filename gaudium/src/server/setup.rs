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
    // (the process's own options: a tap switched off for the last load can be switched on again)
    let o = crate::nic::options::configured();
    let own = crate::nic::probes::of_configured(Some(&m.id)).map(|p| p.hidden);
    let width = crate::engine::insight::hidden_width(&m.spec);
    let asked = asked(o, &m.id, state.is_direct(idx), width, own);
    state.insight_off(idx).unwrap_or_default().iter().fold(asked, |bits, note| bits & !tap_bit(note.flag))
}

/// What the options give model `id`: `probes` is the hidden width of the probes it has.
// TODO(rusty-bends-overhaul): a tap is offered only to a model the options name it for, the
// observatory and self-made probes only on a Direct engine.
fn asked(o: &crate::nic::options::Options, id: &str, direct: bool, hidden: u64, probes: Option<u64>) -> u8 {
    // a Direct model without a file makes its probes at its first load
    let own = o.probes_for(Some(id)).is_some_and(|p| crate::nic::options::probes_auto(&p));
    let mind = probes.map_or(own && direct, |width| width == hidden);
    o.radar as u8 | ((o.observatory && direct) as u8) << 1 | (mind as u8) << 2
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

fn tap_bit(flag: &str) -> u8 {
    use crate::nic::options as n;
    match flag {
        n::RADAR_FLAG => 1,
        n::OBSERVATORY_FLAG => 2,
        n::PROBES_FLAG => 4,
        _ => 0,
    }
}

#[test]
fn a_tap_is_offered_where_the_options_and_the_engine_give_it() {
    use crate::nic::options::Options;
    let auto = Options { radar: true, observatory: true, probes_file: Some("auto".into()), ..Options::default() };
    assert_eq!(asked(&auto, "m", true, 64, None), 7, "a Direct model makes its own probes");
    assert_eq!(asked(&auto, "m", false, 64, None), 1, "a graph engine makes none and has no observatory");
    assert_eq!(asked(&auto, "m", true, 64, Some(64)), 7);
    let named = Options { probes_by_model: vec![("m".into(), "p.json".into())], ..Options::default() };
    assert_eq!(asked(&named, "m", true, 64, None), 0, "a named file that was not read");
    assert_eq!(asked(&named, "m", false, 64, Some(64)), 4);
    assert_eq!(asked(&named, "m", false, 64, Some(32)), 0, "probes of another width");
    assert_eq!(asked(&Options::default(), "m", true, 64, None), 0);
    assert_eq!(["--context-radar", "--observatory", "--mind-reader", "--steer"].map(tap_bit), [1, 2, 4, 0]);
    assert_eq!(spare_nic_bits(), 7, "each of the three runs on a NIC engine");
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
        let disabled = state.slot.lock().unwrap().disabled_taps.get(&idx).copied().unwrap_or_default();
        format!(r#"{{"id":{},"path":{},"drafter":{},"draftPath":{},"direct":{},"embedding":{},"fusion":{},"fusionOff":{},"taps":{},"disabled":{},"context":{},"contextMax":{cap},"modelMax":{},"slots":{},{},"refused":{}}}"#,
            jq(&m.id), jq(&m.dir.to_string_lossy()), jq(kind),
            jq(&path.unwrap_or_default().to_string_lossy()), state.is_direct(idx),
            m.is_embedding, fusion::selected(&state.cfg, &m.id), fusion::off(&state.cfg, &m.id).map_or("null".into(), jq), taps, disabled & taps, total,
            m.n_ctx_max.map_or("null".into(), |n| n.to_string()), budget.slots, formats::catalog(registry::served(state), &m.id), state.refusal(idx).map_or("null".into(), jq))
    }).collect::<Vec<_>>();
    format!(r#"{{"profiles":[{}],"spareNic":{},"management":{},"storage":{},"instance":{}}}"#, rows.join(","), spare_nic_bits(), std::env::var_os("GAUDIUM_MODEL_REGISTRY").is_some(), state.cfg.dfusion.is_some(), instance())
}
