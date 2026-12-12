//! Model-wide weight changes use the same exclusive card operation as a whole
//! generation session. They never enter the per-token activation control path.
use super::*;
use crate::weight_patch::{options, LiveError, Selection, LIVE};

fn status(id: &str, selection: Option<&Selection>) -> String {
    let files = options();
    let base = files.for_model(Some(id));
    let live = files.live_for(id);
    let names = live
        .iter()
        .map(|p| jq(&p.name))
        .collect::<Vec<_>>()
        .join(",");
    let active = selection.and_then(|s| s.name.as_deref());
    let json_name = |name: Option<&str>| name.map_or_else(|| "null".into(), jq);
    format!(
        r#"{{"loaded":{},"available":[{names}],"resident":{},"name":{},"strength":{}}}"#,
        json_name(base.as_ref().map(|p| p.name.as_str())),
        selection.is_some(),
        json_name(active),
        selection.map_or(0., |s| s.strength)
    )
}

pub(super) fn props(state: &AppState, idx: usize, out: &mut String) {
    let id = &state.models[idx].id;
    if options().for_model(Some(id)).is_none() && options().live_for(id).is_empty() {
        return;
    }
    let slot = state.slot.lock().unwrap();
    let resident =
        matches!(slot.lifecycle,Lifecycle::Ready(i) if i==idx) && slot.resident_idx == Some(idx);
    out.push_str(",\"weight_patch\":");
    out.push_str(&status(id, resident.then_some(&slot.weight_selection)));
}

// TODO(rusty-bends-overhaul): exclusive card_op + a ready inactive resident excludes all
// lane sessions, model switches, prefill and recipe work throughout the transaction.
fn apply(state: &AppState, idx: usize, selection: Selection) -> Result<String, (u16, String)> {
    let id = &state.models[idx].id;
    let available = options().live_for(id);
    if available.is_empty() {
        return Err((400, format!("model '{id}' needs {LIVE} at startup")));
    }
    if selection
        .name
        .as_ref()
        .is_some_and(|n| !available.iter().any(|p| &p.name == n))
    {
        return Err((400, format!("unknown weight patch for model '{id}'")));
    }
    // A named zero must still pass the allowlist. Then both the engine and
    // /props should see exactly the same undo as an explicit null selection.
    let selection = if selection.strength == 0. {
        Selection::default()
    } else {
        selection
    };
    let busy = || {
        (
            409,
            "weight changes require an idle resident model".to_string(),
        )
    };
    let _op = state.card_op.try_lock().map_err(|_| busy())?;
    let mut slot = state.slot.lock().unwrap();
    if slot.active_requests != 0
        || slot.resident_idx != Some(idx)
        || !matches!(slot.lifecycle,Lifecycle::Ready(i) if i==idx)
    {
        return Err(busy());
    }
    let engine = slot.engine.as_mut().ok_or_else(busy)?;
    match engine.patch_weights(&selection) {
        Ok(()) => {
            slot.weight_selection = selection;
            slot.last_activity = Instant::now();
            Ok(format!(
                r#"{{"model":{},"weight_patch":{}}}"#,
                jq(id),
                status(id, Some(&slot.weight_selection))
            ))
        }
        Err(LiveError::Rejected(e)) => Err((400, e)),
        Err(LiveError::Device(e)) => {
            let engine = slot.engine.take().expect("engine checked under slot lock");
            drop(slot);
            let reason = state.dispose_poisoned_engine(engine, e, false);
            Err((500, reason))
        }
    }
}

pub(super) fn handle(state: &AppState, idx: usize, val: &json::JsonValue, stream: &mut Conn) {
    match Selection::parse(val)
        .map_err(|e| (400, e))
        .and_then(|s| apply(state, idx, s))
    {
        Ok(reply) => write_json(stream, 200, &reply),
        Err((code, reason)) => write_error(
            stream,
            code,
            if code == 500 {
                "server_error"
            } else {
                "invalid_request_error"
            },
            &reason,
        ),
    }
}
