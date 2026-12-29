//! Model-wide weight changes use the same exclusive card operation as a whole
//! generation session. They never enter the per-token activation control path.
use super::*;
use crate::weight_patch::{options, view, LiveError, Selection, LIVE};

/// `reload`: whether a change loads the model again.
fn status(id: &str, reload: bool, selection: Option<&Selection>) -> String {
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
        r#"{{"loaded":{},"available":[{names}],"reload":{reload},"resident":{},"name":{},"strength":{}}}"#,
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
    out.push_str(&status(id, state.is_direct(idx), resident.then_some(&slot.weight_selection.selection)));
}

// TODO(rusty-bends-overhaul): exclusive card_op + a ready inactive resident excludes all
// lane sessions, model switches, prefill and idle DFusion throughout the transaction.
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
    if state.is_direct(idx) {
        return reload(state, idx, selection);
    }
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
            slot.weight_selection.selection = selection;
            slot.last_activity = Instant::now();
            Ok(reply(id, false, &slot.weight_selection.selection))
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

/// A Direct model takes other weights by a load from its checkpoint: whatever the card and the host
/// made of the former ones goes with the engine that made it. When that load fails, the model is
/// loaded with its former weights again.
// TODO(rusty-bends-overhaul): behind an error the model asks for the weights it had before, and an
// edit the checkpoint does not take never stops the resident engine.
fn reload(state: &AppState, idx: usize, selection: Selection) -> Result<String, (u16, String)> {
    let id = &state.models[idx].id;
    let idle = |s: &EngineSlot| {
        let ready = matches!(s.lifecycle, Lifecycle::Ready(i) if i == idx) && s.resident_idx == Some(idx);
        match ready && s.engine.is_some() && s.active_requests == 0 {
            true => Ok(()),
            false => Err((409, "weight changes require an idle resident model".to_string())),
        }
    };
    let change = |s: &mut EngineSlot, to: Selection| s.weight_selection.wanted.insert(idx, to).unwrap_or_default();
    {
        let slot = state.slot.lock().unwrap();
        idle(&slot)?;
        if slot.weight_selection.selection == selection {
            return Ok(reply(id, true, &selection));
        }
    }
    let files = options();
    let ready = view::edits_of(files.for_model(Some(id)), &files.live_for(id), &selection)
        .and_then(|edits| view::View::new(&state.models[idx].dir, &edits, &view::place(state.cfg.cache_dir.as_deref())))
        .map_err(|e| (400, e))?;
    let former = {
        let mut slot = state.slot.lock().unwrap();
        idle(&slot)?;
        slot.weight_selection.ready = ready;
        change(&mut slot, selection.clone())
    };
    let loaded = state.ensure_loaded(idx, false);
    let kept = {
        let mut slot = state.slot.lock().unwrap();
        // (a load that never began did not take its folder)
        slot.weight_selection.ready = None;
        if loaded.is_ok() {
            return Ok(reply(id, true, &selection));
        }
        change(&mut slot, former.clone());
        slot.engine.is_some() && slot.resident_idx == Some(idx) && slot.weight_selection.selection == former
    };
    let why = loaded.unwrap_err();
    if kept {
        // (a request was quicker: the engine that serves it was not touched)
        return Err((409, why));
    }
    Err((500, match state.ensure_loaded(idx, false) {
        Ok(()) => format!("the model did not load with these weights and has its former ones again: {why}"),
        Err(e) => format!("the model did not load with these weights: {why}. It did not load with its former ones either: {e}"),
    }))
}

fn reply(id: &str, reload: bool, selection: &Selection) -> String {
    format!(r#"{{"model":{},"weight_patch":{}}}"#, jq(id), status(id, reload, Some(selection)))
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
