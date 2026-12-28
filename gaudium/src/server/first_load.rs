//! The model that a start loads by itself. A change on the model screen restarts the server, and the model it was
//! made for loads then, whatever became of the page. Every other start loads the model that a person loaded last
//! with the button of the page, or the first `--model`. What a program loads is never remembered.
use super::{jq, load_origin::{client_tag, By}, registry, setup, AppState, Lifecycle};
use crate::json::{self, JsonValue};
use std::{collections::HashMap, fs, path::Path, sync::{atomic::Ordering, Mutex}};

/// Hands the choice over the restart of a change.
pub(super) const CHOSEN: &str = "chosen";
/// The model a person loaded last.
pub(super) const LAST: &str = "last";

/// A model and how to load it.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Pick {
    pub model: String,
    /// The taps switched off for the load.
    pub disabled: u8,
    /// The tag of the page.
    pub client: String,
    /// A person asked for it ([`by_person`]).
    pub person: bool,
}

impl Pick {
    pub(super) fn asked(id: &str, v: &JsonValue, person: bool) -> Result<Self, String> {
        let disabled = match v.get("disabled_taps") {
            None => 0,
            Some(bits) => bits.as_u64().filter(|&b| b <= 7).ok_or("Invalid NIC selection")? as u8,
        };
        let client = client_tag(v.get("client").and_then(JsonValue::as_str)).unwrap_or_default().into();
        Ok(Self { model: id.into(), disabled, client, person })
    }

    pub(super) fn line(&self) -> String {
        format!(r#"{{"model":{},"disabled_taps":{},"client":{},"person":{}}}"#, jq(&self.model), self.disabled, jq(&self.client), self.person)
    }

    fn read(text: &str) -> Option<Self> {
        let v = json::parse_json(text).ok()?;
        let person = v.get("person").and_then(JsonValue::as_bool) == Some(true);
        Self::asked(v.get("model")?.as_str()?, &v, person).ok()
    }
}

/// Whether the button of the page sent this. The browser itself adds the header and lets no page set it; a tool that
/// talks to the server directly does not send it. It tells people from programs and grants nothing.
// TODO(rusty-bends-overhaul): a load without the browser's own mark never changes what a later start loads.
pub(super) fn by_person(headers: &HashMap<String, String>, v: &JsonValue) -> bool {
    client_tag(v.get("client").and_then(JsonValue::as_str)).is_some()
        && headers.get("sec-fetch-site").is_some_and(|s| s == "same-origin")
}

/// What the registry holds for this start.
#[derive(Debug, Default, PartialEq)]
pub(super) struct First {
    pub chosen: Option<Pick>,
    pub last: Option<Pick>,
}

static FIRST: Mutex<Option<First>> = Mutex::new(None);

/// Reads the registry in `base`, before a change waiting there is tried.
// TODO(rusty-bends-overhaul): a choice loads at one start at most: it is gone before that start goes on.
pub(super) fn read(base: &Path) -> First {
    let text = |name: &str| fs::read_to_string(base.join(name)).ok();
    // (one left behind by a change that was never written counts for nothing)
    let chosen = text(CHOSEN).filter(|_| fs::remove_file(base.join(CHOSEN)).is_ok() && base.join("pending").exists());
    First { chosen: chosen.and_then(|t| Pick::read(&t)), last: text(LAST).and_then(|t| Pick::read(&t)) }
}

pub(super) fn restore(base: &Path) {
    *FIRST.lock().unwrap_or_else(|e| e.into_inner()) = Some(read(base));
}

pub(super) fn restored() -> First {
    FIRST.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default()
}

/// Why a start loads the model it loads.
#[derive(Debug, PartialEq)]
pub(super) enum Why {
    Chosen(Pick),
    Last,
    Start,
}

impl AppState {
    /// The model this start loads, noted as asked for; `None` where loads wait for a request (`lazy`) and no
    /// change asks for one.
    // TODO(rusty-bends-overhaul): an unknown or refused model changes nothing of a start.
    pub(super) fn ask_first_load(&self, first: First, lazy: bool) -> Option<(usize, Why)> {
        let served = |p: &Pick| self.model_named(&p.model).filter(|&i| self.refusal(i).is_none());
        let take = |idx: usize, p: &Pick, by: By, client: Option<&str>| {
            let disabled = p.disabled & setup::available(self, idx);
            let mut s = self.slot.lock().unwrap();
            s.disabled_taps.insert(idx, disabled);
            s.resident_idx = Some(idx);
            s.loads.ask(idx, by, client);
        };
        if let Some((idx, p)) = first.chosen.and_then(|p| Some((served(&p)?, p))) {
            let client = client_tag(Some(&p.client));
            take(idx, &p, if client.is_some() { By::Screen } else { By::Program }, client);
            return Some((idx, Why::Chosen(p)));
        }
        if lazy {
            return None;
        }
        if let Some((idx, p)) = first.last.and_then(|p| Some((served(&p)?, p))) {
            take(idx, &p, By::Start, None);
            return Some((idx, Why::Last));
        }
        let idx = self.start_model();
        self.slot.lock().unwrap().loads.ask(idx, By::Start, None);
        Some((idx, Why::Start))
    }

    /// The first model that can be served (`launch_checks` leaves one).
    fn start_model(&self) -> usize {
        (0..self.models.len()).find(|&i| self.refusal(i).is_none()).unwrap_or(0)
    }

    /// The model to load after the remembered one, `failed`, did not load, noted as asked for. `None` when that load
    /// was ended for something else (a park, another pick, a stop of the server) or when something else wants the card.
    // TODO(rusty-bends-overhaul): the start takes the card a second time only after a load that failed by itself,
    // and only while nobody parked it, picked a model or waits for one.
    pub(super) fn ask_after_failure(&self, failed: usize) -> Option<usize> {
        let start = self.start_model();
        let mut s = self.slot.lock().unwrap();
        let failed_by_itself = matches!(s.lifecycle, Lifecycle::Failed(_))
            && s.resident_idx == Some(failed)
            && s.teardown_failed.is_none()
            && !self.turn.load_stop.lock().unwrap().asked()
            && !crate::signals::term_requested();
        let wanted = s.admin_parked
            || s.switching_for.is_some()
            || s.loads.is_asked()
            || s.waiting.iter().any(|&n| n > 0)
            || self.turn.blockers.load(Ordering::SeqCst) > 0
            || self.turn.switches.load(Ordering::SeqCst) > 0;
        (start != failed && failed_by_itself && !wanted).then(|| {
            s.loads.ask(start, By::Start, None);
            start
        })
    }

    /// Runs the load of [`ask_first_load`](Self::ask_first_load). A remembered model that does not load any more
    /// makes room for the first `--model`.
    pub(super) fn load_first(&self, idx: usize, why: Why) {
        let load = |idx, unpark| {
            let loaded = self.ensure_loaded(idx, unpark);
            self.slot.lock().unwrap().loads.answered(idx, &loaded);
            loaded.inspect_err(|e| eprintln!("[server] initial model load failed: {e}")).is_ok()
        };
        let loaded = load(idx, true);
        match why {
            Why::Chosen(p) if loaded => remember(&p),
            // (a park that comes now stays)
            Why::Last if !loaded => {
                if let Some(start) = self.ask_after_failure(idx) {
                    load(start, false);
                }
            }
            _ => {}
        }
    }
}

/// Keeps a model that a person loaded for the next starts; any other load changes nothing.
pub(super) fn remember(pick: &Pick) {
    if pick.person {
        if let Err(e) = registry::keep(LAST, &pick.line()) {
            eprintln!("[server] the next start will not know the model that was loaded last: {e}");
        }
    }
}
