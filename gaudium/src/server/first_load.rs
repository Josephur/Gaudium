//! The model that a start loads by itself. A change on the model screen restarts the server, and the model it was
//! made for loads then, whatever became of the page. Every other start loads the model that a person loaded last
//! with the button of the page, or the first `--model`. What a program loads is never remembered.
use super::{jq, load_origin::{client_tag, By}, registry, setup, AppState, EngineSlot, Lifecycle};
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
    /// The live views chosen for the load (`None`: the start flags' defaults).
    pub views: Option<u8>,
    /// The tag of the page.
    pub client: String,
    /// A person asked for it ([`by_person`]).
    pub person: bool,
}

impl Pick {
    pub(super) fn asked(id: &str, v: &JsonValue, person: bool) -> Result<Self, String> {
        let disabled = match v.get("disabled_taps") {
            None => setup::initial_disabled(crate::nic::options::configured(), id),
            Some(bits) => bits.as_u64().filter(|&b| b <= 7).ok_or("Invalid NIC selection")? as u8,
        };
        let views = match v.get("live_views") {
            None => None,
            Some(bits) => Some(bits.as_u64().filter(|&b| b <= 7).ok_or("Invalid live view selection")? as u8),
        };
        let client = client_tag(v.get("client").and_then(JsonValue::as_str)).unwrap_or_default().into();
        Ok(Self { model: id.into(), disabled, views, client, person })
    }

    pub(super) fn line(&self) -> String {
        match self.views {
            Some(views) => format!(
                r#"{{"model":{},"disabled_taps":{},"live_views":{views},"client":{},"person":{}}}"#,
                jq(&self.model),
                self.disabled,
                jq(&self.client),
                self.person
            ),
            None => format!(
                r#"{{"model":{},"disabled_taps":{},"client":{},"person":{}}}"#,
                jq(&self.model),
                self.disabled,
                jq(&self.client),
                self.person
            ),
        }
    }

    fn read(text: &str) -> Option<Self> {
        let v = json::parse_json(text).ok()?;
        let person = v.get("person").and_then(JsonValue::as_bool) == Some(true);
        Self::asked(v.get("model")?.as_str()?, &v, person).ok()
    }
}

/// Whether the button of the page sent this. The browser itself adds the header and lets no page set it; a tool that
/// talks to the server directly does not send it. It tells people from programs and grants nothing.
// TODO(proof #1217): a load without the browser's own mark never changes what a later start loads.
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
// TODO(proof #1217): a choice loads at one start at most: it is gone before that start goes on.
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

/// The load that a start asked for: the model, why, and the number of the ask.
#[derive(Debug, PartialEq)]
pub(super) struct Ask {
    pub idx: usize,
    pub why: Why,
    pub number: u64,
}

/// What follows a remembered model that did not load.
#[derive(Debug, PartialEq)]
pub(super) enum After {
    /// The first model, noted as asked for with this number.
    Load(usize, u64),
    /// Somebody waits for the model or the card: decide again when they are done.
    Wait,
    /// The failure is over, or somebody ended the load.
    Nothing,
}

impl AppState {
    /// The model this start loads, noted as asked for; `None` where loads wait for a request (`lazy`) and no
    /// change asks for one.
    // TODO(proof #1217): an unknown or refused model changes nothing of a start.
    pub(super) fn ask_first_load(&self, first: First, lazy: bool) -> Option<Ask> {
        let served = |p: &Pick| self.model_named(&p.model).filter(|&i| self.refusal(i).is_none());
        let take = |idx: usize, p: &Pick, by: By, client: Option<&str>| {
            let disabled = p.disabled & setup::available(self, idx);
            let views = p.views.map(|v| v & setup::views_available(self, idx));
            let mut s = self.slot.lock().unwrap();
            s.disabled_taps.insert(idx, disabled);
            if let Some(v) = views {
                s.live_views.insert(idx, v);
            }
            s.resident_idx = Some(idx);
            s.loads.ask_at_start(idx, by, client)
        };
        if let Some((idx, p)) = first.chosen.and_then(|p| Some((served(&p)?, p))) {
            let client = client_tag(Some(&p.client));
            let number = take(idx, &p, if client.is_some() { By::Screen } else { By::Program }, client);
            return Some(Ask { idx, why: Why::Chosen(p), number });
        }
        if lazy {
            return None;
        }
        if let Some((idx, p)) = first.last.and_then(|p| Some((served(&p)?, p))) {
            return Some(Ask { idx, why: Why::Last, number: take(idx, &p, By::Start, None) });
        }
        let idx = self.start_model();
        let number = self.slot.lock().unwrap().loads.ask_at_start(idx, By::Start, None);
        Some(Ask { idx, why: Why::Start, number })
    }

    /// The first model that can be served (`launch_checks` leaves one).
    fn start_model(&self) -> usize {
        (0..self.models.len()).find(|&i| self.refusal(i).is_none()).unwrap_or(0)
    }

    /// What follows after the remembered model, `failed`, did not load.
    // TODO(proof #1217): the start takes the card a second time only after a load that failed by itself,
    // and only while nobody parked it, picked a model or waits for one.
    pub(super) fn after_failure(&self, failed: usize) -> After {
        let start = self.start_model();
        let mut s = self.slot.lock().unwrap();
        // (a request that waited for the model may try it once more)
        let again = matches!(s.lifecycle, Lifecycle::Loading(cur) if cur == failed);
        if start == failed
            || s.resident_idx != Some(failed)
            || !(again || matches!(s.lifecycle, Lifecycle::Failed(_)))
            || s.admin_parked
            || s.teardown_failed.is_some()
            || self.turn.load_stop.lock().unwrap().asked()
            || crate::signals::term_requested()
        {
            return After::Nothing;
        }
        if again
            || s.switching_for.is_some()
            || s.loads.is_asked()
            || s.waiting.iter().any(|&n| n > 0)
            || self.turn.blockers.load(Ordering::SeqCst) > 0
            || self.turn.switches.load(Ordering::SeqCst) > 0
        {
            return After::Wait;
        }
        // (asked after the card operations: an image load is done before it leaves them)
        if self.image_resident() {
            return After::Nothing;
        }
        After::Load(start, s.loads.ask_at_start(start, By::Start, None))
    }

    /// Runs a load of the start. It gives way to a pick, a park or an unload that comes before it has the card, and
    /// the first model after `failed` also to any other load.
    // TODO(proof #1217): a load of the start never drops an engine that somebody asked for after it.
    pub(super) fn load_at_start(&self, idx: usize, number: u64, failed: Option<usize>) -> bool {
        // `again`: a request that tries the failed model once more counts as nothing yet
        let still = |s: &EngineSlot, again: bool| {
            s.loads.stands(number)
                && failed.is_none_or(|f| {
                    let ended = matches!(s.lifecycle, Lifecycle::Failed(_));
                    let tried = matches!(s.lifecycle, Lifecycle::Loading(cur) if cur == f);
                    s.resident_idx == Some(f) && (ended || again && tried) && !self.image_resident()
                })
        };
        let wanted = |s: &EngineSlot| still(s, false);
        let gone = || !still(&self.slot.lock().unwrap(), true);
        let loaded = self.ensure_loaded_while(idx, failed.is_none(), &gone, &wanted);
        let mut s = self.slot.lock().unwrap();
        if s.loads.stands(number) {
            if loaded.is_ok() || wanted(&s) {
                s.loads.answered(idx, &loaded);
            } else {
                s.loads.withdraw_start();
            }
        }
        drop(s);
        loaded.inspect_err(|e| eprintln!("[server] initial model load failed: {e}")).is_ok()
    }

    /// Runs the load of [`ask_first_load`](Self::ask_first_load). A remembered model that does not load any more
    /// makes room for the first `--model`.
    pub(super) fn load_first(&self, ask: Ask) {
        let loaded = self.load_at_start(ask.idx, ask.number, None);
        match ask.why {
            Why::Chosen(p) if loaded => remember(&p),
            Why::Last if !loaded => loop {
                match self.after_failure(ask.idx) {
                    After::Load(start, number) => {
                        self.load_at_start(start, number, Some(ask.idx));
                        break;
                    }
                    After::Wait => std::thread::sleep(std::time::Duration::from_millis(100)),
                    After::Nothing => break,
                }
            },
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
