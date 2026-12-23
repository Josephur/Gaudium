//! Turn prefill (`--turn-prefill`): after a reply, the server prefills the opening of the
//! conversation's next turn while the card is idle.
//!
//! The engine never takes over rows that decode wrote (`engine/prefix_cache.rs`): the next request
//! of a conversation would prefill the whole previous reply again before its own message. Here,
//! once the reply is written, the server renders the conversation as the next request will render
//! it (the request's messages, then the reply as the assistant message, then a placeholder for the
//! next message: a user message, or the tool result after a tool call), cuts the text where the
//! placeholder starts, and leaves those tokens pending. When the connection ends and the card is
//! idle (`AppState::idle_work`), the engine runs them as an ordinary prompt of one generated token
//! (the token is dropped). Its prefill keeps the prefix positions a cold prefill keeps, so the next
//! request resumes from them by the ordinary prefix rules: it gets the same rows as a cold prefill
//! of its prompt, and its tokens are those of a run without the feature. A request that arrives
//! while the prefill runs stops it at the next tile; the tiles done stay usable.
//!
//! The decisions are verified (`verified/turn_prefill.bend`): whether a reply leaves a prefill
//! pending (`tp_wanted`) and whether a pending one starts (`tp_starts`). Rendering, cutting and
//! tokenising are text handling and stay here, with tests.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use super::outparse::OutputParser;
use super::{prepare_prompt, AppState, Lifecycle, RegisteredModel};
use crate::engine::qwen3::Qwen3GenParams;
use crate::json::{self, JsonValue};
use crate::signals::LoadStop;

/// The text the next message is rendered as while the opening is cut: private-use characters,
/// which no template rewrites and no client sends.
const MARK: &str = "\u{E000}gaudium-next-turn\u{E001}";

/// A pending turn prefill: the opening's tokens, for model `idx`.
pub(super) struct TurnJob {
    pub idx: usize,
    pub ids: Vec<i32>,
}

/// The server's turn prefill state: at most one pending job (a newer reply replaces it), and the
/// flag that stops a running one.
#[derive(Default)]
pub(super) struct TurnPrefill {
    pub job: Mutex<Option<TurnJob>>,
    /// Set when a request starts to wait for the card (and by a park); the running prefill stops
    /// at its next tile.
    pub cancel: AtomicBool,
    /// Card operations (a park, a model load) that wait for the card's operation lock: they count
    /// as waiting, so no prefill starts in front of them (raised under the slot lock; lowered
    /// without it, which can only make a start wait).
    pub blockers: std::sync::atomic::AtomicU64,
    pub parks: std::sync::atomic::AtomicU64,
    /// The stop of the load that runs, or of the last one (replaced under the slot lock).
    pub load_stop: Mutex<LoadStop>,
    /// Explicit switches to another model that stopped a load and have not loaded theirs yet.
    pub switches: std::sync::atomic::AtomicU64,
}

impl TurnPrefill {
    /// Whether the card's turn outlasts a load that ended: a model switch waits to load in it, and
    /// no park wants it released.
    pub fn keeps_the_turn(&self) -> bool {
        self.switches.load(Ordering::SeqCst) > 0 && self.parks.load(Ordering::SeqCst) == 0
    }
}

/// A card operation's claim on the card while it waits for the operation lock: a running turn
/// prefill stops at its next tile and none starts until the claim is dropped.
pub(super) struct TurnBlock<'a> {
    turn: &'a TurnPrefill,
    parks: bool,
}

impl<'a> TurnBlock<'a> {
    /// Raises the claim count and stops a running prefill. Call it holding the slot lock.
    pub fn claim(turn: &'a TurnPrefill, parks: bool) -> Self {
        turn.blockers.fetch_add(1, Ordering::SeqCst);
        if parks {
            turn.parks.fetch_add(1, Ordering::SeqCst);
        }
        turn.cancel.store(true, Ordering::SeqCst);
        Self { turn, parks }
    }
}

impl Drop for TurnBlock<'_> {
    fn drop(&mut self) {
        if self.parks {
            self.turn.parks.fetch_sub(1, Ordering::SeqCst);
        }
        self.turn.blockers.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The chat body of the next turn's opening: the request's body with `reply` (the assistant
/// message the server returned) appended, then the placeholder message: the result of the first
/// call when the reply called tools, else a user message. `None` when the body has no message
/// list or asks to continue its final message.
pub(super) fn next_turn_body(val: &JsonValue, reply: JsonValue, first_call: Option<&str>) -> Option<JsonValue> {
    let fields = val.as_object()?;
    if val.get("continue_final_message").and_then(JsonValue::as_bool) == Some(true) {
        return None;
    }
    let mut messages = val.get("messages")?.as_array()?.to_vec();
    messages.push(reply);
    let tail = match first_call {
        Some(id) => vec![
            ("role".to_string(), JsonValue::Str("tool".into())),
            ("tool_call_id".to_string(), JsonValue::Str(id.into())),
            ("content".to_string(), JsonValue::Str(MARK.into())),
        ],
        None => vec![
            ("role".to_string(), JsonValue::Str("user".into())),
            ("content".to_string(), JsonValue::Str(MARK.into())),
        ],
    };
    messages.push(JsonValue::Object(tail));
    let mut out: Vec<(String, JsonValue)> = fields
        .iter()
        .filter(|(k, _)| !matches!(k.as_str(), "messages" | "add_generation_prompt" | "stream"))
        .cloned()
        .collect();
    out.push(("messages".to_string(), JsonValue::Array(messages)));
    Some(JsonValue::Object(out))
}

/// The tokens of the next turn's opening (`body` rendered as a request is, cut where the
/// placeholder starts) and whether the rendering carries images or videos. `None` when the
/// template does not show the placeholder.
pub(super) fn opening_ids(a2ui: bool, m: &RegisteredModel, body: &JsonValue) -> Option<(Vec<i32>, bool)> {
    let prompt = prepare_prompt(a2ui, m, body).ok()?;
    let at = prompt.text.find(MARK)?;
    Some((m.tokenizer.encode(&prompt.text[..at], true), !prompt.media.is_empty()))
}

/// After a reply: leaves the next turn's opening pending when the verified rule wants it.
/// `ended`: the reply ended whole (not cancelled or failed); `n_prompt`: its prompt's tokens; `media`: the request
/// carried images or videos.
#[allow(clippy::too_many_arguments)]
pub(super) fn offer(
    state: &AppState,
    idx: usize,
    val: &JsonValue,
    parser: &OutputParser,
    ended: bool,
    n_prompt: u64,
    media: bool,
) {
    let m = &state.models[idx];
    // decided before anything is rendered (with the feature off, nothing is)
    if !crate::verified::tp_may_offer(state.cfg.turn_prefill, media, ended, m.lanes as u64) {
        return;
    }
    let Ok(reply) = json::parse_json(&super::assistant_message_json(parser)) else {
        return;
    };
    let first_call = parser.tool_calls().first().map(|c| c.id.as_str());
    let opening = next_turn_body(val, reply, first_call).and_then(|b| opening_ids(state.cfg.a2ui, m, &b));
    let Some((ids, opening_media)) = opening else { return };
    let wanted = crate::verified::tp_wanted(
        state.cfg.turn_prefill,
        media || opening_media,
        ended,
        m.lanes as u64,
        ids.len() as u64,
        n_prompt,
        m.max_ctx,
    );
    if wanted {
        *state.turn.job.lock().unwrap() = Some(TurnJob { idx, ids });
    }
}

/// Runs the pending turn prefill when the verified rule lets it start: the card is idle on its
/// model. Called with the card's operation lock held, from `AppState::idle_work`.
pub(super) fn run(state: &AppState) {
    let (job, engine) = {
        let mut s = state.slot.lock().unwrap();
        let mut pending = state.turn.job.lock().unwrap();
        let ready = matches!(s.lifecycle, Lifecycle::Ready(_)) && s.engine.is_some();
        let same = pending.as_ref().is_some_and(|j| s.resident_idx == Some(j.idx));
        // requests waiting for the card, lane sessions that hold or wait for its turn (their
        // requests have left the waiting count already), and card operations waiting for its lock
        let waiting: u64 = s.waiting.iter().map(|&w| w as u64).sum::<u64>()
            + state.lanes.sessions()
            + state.embeds.sessions()
            + state.turn.blockers.load(Ordering::SeqCst);
        if !crate::verified::tp_starts(
            pending.is_some(),
            same,
            ready,
            s.active_requests as u64,
            waiting,
        ) {
            return;
        }
        // (a request that starts to wait from here on sets the flag again, under this lock)
        state.turn.cancel.store(false, Ordering::SeqCst);
        (pending.take(), s.engine.take())
    };
    let (Some(job), Some(mut engine)) = (job, engine) else {
        return;
    };
    // only an engine with prefix reuse keeps what the prefill writes
    let mut gen_err: Option<String> = None;
    if engine.prefix_stats().is_some_and(|p| p.slots > 0) {
        let params = Qwen3GenParams {
            max_new: 1,
            ..Qwen3GenParams::default()
        };
        let t0 = Instant::now();
        match engine.generate_cancellable(&job.ids, &params, Some(&state.turn.cancel), &mut |_| {}) {
            Ok(rep) => eprintln!(
                "[turn-prefill] {} {} of {} tokens ({} taken over) in {:.0} ms",
                state.models[job.idx].id,
                if rep.stopped_by_cancel { "stopped for a request after" } else { "prefilled" },
                job.ids.len(),
                rep.reused_tokens,
                t0.elapsed().as_secs_f64() * 1e3,
            ),
            Err(e) => {
                eprintln!("[turn-prefill] {}: {e}", state.models[job.idx].id);
                gen_err = Some(e);
            }
        }
    }
    if engine.is_poisoned() {
        let why = gen_err.unwrap_or_else(|| {
            "engine stream drain failed during turn prefill; discarded".to_string()
        });
        let full_why = state.dispose_poisoned_engine(engine, why, false);
        eprintln!(
            "[server] engine '{}' poisoned during turn prefill: {full_why}",
            state.models[job.idx].id
        );
        state.publish_engine_event();
        return;
    }
    let mut s = state.slot.lock().unwrap();
    s.prefix = engine.prefix_stats();
    s.engine = Some(engine);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(s: &str) -> JsonValue {
        json::parse_json(s).unwrap()
    }

    #[test]
    fn the_next_body_adds_the_reply_and_a_placeholder_message() {
        let val = body(r#"{"model":"m","stream":true,"messages":[{"role":"user","content":"Hi"}],"tools":[]}"#);
        let reply = body(r#"{"role":"assistant","content":"Hello"}"#);
        let next = next_turn_body(&val, reply.clone(), None).unwrap();
        let msgs = next.get("messages").unwrap().as_array().unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[1], reply);
        assert_eq!(msgs[2].get("role").unwrap().as_str(), Some("user"));
        assert_eq!(msgs[2].get("content").unwrap().as_str(), Some(MARK));
        assert!(next.get("stream").is_none());
        assert!(next.get("tools").is_some(), "the other fields stay");
        // after a tool call the placeholder is that call's result
        let called = next_turn_body(&val, reply.clone(), Some("call_1")).unwrap();
        let tail = called.get("messages").unwrap().as_array().unwrap()[2].clone();
        assert_eq!(tail.get("role").unwrap().as_str(), Some("tool"));
        assert_eq!(tail.get("tool_call_id").unwrap().as_str(), Some("call_1"));
        // a body that continues its final message has no next turn of this shape
        let cont = body(r#"{"messages":[{"role":"user","content":"Hi"}],"continue_final_message":true}"#);
        assert!(next_turn_body(&cont, reply.clone(), None).is_none());
        assert!(next_turn_body(&body(r#"{"prompt":"x"}"#), reply, None).is_none());
    }

    #[test]
    fn todays_rule_wants_an_opening_longer_than_the_prompt_that_fits() {
        use crate::verified::tp_wanted;
        // (the bounds are laws; the "longer than the prompt" choice is pinned here)
        assert!(!tp_wanted(true, false, true, 1, 10, 10, 100), "not longer");
        assert!(tp_wanted(true, false, true, 1, 11, 10, 100));
        assert!(tp_wanted(true, false, true, 1, 99, 10, 100));
        assert!(!tp_wanted(true, false, true, 1, 100, 10, 100), "no room for the readout");
        assert!(!tp_wanted(true, false, true, 0, 11, 10, 100), "no lanes is not one lane");
    }

    #[test]
    fn todays_offer_is_for_text_on_a_single_lane() {
        use crate::verified::{tp_may_offer, tp_wanted};
        for flag in [false, true] {
            for ended in [false, true] {
                for lanes in 0..=9 {
                    assert!(!tp_may_offer(flag, true, ended, lanes), "media");
                    assert!(!tp_wanted(flag, true, ended, lanes, 11, 10, 100), "media");
                    assert_eq!(tp_may_offer(flag, false, ended, lanes), flag && ended && lanes == 1, "lanes {lanes}");
                }
            }
        }
    }
}
