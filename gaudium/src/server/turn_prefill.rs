//! Turn prefill (`--turn-prefill`): after a reply, the server reads the opening of the
//! conversation's next turn ahead while the card is idle.
//!
//! The engine never takes over rows that decode wrote (`engine/prefix_cache.rs`): the next request
//! of a conversation would prefill the whole previous reply again before its own message. Here,
//! once the reply is written, the server renders the conversation as the next request will render
//! it (the request's messages, then the reply as the assistant message, then a placeholder for the
//! next message: a user message, or the tool result after a tool call), cuts the text where the
//! placeholder starts, and leaves those tokens pending ([`Ahead`]). Once no request has run or waited
//! for [`PAUSE`], the engine reads them ([`GenEngine::read_ahead`](crate::engine::GenEngine::read_ahead))
//! as an ordinary prompt of one generated token (the token is dropped), up to the last position a
//! later prompt can go on from. Its prefill keeps the prefix positions a cold prefill keeps, so the
//! next request resumes from them by the ordinary prefix rules: it gets the same rows as a cold
//! prefill of its prompt, and its tokens are those of a run without the feature. A request that
//! arrives while the prefill runs stops it behind the prompt block at work; the blocks done stay
//! usable, and the rest is read in a later pause.
//!
//! A reply's opening comes only once its client has all of the reply, which may be long after the card was
//! free for others: [`offer`] leaves nothing behind when another conversation has the lane by then.
//!
//! Reading ahead takes no memory, and nothing of another conversation: only the lane that holds the
//! conversation reads for it, and the rows go to host memory, a file or a parking slot no sooner than
//! a request brings them (`prefix_cache::Reuse::Ahead`). What was read, used and thrown away is counted
//! ([`Counts`]).
//!
//! Not read ahead: requests with images, videos or audio, or `cache_prompt: false`, and chats that are
//! steered: whose last request did not run without steering from start to end ([`Steer`]). The opening is
//! read without steering, so a next request that is steered goes on from none of it
//! (`prefix_cache::Reuse::Asked`). Nor do the graph engines with several lanes read ahead: only Direct ones
//! find the lane of a conversation again ([`finds_the_lane`]). [`left_out`] says so when the server starts.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use super::outparse::OutputParser;
use super::{prepare_prompt, refused_prompts, AppState, Lifecycle, RegisteredModel};
use crate::engine::qwen3::prefix_cache::PrefixStats;
use crate::json::{self, JsonValue};
use crate::signals::LoadStop;
use crate::steer::{Ask, Steering};
use crate::verified::{pc_anchor_tiles, tp_fits, tp_starts};

/// The text the next message is rendered as while the opening is cut: private-use characters,
/// which no template rewrites and no client sends.
pub(super) const MARK: &str = "\u{E000}gaudium-next-turn\u{E001}";

/// How long no request may have run or waited before the card reads ahead: a client that answers at once,
/// as an agent does with a tool's result, never waits for it.
pub(super) const PAUSE: Duration = Duration::from_millis(500);

/// Tokens behind the last position a prompt goes on from: with one fewer it would be the one before.
const TAIL: usize = 9;

/// What a request has to do with steering, seen when it begins (the default: nothing).
#[derive(Default)]
pub(super) struct Steer {
    /// The model's steering, where it has one.
    of: Option<Arc<Steering>>,
    /// What the request names itself.
    ask: Option<Ask>,
    /// It begins with steering on, and how often the server's control had changed by then.
    on: bool,
    version: u64,
}

impl Steer {
    pub fn new(of: Option<Arc<Steering>>, ask: Option<Ask>) -> Self {
        // (the version first: a change in between then counts as one behind the request's start)
        let version = of.as_ref().map_or(0, |st| st.version());
        let on = of.as_ref().is_some_and(|st| ask.and_then(|a| a.enabled).unwrap_or_else(|| st.control().enabled));
        Self { of, ask, on, version }
    }

    /// Whether it ran without steering up to now. A request that names nothing follows the server's control.
    // TODO(rusty-bends-overhaul): never for a request that any run or step of was steered.
    fn off(&self) -> bool {
        !self.on && (self.ask.is_some() || self.of.as_ref().is_none_or(|st| st.version() == self.version))
    }

    /// Whether a next request that names what this one did would be steered now.
    fn on_next(&self) -> bool {
        self.ask.is_none() && self.of.as_ref().is_some_and(|st| st.control().enabled)
    }
}

/// A conversation whose next turn is read ahead.
pub(super) struct Ahead {
    pub idx: usize,
    /// The prompt of its last request: the lane that got it holds the conversation.
    pub last: Vec<i32>,
    /// The next turn's opening.
    pub ids: Vec<i32>,
    /// What is still to be read of it.
    pub pending: bool,
    /// The rows that were read ahead (none: equal).
    pub read: (u64, u64),
    /// Its last request's steering.
    pub steer: Steer,
}

impl Ahead {
    pub fn new(idx: usize, last: Vec<i32>, ids: Vec<i32>, steer: Steer) -> Self {
        Self { idx, last, ids, pending: true, read: (0, 0), steer }
    }

    /// Whether `prompt` is of the same conversation: it holds more of the opening than the last prompt
    /// does, or (another reply, or an edited one, is asked for) the last prompt but for its end.
    fn goes_on(&self, prompt: &[i32]) -> bool {
        shares(prompt, &self.ids) > shares(&self.last, &self.ids) || shares(prompt, &self.last) + TAIL >= self.last.len()
    }
}

/// Tokens that two prompts begin with alike.
fn shares(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The tokens read ahead since the server started. Each one read is used or thrown away in the end, or
/// still waits for its request.
#[derive(Default)]
pub(super) struct Counts {
    /// Openings of which something was read.
    openings: AtomicU64,
    read: AtomicU64,
    used: AtomicU64,
    unused: AtomicU64,
}

impl Counts {
    /// What becomes of the rows `read`, now that a request went on from row `reused`, or none ever will.
    // TODO(rusty-bends-overhaul): every token read ahead is counted as used or as thrown away once.
    fn settle(&self, read: (u64, u64), reused: u64) {
        let used = reused.min(read.1).saturating_sub(read.0);
        let unused = read.1 - read.0 - used;
        self.used.fetch_add(used, Ordering::Relaxed);
        self.unused.fetch_add(unused, Ordering::Relaxed);
        if read.1 > read.0 {
            eprintln!("[turn-prefill] {used} tokens read ahead were used, {unused} thrown away");
        }
    }
}

/// The server's turn prefill state: the conversations whose next turn is or was read ahead, the last one
/// at the end, and the flag that stops a running read.
#[derive(Default)]
pub(super) struct TurnPrefill {
    pub chats: Mutex<Vec<Ahead>>,
    /// Requests that have run, and times the card's rows went: with one lane an opening is of use only while
    /// no other came behind its own request (raised under the lock of `chats`).
    ran: AtomicU64,
    pub counts: Counts,
    /// [`PAUSE`] (none in the tests that wait for nothing).
    pub pause: Duration,
    /// Wakes [`spawn`]'s thread: an opening came, or the server stops.
    woken: (Mutex<bool>, Condvar),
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

    pub fn pausing(pause: Duration) -> Self {
        Self { pause, ..Self::default() }
    }

    /// Whether an opening waits to be read.
    pub fn pending(&self) -> bool {
        self.chats.lock().unwrap().iter().any(|c| c.pending)
    }

    /// The card's rows go.
    pub fn clear(&self) {
        let mut chats = self.chats.lock().unwrap();
        self.ran.fetch_add(1, Ordering::Relaxed);
        chats.drain(..).for_each(|c| self.lost(c));
    }

    /// What was read for `chat` is thrown away.
    fn lost(&self, chat: Ahead) {
        self.counts.settle(chat.read, 0);
    }

    /// A request of model `idx` has run, with this prompt from row `reused` on: nothing is read for its
    /// conversation any more, nor for any other whose rows it wrote over (with one lane: all). Called
    /// before the card can be idle again. A request that began with steering on used none of it.
    /// What [`Self::put`] is to know the request by.
    // TODO(rusty-bends-overhaul): with one lane no opening is read behind another conversation's request.
    pub fn ran(&self, idx: usize, lanes: usize, prompt: &[i32], reused: u64, steer: &Steer) -> u64 {
        let reused = if steer.on { 0 } else { reused };
        let mut chats = self.chats.lock().unwrap();
        if let Some(i) = chats.iter().rposition(|c| c.idx == idx && c.goes_on(prompt)) {
            self.counts.settle(chats.remove(i).read, reused);
        }
        if lanes == 1 {
            chats.extract_if(.., |c| c.idx == idx).for_each(|c| self.lost(c));
        }
        self.ran.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// `chat`, whose last request was the one `ran` names, is to be read ahead. No model has more of them
    /// than lanes.
    // TODO(rusty-bends-overhaul): with one lane an opening is left only while its own request is the last
    // that ran, however late its client took the reply.
    fn put(&self, chat: Ahead, lanes: usize, ran: u64) {
        let mut chats = self.chats.lock().unwrap();
        if lanes <= 1 && self.ran.load(Ordering::Relaxed) != ran {
            return;
        }
        let (idx, last) = (chat.idx, &chat.last);
        chats.extract_if(.., |c| c.idx == idx && c.last == *last).for_each(|c| self.lost(c));
        while chats.iter().filter(|c| c.idx == idx).count() >= lanes.max(1) {
            let oldest = chats.iter().position(|c| c.idx == idx).unwrap();
            self.lost(chats.remove(oldest));
        }
        chats.push(chat);
        drop(chats);
        *self.woken.0.lock().unwrap() = true;
        self.woken.1.notify_one();
    }

    /// The `turn_prefill` object of `/props`.
    pub fn json(&self) -> String {
        let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let c = &self.counts;
        let waiting: u64 = self.chats.lock().unwrap().iter().map(|c| c.read.1 - c.read.0).sum();
        format!(
            "{{\"openings\":{},\"read_tokens\":{},\"used_tokens\":{},\"unused_tokens\":{},\"waiting_tokens\":{waiting}}}",
            n(&c.openings), n(&c.read), n(&c.used), n(&c.unused),
        )
    }
}

/// Why nothing is read ahead for a model at all, or for which of its requests: a line for the log when
/// the server starts. The model's chats find their lane again, it is served with steering, and takes images
/// or audio.
fn left_out(id: &str, finds: bool, steered: bool, vision: bool, audio: bool) -> String {
    if !finds {
        return format!("[turn-prefill] {id}: nothing is read ahead, because it is served in several lanes and not by a Direct engine");
    }
    let media = match (vision, audio) {
        (false, false) => "",
        (true, false) => " Turns with images or videos are not.",
        (false, true) => " Turns with audio are not.",
        (true, true) => " Turns with images, videos or audio are not.",
    };
    let steering = if steered { " Chats that are steered are not." } else { "" };
    format!("[turn-prefill] {id}: the next turn is read ahead after a pause of {} ms.{media}{steering}", PAUSE.as_millis())
}

/// [`left_out`] of a served model.
pub(super) fn told(m: &RegisteredModel, direct: bool) -> String {
    let steered = crate::nic::options::get().steer_for(Some(&m.id)).is_some();
    left_out(&m.id, finds_the_lane(m.lanes, direct), steered, m.vision.is_some(), m.audio.is_some())
}

/// The thread that reads ahead once the pause is over. It ends when `stopping` says so.
pub(super) fn spawn(state: Arc<AppState>, stopping: impl Fn() -> bool + Send + 'static) -> std::io::Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new().name("turn-prefill".into()).spawn(move || {
        let turn = &state.turn;
        while !stopping() {
            let wait = if turn.pending() {
                // (behind the pause it also waits for the requests at work, which wake nobody)
                let left = turn.pause.saturating_sub(state.slot.lock().unwrap().last_activity.elapsed());
                if left.is_zero() {
                    state.idle_work();
                }
                left.max(Duration::from_millis(50))
            } else {
                Duration::from_secs(1)
            };
            let mut woken = turn.woken.0.lock().unwrap();
            if !*woken {
                woken = turn.woken.1.wait_timeout(woken, wait).unwrap().0;
            }
            *woken = false;
        }
    })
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
    Some((prompt.encode_until(&m.tokenizer, MARK)?, !prompt.media.is_empty()))
}

/// Whether an engine reads the next turn of a conversation in the lane that holds it: there is one, or the
/// engine is a Direct one, which looks for it.
fn finds_the_lane(lanes: usize, direct: bool) -> bool {
    lanes == 1 || direct
}

/// Whether a reply's next turn may be read ahead, before anything is rendered. `ended`: the reply ended
/// whole (not cancelled or failed); `media`: its request carried images, videos or audio; `keeps`: its
/// request lets later ones go on from it; `steer`: its steering.
// TODO(rusty-bends-overhaul): never without the flag.
fn may_offer(flag: bool, media: bool, ended: bool, keeps: bool, steer: &Steer) -> bool {
    flag && ended && keeps && !media && steer.off()
}

/// The rows of an opening of `n` tokens a later prompt can go on from, in tiles of `tile` (0: the engine
/// tells none, and all are read), and the tokens that are handed over for them.
// TODO(rusty-bends-overhaul): a prompt of so many tokens keeps the state behind those rows, and the tokens
// are not more than the opening's.
fn worth(n: usize, tile: u64) -> (u64, usize) {
    if tile == 0 {
        return (n as u64, n);
    }
    let rows = pc_anchor_tiles(n as u64, tile) * tile;
    (rows, (rows as usize + TAIL).min(n))
}

/// After a reply: leaves the next turn's opening pending. `last`: the prompt the engine got last; `ran`:
/// what [`TurnPrefill::ran`] gave for its request;
/// the rest as in [`may_offer`].
#[allow(clippy::too_many_arguments)]
pub(super) fn offer(
    state: &AppState,
    idx: usize,
    val: &JsonValue,
    parser: &OutputParser,
    ended: bool,
    last: Vec<i32>,
    media: bool,
    keeps: bool,
    steer: Steer,
    ran: u64,
) {
    let m = &state.models[idx];
    // decided before anything is rendered (with the feature off, nothing is)
    if !finds_the_lane(m.lanes, state.is_direct(idx)) || !may_offer(state.cfg.turn_prefill, media, ended, keeps, &steer) {
        return;
    }
    let Ok(reply) = json::parse_json(&super::assistant_message_json(parser)) else {
        return;
    };
    let first_call = parser.tool_calls().first().map(|c| c.id.as_str());
    let opening = next_turn_body(val, reply, first_call).and_then(|b| opening_ids(state.cfg.a2ui, m, &b));
    let Some((ids, false)) = opening else { return };
    if tp_fits(ids.len() as u64, shares(&last, &ids) as u64, m.max_ctx) {
        state.turn.put(Ahead::new(idx, last, ids, steer), m.lanes, ran);
    }
}

/// Reads the opening that came last when the card is idle on its model and the pause is over. Called with
/// the card's operation lock held, from `AppState::idle_work`.
pub(super) fn run(state: &AppState) {
    let turn = &state.turn;
    let (mut chat, mut engine, before) = {
        let mut s = state.slot.lock().unwrap();
        let mut chats = turn.chats.lock().unwrap();
        let ready = matches!(s.lifecycle, Lifecycle::Ready(_)) && s.engine.is_some();
        let at = chats.iter().rposition(|c| c.pending);
        let same = at.is_some_and(|i| s.resident_idx == Some(chats[i].idx));
        // requests waiting for the card, lane sessions that hold or wait for its turn (their
        // requests have left the waiting count already), and card operations waiting for its lock
        let waiting: u64 = s.waiting.iter().map(|&w| w as u64).sum::<u64>()
            + state.lanes.sessions()
            + state.embeds.sessions()
            + turn.blockers.load(Ordering::SeqCst);
        if !tp_starts(at.is_some(), same, ready, s.active_requests as u64, waiting)
            || s.last_activity.elapsed() < turn.pause
        {
            return;
        }
        let (Some(i), Some(engine)) = (at, s.engine.take()) else { return };
        // (a request that starts to wait from here on sets the flag again, under this lock)
        turn.cancel.store(false, Ordering::SeqCst);
        (chats.remove(i), engine, s.prefix)
    };
    chat.pending = false;
    let id = &state.models[chat.idx].id;
    let mut gen_err: Option<String> = None;
    let stats = engine.prefix_stats().unwrap_or_default();
    let (rows, tokens) = worth(chat.ids.len(), stats.tile);
    let ids = &chat.ids[..tokens];
    // (the next turn would begin with these rows)
    let known = refused_prompts::Known { model: chat.idx, ids, media: &[], audio: &[], steer: refused_prompts::steer(chat.steer.ask), body: &JsonValue::Null };
    // only an engine with prefix reuse keeps what the prefill writes, and only behind whole tiles
    let gains = stats.slots > 0 && rows > worth(shares(&chat.last, &chat.ids), stats.tile).0.max(chat.read.1);
    // (a chat that would be steered now has no use for it)
    if gains && !chat.steer.on_next() && state.refused_prompts.knows(&known).is_none() {
        // (what this load has: the first request may have come before it was there)
        let steering = super::insight::steering_of(state.insight_off(chat.idx).as_deref(), id);
        let off = steering.map(|_| crate::steer::Request::off());
        let t0 = Instant::now();
        match engine.read_ahead(&chat.last, ids, off, &turn.cancel) {
            Ok(Some(rep)) => {
                let now = engine.prefix_stats().unwrap_or_default();
                // (an engine that does not count its rows has read all of them, or says nothing)
                let read = match now.ahead_rows.saturating_sub(stats.ahead_rows) {
                    0 if stats.tile == 0 && !rep.stopped_by_cancel => tokens as u64 - rep.reused_tokens,
                    n => n,
                };
                let upto = (rep.reused_tokens + read).min(rows);
                let first = chat.read.1 == chat.read.0;
                if first {
                    chat.read = (rep.reused_tokens.min(upto), rep.reused_tokens.min(upto));
                }
                let more = upto.saturating_sub(chat.read.1);
                turn.counts.openings.fetch_add(u64::from(first && more > 0), Ordering::Relaxed);
                chat.read.1 += more;
                turn.counts.read.fetch_add(more, Ordering::Relaxed);
                chat.pending = rep.stopped_by_cancel;
                eprintln!(
                    "[turn-prefill] {id}: {more} tokens read ahead in {:.0} ms, up to row {upto} of {rows}{}",
                    t0.elapsed().as_secs_f64() * 1e3,
                    if rep.stopped_by_cancel { ", stopped for a request" } else { "" },
                );
            }
            // (another conversation has the lane)
            Ok(None) => {}
            Err(e) => {
                eprintln!("[turn-prefill] {id}: {e}");
                if crate::engine::direct_close::tells_broken_scores(&e) && !crate::engine::direct_close::tells_of_another(&e) {
                    let list = &state.refused_prompts;
                    let last = ids.len().saturating_sub(1)..ids.len();
                    list.note(&list.begin(u64::MAX, chat.idx, false), &known, refused_prompts::How { last, step: crate::engine::direct_close::refused_rows(&e), replied: false, fixed: true, own: crate::engine::direct_close::tells_own_scores(&e), doubt: crate::engine::direct_close::tells_of_doubt(&e) });
                }
                gen_err = Some(e);
            }
        }
    }
    if engine.is_poisoned() {
        turn.lost(chat);
        turn.clear();
        let why = gen_err.unwrap_or_else(|| {
            "engine stream drain failed during turn prefill; discarded".to_string()
        });
        let full_why = state.dispose_poisoned_engine(engine, why, false);
        eprintln!("[server] engine '{id}' poisoned during turn prefill: {full_why}");
        state.publish_engine_event();
        return;
    }
    let failed = gen_err.is_some();
    let mut s = state.slot.lock().unwrap();
    // (the last request stays the last one)
    s.prefix = engine.prefix_stats().map(|now| match before {
        Some(b) => PrefixStats { last_prompt_rows: b.last_prompt_rows, last_reused_rows: b.last_reused_rows, last_lcp: b.last_lcp, host: now.host.map(|h| h.with_last(b.host)), ..now },
        None => now,
    });
    s.engine = Some(engine);
    // (under the slot lock, so that it is there when a request that waits already has run: `TurnPrefill::ran`)
    if chat.pending || chat.read.1 > chat.read.0 && !failed {
        turn.chats.lock().unwrap().push(chat);
    } else {
        turn.lost(chat);
    }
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

    /// Tokens of a prompt that no other `salt` has.
    fn ids(n: usize, salt: i32) -> Vec<i32> {
        (0..n as i32).map(|i| i * 8 + salt).collect()
    }

    fn of(counts: &Counts) -> [u64; 2] {
        [&counts.used, &counts.unused].map(|c| c.load(Ordering::Relaxed))
    }

    #[test]
    fn only_a_whole_text_reply_that_may_be_reused_is_gone_on_from() {
        for i in 0..16 {
            let [flag, media, ended, keeps] = [1, 2, 4, 8].map(|b| i & b != 0);
            assert_eq!(may_offer(flag, media, ended, keeps, &Steer::default()), i == 1 + 4 + 8);
        }
    }

    /// Only a request without steering from its start to its end is gone on from, and what was read for it
    /// is thrown away by one with steering.
    #[test]
    fn a_change_of_the_steering_throws_away_what_was_read_ahead() {
        use crate::steer::{tests::file, Mode, SteerPatch};
        let st = Arc::new(Steering::new(SteerPatch::parse(&file(64, &[4], "")).unwrap()));
        let set = |on| st.set(&Ask { enabled: Some(on), mode: Some(Mode::Auto), alpha: None }).unwrap();
        let names = |on| Some(Ask { enabled: Some(on), ..Ask::default() });
        let of = |ask| Steer::new(Some(Arc::clone(&st)), ask);
        // the server's control when the request begins, whether it changes and back meanwhile, what the
        // request names; whether it ran without steering
        for (on, changes, ask, off) in [
            (false, false, None, true),
            (false, true, None, false),
            (true, false, None, false),
            (true, true, None, false),
            (false, true, names(false), true),
            (true, true, names(false), true),
            (false, false, names(true), false),
            (true, false, names(true), false),
        ] {
            set(on);
            let steer = of(ask);
            if changes {
                set(!on);
                set(on);
            }
            assert_eq!((steer.off(), may_offer(true, false, true, true, &steer)), (off, off), "{on} {changes} {ask:?}");
            assert_eq!(steer.on_next(), on && ask.is_none());
        }
        let (last, opening) = (ids(1_000, 1), [ids(1_000, 1), ids(700, 3)].concat());
        let next = [&opening[..], &ids(90, 4)].concat();
        for (on, ask, counts) in [(false, None, [1_024, 0]), (true, None, [0, 1_024]), (false, names(true), [0, 1_024]), (true, names(false), [1_024, 0])] {
            let turn = TurnPrefill::default();
            set(false);
            turn.put(Ahead { pending: false, read: (512, 1_536), ..Ahead::new(0, last.clone(), opening.clone(), of(None)) }, 1, turn.ran.load(Ordering::Relaxed));
            set(on);
            // (rows an earlier request with the same dose left are none of those)
            turn.ran(0, 1, &next, 1_536, &of(ask));
            assert_eq!((super::tests::of(&turn.counts), turn.chats.lock().unwrap().len()), (counts, 0), "{on} {ask:?}");
        }
    }

    #[test]
    fn an_opening_is_read_up_to_the_last_row_a_prompt_goes_on_from() {
        assert_eq!(worth(777, 0), (777, 777), "an engine that tells no tile");
        for tile in [256u64, 512] {
            for n in (0..3000).step_by(7).chain([519, 520, 521, 522, 1031, 1032, 1033]) {
                let (rows, tokens) = worth(n, tile);
                assert!(tokens <= n && rows <= tokens as u64 && rows.is_multiple_of(tile));
                assert_eq!((rows, tokens), worth(tokens, tile), "{n}: the prompt handed over keeps the same position");
                // one tile more has no place in it
                assert!(n as u64 <= rows + tile + TAIL as u64, "{n}: {rows}");
            }
        }
    }

    #[test]
    fn what_was_read_ahead_is_used_or_thrown_away_once() {
        let turn = TurnPrefill::default();
        let read = |last: &[i32], opening: &[i32], read| Ahead { pending: false, read, ..Ahead::new(0, last.to_vec(), opening.to_vec(), Steer::default()) };
        let (a, b) = (ids(1_000, 1), ids(900, 2));
        let next = |p: &[i32], salt| [p, &ids(700, salt)].concat();
        let (oa, ob) = (next(&a, 3), next(&b, 4));
        // two lanes: a turn of one chat leaves the other's
        turn.put(read(&a, &oa, (512, 1536)), 2, turn.ran.load(Ordering::Relaxed));
        turn.put(read(&b, &ob, (512, 1536)), 2, turn.ran.load(Ordering::Relaxed));
        turn.ran(0, 2, &next(&oa, 5), 1024, &Steer::default());
        assert_eq!((of(&turn.counts), turn.chats.lock().unwrap().len()), ([512, 512], 1));
        assert!(turn.json().contains("\"used_tokens\":512,\"unused_tokens\":512,\"waiting_tokens\":1024"), "{}", turn.json());
        // a chat nobody read ahead for, and another model's
        turn.ran(0, 2, &ids(400, 6), 0, &Steer::default());
        turn.ran(1, 1, &next(&ob, 5), 1536, &Steer::default());
        assert_eq!(of(&turn.counts), [512, 512]);
        // the last message sent again: nothing of the reply is used
        turn.ran(0, 2, &b, 512, &Steer::default());
        assert_eq!((of(&turn.counts), turn.chats.lock().unwrap().len()), ([512, 1536], 0));
        // no more of them than lanes, the oldest goes; the same chat's next one replaces it
        for (last, opening) in [(&a, &oa), (&b, &ob), (&b, &ob), (&oa, &ob)] {
            turn.put(read(last, opening, (0, 1)), 2, turn.ran.load(Ordering::Relaxed));
        }
        assert_eq!((of(&turn.counts), turn.chats.lock().unwrap().len()), ([512, 1538], 2));
        // with one lane every request writes over what was read, and a release of the card loses all
        turn.ran(0, 1, &ids(400, 6), 0, &Steer::default());
        assert_eq!((of(&turn.counts), turn.chats.lock().unwrap().len()), ([512, 1540], 0));
        turn.put(Ahead::new(0, a.clone(), oa.clone(), Steer::default()), 1, turn.ran.load(Ordering::Relaxed));
        assert!(turn.pending());
        turn.clear();
        assert!(!turn.pending() && of(&turn.counts) == [512, 1540]);
    }

    /// Turns of several chats in a random order on one card, whose clients take their replies at once or late,
    /// with whole turns of other chats in between, while the card reads ahead whenever it is idle. What it reads
    /// with one lane is always the next turn of the chat it holds, and every token read is counted once.
    #[test]
    fn a_reply_that_is_taken_late_leaves_nothing_to_read_over_another_chat() {
        for lanes in [1usize, 2] {
            let (turn, mut dice, mut held, mut late_ones) = (TurnPrefill::default(), 7u64, None, 0);
            let mut roll = |n: u64| {
                dice = dice.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                ((dice >> 33) % n) as usize
            };
            let mut chats: Vec<Vec<i32>> = (0..4).map(|c| ids(1_000, c)).collect();
            // (the chat, its last prompt and what `ran` gave: replies their clients have not taken whole yet)
            let mut untaken: Vec<(usize, Vec<i32>, u64)> = Vec::new();
            let mut read = 0;
            for i in 0..2_000 {
                if roll(2) == 0 {
                    let c = roll(4);
                    if untaken.iter().any(|u| u.0 == c) {
                        continue;
                    }
                    let prompt = [&chats[c][..], &ids(100, 5)].concat();
                    let seen = turn.ran(0, lanes, &prompt, chats[c].len() as u64 / 512 * 512, &Steer::default());
                    held = Some(c);
                    untaken.push((c, prompt, seen));
                }
                if !untaken.is_empty() && roll(3) > 0 {
                    let (c, last, seen) = untaken.remove(roll(untaken.len() as u64));
                    late_ones += usize::from(held != Some(c));
                    let opening = [&last[..], &ids(600, 6 + c as i32 % 2)].concat();
                    chats[c] = if opening.len() > 6_000 { ids(1_000, c as i32) } else { opening.clone() };
                    turn.put(Ahead::new(0, last, opening, Steer::default()), lanes, seen);
                }
                if roll(2) == 0 {
                    let mut waiting = turn.chats.lock().unwrap();
                    if let Some(chat) = waiting.iter_mut().rfind(|c| c.pending) {
                        assert!(lanes > 1 || held == Some(chat.last[0] as usize % 8), "turn {i}: chat {} is read over chat {held:?}", chat.last[0]);
                        (chat.pending, chat.read) = (false, (0, 512));
                        read += 512;
                        turn.counts.read.fetch_add(512, Ordering::Relaxed);
                    }
                    drop(waiting);
                }
                let waiting: u64 = turn.chats.lock().unwrap().iter().map(|c| c.read.1 - c.read.0).sum();
                assert_eq!(of(&turn.counts).iter().sum::<u64>() + waiting, read);
                assert!(turn.chats.lock().unwrap().len() <= lanes);
            }
            assert!(late_ones > 100 && read > 50 * 512, "{late_ones} late, {read} tokens read");
        }
    }

    #[test]
    fn the_server_says_at_the_start_what_it_does_not_read_ahead() {
        let all = left_out("m", true, true, true, true);
        assert!(all.contains("m: the next turn is read ahead") && all.ends_with("are not. Chats that are steered are not."), "{all}");
        assert!(left_out("m", false, true, true, true).ends_with("nothing is read ahead, because it is served in several lanes and not by a Direct engine"));
        assert_eq!([(1, false), (1, true), (2, true), (2, false), (0, false)].map(|(lanes, direct)| finds_the_lane(lanes, direct)), [true, true, true, false, false]);
        for (vision, audio, says) in [(false, false, "500 ms."), (true, false, "with images or videos are not."), (false, true, "with audio are not."), (true, true, "with images, videos or audio are not.")] {
            assert!(left_out("m", true, false, vision, audio).ends_with(says));
        }
    }
}
