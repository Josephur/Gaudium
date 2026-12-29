//! DFusion uses the normal server owner, queue and shutdown sequence.
use super::{
    direct::Comparison, engine_config_of, write_error, write_json, AppState, Conn, HttpRequest,
    Lifecycle, RegisteredModel, ServerConfig,
};
use crate::{dfusion::{Fit, Options, Origin, Runtime, Saved}, json};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

pub(super) fn spawn_idle_worker(
    state: &Arc<AppState>,
    stopping: impl Fn() -> bool + Send + 'static,
) -> Result<Option<crate::threads::JoinHandle<()>>, String> {
    if state.dfusion.is_none() {
        return Ok(None);
    }
    let state = Arc::clone(state);
    let builder = thread::Builder::new().name("gaudium-idle-dfusion".into());
    crate::threads::spawn_on(builder, move || {
        while !stopping() {
            if !state.idle_fusion_tick(&stopping) {
                thread::sleep(Duration::from_millis(200));
            }
        }
    })
        .map(Some)
        .map_err(|e| format!("start idle DFusion: {e}"))
}

pub(super) const ENABLE_FIELD: &str = "gaudium_dfusion";
pub(super) const CATEGORY_FIELD: &str = "gaudium_dfusion_category";

pub(super) fn selected(cfg: &ServerConfig, id: &str) -> bool {
    cfg.dfusion.as_ref().is_some_and(|o| o.off.is_none() && names(cfg, o, id))
}

/// Whether the file of `o` is meant for model `id`, attached or not.
fn names(cfg: &ServerConfig, o: &Options, id: &str) -> bool {
    o.model.as_deref().map_or(cfg.models.len() == 1, |k| k == id)
}

/// Why model `id` runs without the file named for it.
pub(super) fn off<'a>(cfg: &'a ServerConfig, id: &str) -> Option<&'a str> {
    cfg.dfusion.as_ref().filter(|o| names(cfg, o, id))?.off.as_deref()
}

/// Leaves out a file that does not fit the load its model is set to, and notes why. Only on a server whose
/// model screen can change the formats (`managed`): elsewhere the command line names both, and [`open`]
/// refuses what does not go together. A file chosen for this very start is taken or ends the trial.
// TODO(rusty-bends-overhaul): on a managed server no kept file ends a start, whatever it holds and whatever
// formats, drafter or cards its model has now; and a file is attached only to a load it fits.
pub(super) fn settle(cfg: &mut ServerConfig, managed: bool) -> Result<(), String> {
    if !managed && cfg.dfusion.as_ref().is_none_or(|o| o.origin != Origin::New) {
        return Ok(());
    }
    if let Some((id, why)) = leave_out_misfit(cfg)? {
        eprintln!("[server] DFusion is off for '{id}': {why}");
    }
    Ok(())
}

/// [`settle`] on a server with a registry, for a load that is only judged. Returns what it left out and why.
pub(super) fn leave_out_misfit(cfg: &mut ServerConfig) -> Result<Option<(String, String)>, String> {
    let Some(o) = cfg.dfusion.as_ref().filter(|o| cfg.mock_engine.is_none() && o.off.is_none()) else { return Ok(None) };
    let Some(id) = cfg.models.iter().map(|m| m.id.clone()).find(|id| names(cfg, o, id)) else { return Ok(None) };
    let load = match super::direct::load_as_run(cfg, &id) {
        None => return Ok(None),
        Some(Ok(load)) => Ok(load),
        Some(Err(why)) => {
            let mut without = cfg.clone();
            leave_out(&mut without, &why);
            // (settings that no load can have are refused with their own reason further on)
            if !matches!(super::direct::load_as_run(&without, &id), Some(Ok(_))) {
                return Ok(None);
            }
            Err(why)
        }
    };
    let fits = load.and_then(|(engine, cards)| {
        let file = Saved::read(&o.file, o)?;
        let fit = match fit(o.clone(), &engine, cards) {
            // (a load that has to measure its scales first is asked again after that)
            Err(_) if cards == 1 && crate::engine::first_scales::needed(&engine) => return Ok(()),
            fit => fit?,
        };
        file.map_or(Ok(()), |file| fit.check(&file))
    });
    let Err(why) = fits else { return Ok(None) };
    if o.origin == Origin::New {
        return Err(why);
    }
    leave_out(cfg, &why);
    Ok(Some((id, why)))
}

/// What a Direct load on `cards` cards asks of a file, or why it takes none.
pub(super) fn fit(options: Options, engine: &crate::engine::EngineConfig, cards: usize) -> Result<Fit, String> {
    if cards > 1 {
        return Err(ONE_CARD.into());
    }
    Runtime::fit(options, engine, true)
}

/// The options of a running server as the next start has them: its file is a kept one by then, also where it
/// was chosen for this start.
pub(super) fn keep(cfg: &mut ServerConfig) {
    if let Some(o) = cfg.dfusion.as_mut().filter(|o| o.origin == Origin::New) {
        o.origin = Origin::Kept;
    }
}

fn leave_out(cfg: &mut ServerConfig, why: &str) {
    if let Some(o) = &mut cfg.dfusion {
        o.off = Some(why.trim_end_matches('.').into());
    }
}

const ONE_CARD: &str = "DFusion trains on one card, not on several (--cards)";

// Background generation cannot wake a parked model. Report the applicable
// no-waiter deadline, without weakening the shared card's yield rules.
fn release_policy(cfg: &ServerConfig) -> (&'static str, u64) {
    match &cfg.card_queue {
        Some(c) => ("--idle-release", c.limits.release_s),
        None => ("--idle-park", cfg.idle_park_secs),
    }
}

pub(super) fn open(
    cfg: &ServerConfig,
    models: &[RegisteredModel],
    comparison: Option<&Comparison>,
    refused: &super::Refusals,
) -> Result<Option<(usize, Runtime)>, String> {
    let Some(options) = cfg.dfusion.clone().filter(|o| o.off.is_none()) else {
        return Ok(None);
    };
    let mut matches = models
        .iter()
        .enumerate()
        .filter(|(_, m)| selected(cfg, &m.id));
    let (idx, m) = matches
        .next()
        .ok_or("DFusion needs one served model. Select it with --dfusion-model ID")?;
    if matches.next().is_some() || m.is_embedding || cfg.mock_engine.is_some() {
        return Err("DFusion needs one unambiguous generation model".into());
    }
    if refused.contains_key(&m.id) {
        eprintln!("[server] DFusion is off: its model '{}' is not served", m.id);
        return Ok(None);
    }
    let (mut target, _) = engine_config_of(cfg, &m.id, &m.dir, m.max_ctx);
    if let Some(Comparison::Aliases(routes)) = comparison {
        if let Some(route) = routes.get(&m.id) {
            route.configure(&mut target)
        }
    }
    let direct = comparison.is_some_and(|c| c.direct_alias(&m.id));
    if !direct && comparison.is_some_and(|c| c.selects(&m.id)) {
        return Err("DFusion cannot use this Direct profile".into());
    }
    if m.cards > 1 {
        return Err(ONE_CARD.into());
    }
    if m.lanes > 1 {
        if !direct || target.spec.is_some() || target.lanes != m.lanes as u64 {
            return Err(
                "Parallel DFusion needs a native Direct K=0 batch owner without a draft checkpoint"
                    .into(),
            );
        }
        eprintln!("[server] DFusion training from Direct K=0 lanes. Resume on one lane to measure acceptance, validate and deploy the learned seed.");
    }
    let (flag, release) = release_policy(cfg);
    if options.modes.autonomous && release != 0 {
        let delay = options.idle_after.max(options.auto_after).as_secs();
        eprintln!("[server] DFusion lessons require {delay}s of quiet and a resident model. {flag} is {release}s. Parking stops background generation.");
    }
    let runtime = Runtime::open(options, &target, direct, m.tokenizer.clone())?;
    eprintln!(
        "[server] DFusion enabled for '{}' {}",
        m.id,
        runtime.status()
    );
    Ok(Some((idx, runtime)))
}

impl AppState {
    // Take this once at HTTP admission, before expensive media preparation,
    // tool discovery or a wait for the card. All choices reuse it.
    pub(super) fn fusion_admission(&self) -> Option<u64> {
        self.dfusion.as_ref().map(|(_, f)| f.admission_version())
    }
    pub(super) fn fusion_for(&self, idx: usize) -> Option<&Runtime> {
        self.dfusion
            .as_ref()
            .filter(|(i, _)| idx == *i)
            .map(|(_, f)| f)
    }
    pub(super) fn fusion_request<'s, 'r>(
        &'s self,
        idx: usize,
        val: &'r json::JsonValue,
        media: bool,
        admission: Option<u64>,
    ) -> Result<(Option<&'s Runtime>, crate::dfusion::Request<'r>), &'static str> {
        // A Direct owner can verify the reply without ever replaying the
        // image placeholders or retaining any part of the media prompt.
        let text_only = media && !self.is_direct(idx);
        let runtime = match val.get(ENABLE_FIELD) {
            Some(v) if v.as_bool() == Some(false) => None,
            Some(v) if v.as_bool() != Some(true) || self.fusion_for(idx).is_none() => {
                return Err("gaudium_dfusion needs a boolean and a configured model");
            }
            Some(_) if text_only => return Err("DFusion requires a text-only request"),
            None if text_only => None,
            _ => self.fusion_for(idx),
        };
        let category = match val.get(CATEGORY_FIELD) {
            None => None,
            Some(value) => Some(
                value
                    .as_str()
                    .filter(|key| runtime.is_some_and(|f| f.has_category(key)))
                    .ok_or("unknown DFusion category for this model or request")?,
            ),
        };
        Ok((runtime, crate::dfusion::Request { admission, ..crate::dfusion::Request::new(category, media) }))
    }
    pub(super) fn interrupt_fusion(&self) {
        if let Some((_, f)) = &self.dfusion {
            f.interrupt()
        }
    }
    pub(super) fn idle_fusion_tick(&self, stopping: &dyn Fn() -> bool) -> bool {
        let Some((idx, f)) = &self.dfusion else {
            return false;
        };
        if stopping() {
            return false;
        }
        let Ok(_owner) = self.card_op.try_lock() else {
            return false;
        };
        // Retry work a closing connection could not run while the card was busy.
        // Even a paused DFusion runtime must let prefill and host saves make progress.
        self.idle_work_locked();
        if !f.ready() {
            return false;
        }
        let (ours, external) = self.card.as_ref().map_or((true, false), |q| q.fusion_facts());
        let mut engine = {
            let mut slot = self.slot.lock().unwrap();
            let ready = slot.resident_idx == Some(*idx)
                && matches!(slot.lifecycle, Lifecycle::Ready(_))
                && slot.engine.is_some()
                && !slot.admin_parked;
            let waiting = slot.waiting.iter().sum();
            let turn = self.turn.pending();
            // TODO(rusty-bends-overhaul): an idle lesson borrows exactly one
            // ready slot only while no foreground ticket or card waiter exists.
            if !crate::verified::recipe_idle_starts(
                ready,
                slot.active_requests,
                waiting,
                self.lanes.sessions() + self.embeds.sessions(),
                self.turn.blockers.load(Ordering::SeqCst),
                slot.idle_due,
                turn,
                ours,
                external,
                stopping() || crate::signals::term_requested(),
                f.ready(),
            ) {
                return false;
            }
            f.arm_idle();
            slot.engine.take().unwrap()
        };
        let result = f.run_idle(engine.as_mut());
        if engine.is_poisoned() {
            let why = result
                .err()
                .unwrap_or_else(|| "unconfirmed stream drain in a DFusion background job".into());
            let message = self.dispose_poisoned_engine(engine, why, false);
            eprintln!("[server] DFusion engine retired: {message}");
            self.publish_engine_event();
            return false;
        }
        let prefix = engine.prefix_stats();
        let host = engine.host_tier_facts();
        let mut slot = self.slot.lock().unwrap();
        slot.engine = Some(engine);
        slot.prefix = prefix;
        slot.host_tier = host;
        slot.idle_due = self.host_cache.is_some();
        // Background work never extends the resident's user idle deadline.
        result.unwrap_or(false)
    }
}

fn request(req: &HttpRequest, runtime: &Runtime) -> Result<(), String> {
    if req.body.len() > 1024
        || !req.headers.get("content-type").is_some_and(|v| {
            v.split(';')
                .next()
                .is_some_and(|s| s.trim().eq_ignore_ascii_case("application/json"))
        })
    {
        return Err("DFusion expects a small application/json control message".into());
    }
    let body = json::parse_json_bytes(&req.body).map_err(|_| "invalid DFusion JSON")?;
    let fields = body.as_object().ok_or("expected a DFusion action object")?;
    if fields.iter().enumerate().any(|(i, (k, v))| {
        !matches!(k.as_str(), "action" | "value")
            || v.as_str().is_none()
            || fields[..i].iter().any(|(prev, _)| prev == k)
    }) {
        return Err(
            "DFusion controls accept only a string action and optional string value".into(),
        );
    }
    let action = body
        .get("action")
        .and_then(|v| v.as_str())
        .ok_or("missing DFusion action")?;
    let value = body.get("value").and_then(|v| v.as_str());
    if value.is_some() != matches!(action, "lock" | "modes" | "threshold" | "discovery") {
        return Err("only modes, lock, threshold and discovery require a value".into());
    }
    runtime.control(action, value)
}

pub(super) fn handle(state: &AppState, req: &HttpRequest, loopback: bool, stream: &mut Conn) {
    let Some((idx, runtime)) = &state.dfusion else {
        if req.method == "GET" {
            write_json(stream, 200, r#"{"enabled":false}"#)
        } else {
            write_error(
                stream,
                409,
                "invalid_request_error",
                "DFusion is not configured",
            )
        }
        return;
    };
    // The normal route gate has already checked the configured API key.
    // An unauthenticated control must come from loopback, never a remote
    // browser origin. No request can change the checkpoint or source grants.
    let can_control = (loopback || state.cfg.api_key.is_some() || super::registry::trusted_browser(req, stream))
        && req
            .headers
            .get("sec-fetch-site")
            .is_none_or(|v| matches!(v.as_str(), "same-origin" | "none"));
    if req.method == "POST" {
        if !can_control {
            write_error(
                stream,
                403,
                "permission_error",
                "DFusion controls are unavailable from this connection",
            );
            return;
        }
        if let Err(e) = request(req, runtime) {
            write_error(stream, 400, "invalid_request_error", &e);
            return;
        }
    }
    let (policy, seconds) = release_policy(&state.cfg);
    let body = format!(
        r#"{{"enabled":true,"control":{},"model":{},"release_policy":"{}","idle_release_s":{},"state":{}}}"#,
        can_control,
        json::quote_json(&state.models[*idx].id),
        policy,
        seconds,
        runtime.status()
    );
    write_json(stream, 200, &body)
}
