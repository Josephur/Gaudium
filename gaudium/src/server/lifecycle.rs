//! `AppState` card lifecycle: loading, parking, switching, idle work, and teardown.

use super::*;

/// A load of the start ends with this when the card is for something else by then.
const GAVE_WAY: &str = "the card went to something else meanwhile";

impl AppState {
    /// Ensures `target_idx` is loaded and resident on Gaudi 2, cleanly parking any previous model.
    pub(super) fn ensure_loaded(&self, target_idx: usize, force_unpark: bool) -> Result<(), String> {
        self.ensure_loaded_with(target_idx, force_unpark, &|| false, &|| false)
    }

    /// Waiting for a queue grant and preparing a loaded engine have separate cancellation
    /// observations. TCP read-side EOF is used by the queue wait only.
    pub(super) fn ensure_loaded_with(
        &self,
        target_idx: usize,
        force_unpark: bool,
        wait_cancelled: &dyn Fn() -> bool,
        prepare_cancelled: &dyn Fn() -> bool,
    ) -> Result<(), String> {
        self.ensure_loaded_while(target_idx, force_unpark, wait_cancelled, prepare_cancelled, &|_| true)
    }

    /// `wanted`: asked under the slot lock once the card is this load's, before anything on it is touched. It must
    /// not lock the slot.
    pub(super) fn ensure_loaded_while(
        &self,
        target_idx: usize,
        force_unpark: bool,
        wait_cancelled: &dyn Fn() -> bool,
        prepare_cancelled: &dyn Fn() -> bool,
        wanted: &dyn Fn(&EngineSlot) -> bool,
    ) -> Result<(), String> {
        // TODO(rusty-bends-overhaul): a refused model never takes the card or stops another one.
        if let Some(why) = self.refusal(target_idx) {
            return Err(why.into());
        }
        let open = |cfg: &Qwen3Config| {
            let unedited;
            let cfg = if self.is_direct(target_idx) {
                unedited = self.edited(target_idx, cfg)?;
                &unedited
            } else {
                cfg
            };
            if let Some(selected) = &self.comparison {
                let id = &self.models[target_idx].id;
                match selected {
                    direct::Comparison::Direct(owner) => return owner.load(cfg),
                    direct::Comparison::DSpine {h6,nic,..} => {
                        #[cfg(all(target_os="linux",target_arch="x86_64"))]
                        return crate::engine::qwen3::direct::load(cfg,h6,nic.as_deref(),cfg.vision_max_patches>0);
                        #[cfg(not(all(target_os="linux",target_arch="x86_64")))]
                        {let _=(h6,nic);return Err("--q3-direct requires Linux x86-64".into())}
                    }
                    direct::Comparison::Aliases(routes) => {
                        #[cfg(test)]
                        if self.cfg.mock_engine.is_some() && routes.contains_key(id) {
                            if let Some(load) = self.cfg.per_model.iter()
                                .find(|(name, _)| name == id).and_then(|(_, o)| o.test_load)
                            {
                                return Ok(load(&self.models[target_idx], cfg));
                            }
                        }
                        if let Some(owner) = routes.get(id).filter(|_| self.cfg.mock_engine.is_none()) {
                            // The existing card_op guard already retired the old
                            // owner and checked the grant before reaching here.
                            return owner.load(cfg, self.card.as_deref().map(|queue| queue.config()));
                        }
                    }
                    direct::Comparison::WaveSteps => {}
                }
            }
            match self.cfg.mock_engine {
                Some(tok_s) => crate::engine::mock::MockEngine::load(cfg, tok_s)
                    .map(|e| Box::new(e) as Box<dyn GenEngine>),
                None => load_engine(cfg),
            }
        };
        let stopping = &crate::signals::term_requested;
        self.ensure_loaded_using_with_stop(target_idx, force_unpark, wait_cancelled, prepare_cancelled, stopping, wanted, |cfg| {
            // (inside the load: it reads the checkpoint's description, and every request comes by here)
            // a model that makes its own probes (`--mind-reader auto`) makes them at this load, in
            // the model's own chat form, before the first request can reach it
            let m = &self.models[target_idx];
            // "reasoning off" is the least reasoning the chat form can be asked for: the flag where
            // the template reads it or has an off level, else the lowest of its effort levels
            let least = m.chat.as_ref().map_or(crate::core::effort::OFF, |t| t.least_effort());
            let prompt = |text: &str, think: bool| {
                let switch = match (think, least) {
                    (false, level) if level != crate::core::effort::OFF => format!("\"reasoning_effort\":\"{level}\""),
                    _ => format!("\"chat_template_kwargs\":{{\"enable_thinking\":{think}}}"),
                };
                let body = crate::json::parse_json(&format!(
                    "{{\"messages\":[{{\"role\":\"user\",\"content\":{}}}],{switch}}}",
                    crate::json::quote_json(text)
                )).map_err(|e| format!("calibration prompt: {e}"))?;
                let rendered = render_prompt(m, &body)?;
                tokenize_prompt_with_media(m, &rendered, false, None).map(|(ids, _, _)| ids)
            };
            let chat = crate::engine::insight::calibrate::Chat {
                tokenizer: &m.tokenizer,
                prompt: &prompt,
                think_open: &m.format.think_open,
                think_close: &m.format.think_close,
                eos: &m.extra_eos_ids,
            };
            let chat = direct::makes_probes(&self.cfg, &m.id, self.is_direct(target_idx)).map(|()| &chat);
            crate::engine::insight::calibrate::load(Some(&m.id), cfg, chat, &open)
        })
    }

    /// `cfg` for a load of the Direct model `idx`: from the checkpoint, or from a folder with the edits
    /// of `--weight-patch` and of the live patch in use. The slot keeps that folder and what it is.
    // TODO(rusty-bends-overhaul): the selection the slot names is the one the loaded weights have.
    pub(super) fn edited(&self, idx: usize, cfg: &Qwen3Config) -> Result<Qwen3Config, String> {
        // (a load that measures the unedited model has no patches)
        let (live, ready) = match cfg.live_patches.is_empty() {
            true => Default::default(),
            false => {
                let weights = &mut self.slot.lock().unwrap().weight_selection;
                (weights.wanted(idx), weights.ready.take())
            }
        };
        let (cfg, view) = crate::weight_patch::view::direct(cfg, &live, ready)?;
        let mut s = self.slot.lock().unwrap();
        s.weight_selection.selection = live;
        s.weight_selection.view = view;
        Ok(cfg)
    }

    #[cfg(test)]
    pub(super) fn ensure_loaded_using(
        &self,
        target_idx: usize,
        force_unpark: bool,
        wait_cancelled: &dyn Fn() -> bool,
        prepare_cancelled: &dyn Fn() -> bool,
        load: impl FnOnce(&Qwen3Config) -> Result<Box<dyn GenEngine>, String>,
    ) -> Result<(), String> {
        self.ensure_loaded_using_with_stop(
            target_idx,
            force_unpark,
            wait_cancelled,
            prepare_cancelled,
            &crate::signals::term_requested,
            &|_| true,
            load,
        )
    }

    pub(super) fn ensure_loaded_using_with_stop(
        &self,
        target_idx: usize,
        force_unpark: bool,
        wait_cancelled: &dyn Fn() -> bool,
        prepare_cancelled: &dyn Fn() -> bool,
        prepare_stopping: &dyn Fn() -> bool,
        wanted: &dyn Fn(&EngineSlot) -> bool,
        load: impl FnOnce(&Qwen3Config) -> Result<Box<dyn GenEngine>, String>,
    ) -> Result<(), String> {
        // a batch request never loads a model or waits for the card: it runs on a resident one
        if batches::in_batch() {
            let s = self.slot.lock().unwrap();
            let ready = !s.admin_parked
                && matches!(s.lifecycle, Lifecycle::Ready(cur) if cur == target_idx)
                && s.engine.is_some();
            if !ready {
                drop(s);
                batches::defer();
                return Err("a batch request waits for its model to be resident".into());
            }
        }
        // a member of the card queue waits for its turn before it takes the card's operations; a
        // turn that went again in between (the idle rules, a park) is waited for once more
        let _claim = self.cancel_turn_prefill();
        let _want = self.card.as_ref().map(|cq| cq.want());
        let _op = loop {
            if let Some(cq) = &self.card {
                let ready = {
                    let s = self.slot.lock().unwrap();
                    if let Some(err) = &s.teardown_failed {
                        return Err(err.clone());
                    }
                    if s.admin_parked && !force_unpark {
                        return Err("engine is parked (card released); click Start or POST /gaudium/engine {\"action\":\"start\"} to resume".into());
                    }
                    matches!(s.lifecycle, Lifecycle::Ready(cur) if cur == target_idx)
                        && s.engine.is_some()
                };
                if force_unpark {
                    // (a load that is not wanted any more does not undo the park it gives way to)
                    if !ready && !wanted(&self.slot.lock().unwrap()) {
                        return Err(GAVE_WAY.into());
                    }
                    cq.set_parked(false);
                }
                if !ready {
                    cq.wait_turn(wait_cancelled)?;
                }
            }
            let op = self.card_op.lock().unwrap();
            // The comparison lease ends with this process. A client or admin
            // request waiting on the operation lock must not reopen the
            // device after shutdown has parked its owner.
            if self.comparison.is_some() && crate::signals::term_requested() {
                return Err("Qwen4 comparison server is shutting down".into());
            }
            if self.card.as_ref().map_or(true, |cq| cq.has_turn()) {
                break op;
            }
        };
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(images) = &self.images {
            if images.resident() && !wanted(&self.slot.lock().unwrap()) {
                return Err(GAVE_WAY.into());
            }
            if images.unload().map_err(|e| self.record_teardown_failure(&e))? && self.card.is_none() {
                card_queue::wait_device_free(&CardControl::from_env(), Duration::from_secs(15))
                    .map_err(|e| self.record_teardown_failure(&e))?;
            }
        }
        let need_drop_prev;
        let load_stop;
        {
            let mut s = self.slot.lock().unwrap();
            if let Some(err) = &s.teardown_failed {
                return Err(err.clone());
            }
            if s.admin_parked && !force_unpark {
                return Err("engine is parked (card released); click Start or POST /gaudium/engine {\"action\":\"start\"} to resume".into());
            }
            let disabled = s.disabled_taps.get(&target_idx).copied().unwrap_or_default();
            let weights = !self.is_direct(target_idx) || s.weight_selection.selection == s.weight_selection.wanted(target_idx);
            if weights && disabled == s.loaded_taps_off && matches!(s.lifecycle, Lifecycle::Ready(cur) if cur == target_idx)
                && s.engine.is_some()
            {
                s.last_activity = Instant::now();
                return Ok(());
            }
            if !wanted(&s) {
                return Err(GAVE_WAY.into());
            }
            if s.active_requests > 0 {
                s.switching_for = None;
                return Err("cannot switch resident model while a request is active".into());
            }
            need_drop_prev = s.engine.is_some();
            let by = s.loads.begin(target_idx, force_unpark);
            eprintln!("[server] loading model '{}', asked by {}", self.models[target_idx].id, by.words());
            if need_drop_prev {
                s.lifecycle = Lifecycle::Stopping;
                s.switching_for = Some(target_idx);
                s.detail = format!(
                    "releasing card before loading {}",
                    self.models[target_idx].id
                );
                s.since = Instant::now();
                // what the card holds for its conversation goes to host memory first
                if let Some(e) = s.engine.as_mut() {
                    e.before_release();
                }
                let prev_eng = s.engine.take().expect("need_drop_prev checked above");
                s.lifecycle = Lifecycle::Parked;
                s.hbm_bytes = None;
                s.facts = None;
                s.prefix_monitor = None;
                s.prefix = None;
                s.host_tier = None;
                drop(s);
                // the old model's release can take seconds: clients see the switch start now
                self.publish_engine_event();
                self.finish_engine_drop(prev_eng, "model switch")?;
                s = self.slot.lock().unwrap();
                if !is_backend_card_released(s.lifecycle.as_backend_state()) {
                    return Err("verified card-release invariant failed before switching model".into());
                }
            }
            if !can_switch_resident_model(s.active_requests, s.lifecycle.as_backend_state()) {
                return Err("verified single-resident guard refused card switch".into());
            }
            s.admin_parked = false;
            s.resident_idx = Some(target_idx);
            s.decode_recipes.clear();
            s.idle_due = false;
            self.turn.clear();
            // TODO(rusty-bends-overhaul): change tap selection only after the previous engine drains.
            s.loaded_taps_off = disabled;
            crate::nic::options::select_disabled(disabled);
            s.lifecycle = Lifecycle::Loading(target_idx);
            load_stop = {
                let mut stop = self.turn.load_stop.lock().unwrap();
                *stop = stop.next();
                stop.clone()
            };
            s.detail = format!("loading {} onto Gaudi 2", self.models[target_idx].id);
            s.since = Instant::now();
        }
        if need_drop_prev {
            crate::hostmem::trim_allocator_heap();
        }
        self.publish_engine_event();

        // a member of the queue opens the device only where the verified state machine says
        // (after the grant, or a reopen that keeps the lock) and only onto a free device
        let card_ready = match &self.card {
            Some(cq) => cq.reopen_if_held().and_then(|()| cq.begin_load()),
            None => {
                if need_drop_prev {
                    // Brief grace interval for the accelerator driver's post-release reset cycle.
                    thread::sleep(Duration::from_millis(1200));
                }
                Ok(())
            }
        };
        if let Err(e) = card_ready {
            if let Some(cq) = &self.card {
                cq.end_load(false);
            }
            let mut s = self.slot.lock().unwrap();
            s.lifecycle = Lifecycle::Failed(e.clone());
            s.switching_for = None;
            s.loads.end(&e);
            s.detail = format!("load refused: {e}");
            s.since = Instant::now();
            drop(s);
            self.publish_engine_event();
            return Err(e);
        }

        let m = &self.models[target_idx];
        let t0 = Instant::now();
        let (mut qcfg, drafter_dir) = engine_config_of(&self.cfg, &m.id, &m.dir, m.max_ctx);
        qcfg.live_patches = crate::weight_patch::options().live_for(&m.id);
        qcfg.weight_patch = crate::weight_patch::options().for_model(Some(&m.id));
        qcfg.q4_step_prefill = matches!(self.comparison, Some(direct::Comparison::WaveSteps));
        qcfg.host_cache = self.host_cache.clone();
        qcfg.cache_ram_asked = self.cfg.cache_ram_bytes.is_some();
        // Direct PLE comes first before default --cache-ram; reserve only an explicitly named --cache-ram budget.
        qcfg.ple_prefix_reserve = Some(if self.cfg.cache_ram_bytes.is_some() {
            match &self.host_cache {
                Some(c) => {
                    let st = c.stats();
                    st.budget_bytes.saturating_sub(st.held_bytes)
                }
                None => 0,
            }
        } else {
            0
        });
        if let Some(direct::Comparison::Aliases(routes)) = &self.comparison {
            if let Some(route) = routes.get(&m.id) {
                route.configure(&mut qcfg);
            }
        }

        // what this load leaves off of the features on the NIC cores (`nic::options::decide`)
        crate::nic::options::begin_load();
        let load_td = Arc::new(Mutex::new(None));
        qcfg.teardown_err = Some(Arc::clone(&load_td));
        qcfg.load_stop = load_stop;
        let eng = match load(&qcfg) {
            Ok(eng) => eng,
            Err(e) => {
                // a plan that does not fit says what the tower takes of it
                let e = match (&m.vision, e.contains("HBM")) {
                    (Some(v), true) => format!(
                        "{e} (this model is loaded with a vision tower for images of {} patches: a smaller --model-vision {}=<patches>, or =off, needs less device memory)",
                        v.max_patches, m.id
                    ),
                    _ => e,
                };
                let td = load_td.lock().unwrap().take();
                return Err(self.finish_failed_load(e, td, "load failed"));
            }
        };
        // A Direct worker has no Synapse recipes. The setting remains
        // unchanged for every Wave model, including the same checkpoint.
        let preparation = if self.is_direct(target_idx) {
            RecipePreparation::OnDemand
        } else {
            self.cfg.recipe_preparation
        };
        let jobs = match preparation {
            RecipePreparation::OnDemand => VecDeque::new(),
            RecipePreparation::Idle => eng.decode_recipes().into_iter().map(Into::into).collect(),
            RecipePreparation::Eager => {
                if let Err(e) = self.prepare_eager_recipes(
                    &*eng,
                    &m.id,
                    prepare_cancelled,
                    prepare_stopping,
                ) {
                    let td_handle = eng.teardown_status();
                    drop(eng);
                    let td = td_handle
                        .and_then(|slot| slot.lock().unwrap().take())
                        .or_else(|| load_td.lock().unwrap().take());
                    let e = match (&m.vision, e.contains("HBM")) {
                        (Some(v), true) => format!(
                            "{e} (this model is loaded with a vision tower for images of {} patches: a smaller --model-vision {}=<patches>, or =off, needs less device memory)",
                            v.max_patches, m.id
                        ),
                        _ => e,
                    };
                    return Err(self.finish_failed_load(e, td, "eager recipe preparation"));
                }
                VecDeque::new()
            }
        };
        let dt = t0.elapsed().as_secs_f64();
        let hbm = eng.hbm_bytes();
        let prefix = eng.prefix_stats();
        let prefix_monitor = eng.teardown_status()
            .and_then(crate::engine::nemochonk::runtime::scheduler::host::Monitor::for_load);
        let host_tier = eng.host_tier_facts();
        // what the readout says about this model comes from the engine that loaded it
        // (the stand-in of a Direct engine runs no format: it says the ones that were planned)
        let planned = (self.cfg.mock_engine.is_some() && self.is_direct(target_idx)).then(|| self.run_facts(target_idx));
        let facts = if let Some(planned) = planned { RunFacts { from_engine: true, hbm_bytes: Some(hbm), ..planned } } else { RunFacts {
            from_engine: true,
            fp8_weights: eng.spec().fp8_weights,
            fp8_moe_experts: eng.spec().fp8_moe_experts,
            lbf16_weights: eng.spec().lbf16_weights,
            lm_head: eng.spec().lm_head,
            moe_routed: eng.spec().moe_routed,
            moe_slots: eng.spec().moe_slots,
            kv_dtype: eng.spec().kv_dtype,
            fp8_values: self.is_direct(target_idx) && crate::engine::fp8_values(eng.spec()),
            indexer_kv_dtype: eng.spec().indexer_kv_dtype,
            drafter: eng.spec_info().map(|i| {
                DrafterFacts::from_engine(&i, drafter_dir.as_deref().and_then(dir_name))
            }),
            parts: eng.weight_parts(),
            vision: eng.vision_spec().is_some(),
            hbm_bytes: Some(hbm),
        } };
        let mut s = self.slot.lock().unwrap();
        if need_drop_prev {
            s.switches += 1;
            s.last_switch_s = Some(dt);
        }
        s.last_warmup_s = Some(dt);
        // (what the plan left off before the card was opened stays listed after the load)
        let mut off = crate::nic::options::load_notes();
        for u in self.comparison.as_ref().and_then(|c| c.options_off(&m.id)).unwrap_or_default() {
            if !off.iter().any(|n| n.flag == u.flag) {
                off.push(u.clone());
            }
        }
        s.insight_off[target_idx] = Some(off);
        if !self.is_direct(target_idx) {
            s.weight_selection.selection = Default::default();
            s.weight_selection.view = None;
        }
        s.engine = Some(eng);
        s.decode_recipes = jobs;
        s.resident_idx = Some(target_idx);
        s.lifecycle = Lifecycle::Ready(target_idx);
        s.switching_for = None;
        s.loads.end("");
        s.detail = format!("{} ready ({:.1}s init)", m.id, dt);
        s.since = Instant::now();
        s.last_activity = Instant::now();
        s.hbm_bytes = Some(hbm);
        s.facts = Some(facts);
        s.prefix = prefix;
        s.prefix_monitor = prefix_monitor;
        s.host_tier = host_tier;
        drop(s);
        crate::hostmem::trim_allocator_heap();
        if let Some(cq) = &self.card {
            cq.end_load(true);
        }
        self.publish_engine_event();
        self.turns.wake();
        if self.cfg.verbose {
            eprintln!("[server] model '{}' ready on Gaudi 2 in {:.2}s", m.id, dt);
        }
        Ok(())
    }

    pub(super) fn finish_failed_load(&self, e: String, td_err: Option<String>, context: &str) -> String {
        eprintln!("[server] {context}: {e}");
        if let Some(td) = td_err {
            let full = self.record_teardown_failure(&format!("{context} ({e}): {td}"));
            crate::hostmem::trim_allocator_heap();
            return full;
        }
        let mut s = self.slot.lock().unwrap();
        s.engine = None;
        s.weight_selection.view = None;
        s.facts = None;
        s.lifecycle = Lifecycle::Failed(e.clone());
        s.switching_for = None;
        s.loads.end(&e);
        s.detail = format!("load failed: {e}");
        s.since = Instant::now();
        drop(s);
        crate::hostmem::trim_allocator_heap();
        if let Some(cq) = &self.card {
            // the device is closed; a switch that stopped this load opens it next, in this turn
            cq.end_load(self.turn.keeps_the_turn());
        }
        self.publish_engine_event();
        self.turns.wake();
        e
    }

    /// Keeps the card closed until the server starts again, and returns what every request is told
    /// from now on.
    pub(super) fn record_teardown_failure(&self, why: &str) -> String {
        let full = format!("the card is closed after a fault; restart the server ({why})");
        {
            let mut s = self.held(&self.slot);
            s.teardown_failed = Some(full.clone());
            s.weight_selection.view = None;
            s.admin_parked = true;
            s.lifecycle = Lifecycle::Failed(full.clone());
            s.switching_for = None;
            s.loads.end(&full);
            s.detail = full.clone();
            s.since = Instant::now();
            s.hbm_bytes = None;
            s.facts = None;
            s.prefix_monitor = None;
            s.prefix = None;
            s.host_tier = None;
            s.resident_idx = None;
            s.idle_due = false;
            s.active_requests = 0;
        }
        if let Some(cq) = &self.card {
            cq.teardown_failed(&full);
        }
        self.fault_exit.card_closed(&self.cfg, why);
        self.publish_engine_event();
        self.turns.wake();
        full
    }

    /// Drops `eng`, checks any recorded device teardown status (`synStreamSynchronize`,
    /// `synDeviceRelease`, `synDestroy`), and blocks automatic card reuse when teardown failed.
    pub(super) fn finish_engine_drop(&self, eng: Box<dyn GenEngine>, context: &str) -> Result<(), String> {
        let td = eng.teardown_status();
        drop(eng);
        self.held(&self.slot).weight_selection.view = None;
        let err_opt = td.and_then(|m| self.held(&m).take());
        if let Some(err) = err_opt {
            let why = if err.contains(context) { err } else { format!("{context}: {err}") };
            return Err(self.record_teardown_failure(&why));
        }
        Ok(())
    }

    /// Disposes a poisoned engine, clears resident slot metadata while preserving `Lifecycle::Failed`,
    /// checks teardown status via [`Self::finish_engine_drop`], and releases any held card queue on
    /// clean teardown. Caller must hold `self.card_op`.
    pub(super) fn dispose_poisoned_engine(
        &self,
        engine: Box<dyn GenEngine>,
        why: String,
        dec_active: bool,
    ) -> String {
        {
            let mut s = self.slot.lock().unwrap();
            s.engine = None;
            s.lifecycle = Lifecycle::Failed(why.clone());
            s.switching_for = None;
            s.detail = format!("engine poisoned: {why}");
            s.since = Instant::now();
            s.hbm_bytes = None;
            s.prefix_monitor = None;
            s.prefix = None;
            s.host_tier = None;
            s.facts = None;
            s.resident_idx = None;
            s.idle_due = false;
            s.decode_recipes.clear();
            if dec_active {
                s.active_requests = s.active_requests.saturating_sub(1);
            } else {
                s.active_requests = 0;
            }
            s.last_activity = Instant::now();
        }
        match self.finish_engine_drop(engine, &why) {
            Ok(()) => {
                crate::hostmem::trim_allocator_heap();
                if let Some(cq) = &self.card {
                    cq.released_engine(&why);
                }
                self.turns.wake();
                why
            }
            Err(td_why) => {
                crate::hostmem::trim_allocator_heap();
                self.turns.wake();
                td_why
            }
        }
    }

    /// A card operation claims priority and stops a running turn prefill at its next tile.
    pub(super) fn cancel_turn_prefill(&self) -> turn_prefill::TurnBlock<'_> {
        self.interrupt_fusion();
        let _s = self.held(&self.slot);
        turn_prefill::TurnBlock::claim(&self.turn, false)
    }

    pub(super) fn idle_work(&self) {
        if let Ok(_op) = self.card_op.try_lock() {
            self.idle_work_locked();
        }
    }

    /// Hold the operation lock through both higher-priority idle tasks. The idle recipe
    /// worker retries this same work if a closing connection could not take the lock.
    pub(super) fn idle_work_locked(&self) {
        turn_prefill::run(self);
        if self.host_cache.is_none() {
            return;
        }
        let taken = {
            let mut s = self.slot.lock().unwrap();
            let ready = matches!(s.lifecycle, Lifecycle::Ready(_)) && s.engine.is_some();
            let starts = crate::verified::hc_idle_starts(s.idle_due, s.active_requests, ready);
            s.idle_due = crate::verified::hc_idle_left(s.idle_due, starts);
            if starts { s.engine.take() } else { None }
        };
        let Some(mut engine) = taken else { return };
        let waiting = || self.slot.lock().unwrap().waiting.iter().sum();
        engine.idle_work(&waiting);
        if engine.is_poisoned() {
            let _ = self.dispose_poisoned_engine(
                engine,
                "engine stream drain failed during idle work; discarded".to_string(),
                false,
            );
            self.publish_engine_event();
            return;
        }
        let host_tier = engine.host_tier_facts();
        let mut s = self.slot.lock().unwrap();
        s.engine = Some(engine);
        s.host_tier = host_tier;
    }

    /// Cleanly drains and releases `/dev/accel/accel0`.
    pub(super) fn park(&self, admin_parked: bool, reason: &str) -> Result<(), String> {
        // (the start does not take the card again behind it)
        self.held(&self.slot).loads.withdraw_start();
        // a load that runs now would be undone at once: it ends at its next boundary instead
        let stop = self.held(&self.turn.load_stop).claim();
        self.park_when(admin_parked, Some(stop), &|| Some(reason.to_string()))
    }

    /// Loads `idx` because the user picked it, not because a request needs it: a load of another
    /// model that no request waits for ends at its next boundary, and the server keeps its turn on
    /// the card for this one.
    // TODO(rusty-bends-overhaul): a model switch stops only a load no request waits for, and a
    // turn kept for it is used or given back.
    pub(super) fn switch_to(&self, idx: usize) -> Result<(), String> {
        if let Some(why) = self.refusal(idx) {
            return Err(why.into());
        }
        let stopped = {
            let s = self.slot.lock().unwrap();
            let unwanted = matches!(s.lifecycle, Lifecycle::Loading(cur)
                if cur != idx && s.waiting.get(cur).is_some_and(|n| *n == 0));
            if unwanted {
                self.turn.switches.fetch_add(1, Ordering::SeqCst);
                self.turn.load_stop.lock().unwrap().stop();
            }
            unwanted
        };
        let loaded = self.ensure_loaded(idx, true);
        if stopped {
            self.turn.switches.fetch_sub(1, Ordering::SeqCst);
            if loaded.is_err() {
                self.give_back_unused_turn();
            }
        }
        loaded
    }

    /// Whether an image model is on the card.
    pub(super) fn image_resident(&self) -> bool {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        return self.images.as_ref().is_some_and(|i| i.resident());
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        false
    }

    /// Gives the card back to its queue if the server holds it with no engine on it.
    pub(super) fn give_back_unused_turn(&self) {
        let _op = self.card_op.lock().unwrap();
        let empty = self.slot.lock().unwrap().engine.is_none() && !self.image_resident();
        if let Some(cq) = self.card.as_ref().filter(|cq| empty && cq.state() == CsState::CsHeld) {
            cq.released_engine("the model switch did not load");
        }
    }

    /// Releases the card if `why`, asked while no other card operation runs, gives a reason.
    /// `stop`: the caller's stop of a load that runs, held until the card is this call's.
    pub(super) fn park_when(
        &self,
        admin_parked: bool,
        stop: Option<crate::signals::LoadStopClaim>,
        why: &dyn Fn() -> Option<String>,
    ) -> Result<(), String> {
        let _claim = {
            let _s = self.held(&self.slot);
            self.interrupt_fusion();
            turn_prefill::TurnBlock::claim(&self.turn, true)
        };
        let _op = self.held(&self.card_op);
        drop(stop);
        let Some(reason) = why() else {
            return Ok(());
        };
        self.park_locked(admin_parked, &reason, false)
    }

    // TODO(rusty-bends-overhaul): under card_op, a switch keeps the ticket only after the previous opener drained.
    pub(super) fn park_locked(&self, admin_parked: bool, reason: &str, switching_to_image: bool) -> Result<(), String> {
        let mut s = self.held(&self.slot);
        if let Some(err) = s.teardown_failed.clone() {
            s.admin_parked = true;
            s.lifecycle = Lifecycle::Failed(err.clone());
            s.switching_for = None;
            s.detail = err.clone();
            s.since = Instant::now();
            return Err(err);
        }
        if !can_switch_resident_model(s.active_requests, BackendState::BeParked) {
            return Err("cannot release card while a request is active".into());
        }
        s.admin_parked = admin_parked;
        s.decode_recipes.clear();
        s.idle_due = false;
        self.turn.clear();
        let mut had_engine = false;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(images) = self.images.as_ref().filter(|i| !switching_to_image && (i.resident() || i.closed())) {
            drop(s);
            had_engine = images.unload().map_err(|e| self.record_teardown_failure(&e))?;
            s = self.held(&self.slot);
        }
        if let Some(mut e) = s.engine.take() {
            had_engine = true;
            s.lifecycle = Lifecycle::Stopping;
            s.detail = reason.to_string();
            s.since = Instant::now();
            // what the card holds for its conversation goes to host memory first, so the next
            // turn after the release does not prefill it again (not when the server is
            // stopping: the store goes with the process)
            if !crate::signals::term_requested() {
                e.before_release();
            }
            s.hbm_bytes = None;
            s.facts = None;
            s.prefix_monitor = None;
            s.prefix = None;
            s.host_tier = None;
            drop(s);
            self.finish_engine_drop(e, reason)?;
            s = self.held(&self.slot);
        }
        s.lifecycle = Lifecycle::Parked;
        s.switching_for = None;
        if !is_backend_card_released(s.lifecycle.as_backend_state()) {
            return Err("verified card-release invariant failed after parking".into());
        }
        s.detail = reason.to_string();
        s.since = Instant::now();
        drop(s);
        if had_engine {
            crate::hostmem::trim_allocator_heap();
        }
        if let Some(cq) = &self.card {
            if admin_parked {
                cq.set_parked(true);
            }
            // the lock goes back only once the device check passes (verified `cs_unlocks`)
            if had_engine && !switching_to_image {
                cq.released_engine(reason);
            }
        }
        self.publish_engine_event();
        self.turns.wake();
        if had_engine && self.cfg.verbose {
            eprintln!("[server] card released ({reason})");
        }
        Ok(())
    }
}
