//! `AppState` query, status, telemetry snapshot, model entry, and `/props` JSON builders.

use super::*;

impl AppState {
    pub(super) fn prefix_status(&self, model: Option<usize>) -> Option<String> {
        let s = self.slot.lock().unwrap();
        let Lifecycle::Ready(resident) = &s.lifecycle else { return None };
        if model.is_some_and(|idx| idx != *resident) {
            return None;
        }
        let prefix = s.prefix?;
        let monitor = s.prefix_monitor.as_ref().and_then(|m| m.snapshot());
        drop(s);
        Some(readout::prefix_json(&prefix, monitor, self.host_cache.as_ref().map(|c| c.stats())))
    }

    /// The idle rules' verdict now: `Some(why)` when the card is to be given back. `batch`: a
    /// batch request runs now, and the idle clock stood there before it (the request is neither
    /// activity nor a busy request to the rules).
    pub(super) fn idle_verdict(&self, batch: Option<Instant>) -> Option<String> {
        if self.cfg.idle_park_secs == 0 && self.card.is_none() {
            return None;
        }
        let embed_sessions = self.embeds.sessions();
        let (running, queued, hold, idle_s, lifecycle_state) = {
            let s = self.slot.lock().unwrap();
            let own = u64::from(batch.is_some());
            (
                s.active_requests.saturating_sub(own) + embed_sessions,
                // admitted requests that wait for their turn run next: busy, too (until the
                // max wait is due)
                s.waiting.iter().sum::<u64>(),
                s.hold,
                batch.unwrap_or(s.last_activity).elapsed().as_secs(),
                s.lifecycle.as_card_state(),
            )
        };
        match &self.card {
            // a member of the queue: the verified idle rules over what the queue shows
            Some(cq) => cq.idle_verdict(running, queued, hold, idle_s),
            None => {
                // outside the card queue the server cannot see who waits: release after the
                // idle time
                let limits = IdleLimits::release_only(self.cfg.idle_park_secs);
                let facts = IdleFacts {
                    active: running,
                    queued,
                    hold,
                    idle_s,
                    ..IdleFacts::default()
                };
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                let lifecycle_state = if self.images.as_ref().is_some_and(|i| i.resident()) { CsState::CsHeld } else { lifecycle_state };
                idle_releases(lifecycle_state, &facts, &limits)
                    .then(|| "idle auto-release (will reload on next chat)".to_string())
            }
        }
    }

    /// The card queue's oldest job has waited `--card-fair-max-wait`: no request starts until
    /// the card has gone back between two requests.
    pub(super) fn max_wait_due(&self) -> bool {
        let hold = self.slot.lock().unwrap().hold;
        self.card.as_ref().is_some_and(|cq| cq.max_wait_due(hold))
    }

    /// An interactive request waits for its turn. A batch's own request, waiting for its turn
    /// on the runner's behalf, is not one: counted, it would stop the very job it belongs to.
    // TODO(rusty-bends-overhaul): interactive_waiting iff the slot's waiting requests outnumber
    // the batch requests among them; a batch request never preempts its own job.
    pub(super) fn interactive_waiting(&self) -> bool {
        let s = self.slot.lock().unwrap();
        s.waiting.iter().sum::<u64>() > batches::own_waiting(self)
    }

    /// A batch request for `model` (`None`: the resident one) may start now: its model is
    /// resident and ready, nothing else runs or waits, and the idle rules keep the card. One for a
    /// model the server does not serve starts at once and ends with the handler's refusal.
    // TODO(rusty-bends-overhaul): a batch request starts only on a resident, idle, unparked engine,
    // or for a model whose requests the handler ends without the card.
    pub(super) fn batch_may_run(&self, model: Option<&str>) -> bool {
        let idx = match model.filter(|m| !m.is_empty()) {
            Some(name) => match self.model_named(name) {
                Some(i) => i,
                // the handler refuses it, without the card
                None => return true,
            },
            None => match self.slot.lock().unwrap().resident_idx {
                Some(i) => i,
                None => return false,
            },
        };
        if self.refusal(idx).is_some() {
            return true;
        }
        let ready = {
            let s = self.slot.lock().unwrap();
            s.teardown_failed.is_none()
                && !s.admin_parked
                && matches!(s.lifecycle, Lifecycle::Ready(cur) if cur == idx)
                && s.engine.is_some()
                && s.active_requests == 0
                && s.waiting.iter().sum::<u64>() == 0
        };
        ready && self.embeds.sessions() == 0 && self.idle_verdict(None).is_none()
    }

    /// Snapshot of the currently resident model and its active switch-hold deadline.
    pub(super) fn resident_state(&self) -> ResidentState {
        let s = self.slot.lock().unwrap();
        let Lifecycle::Ready(i) = s.lifecycle else {
            return ResidentState::unheld(None);
        };
        let hold = self.models.get(i).map_or(Duration::ZERO, |m| m.switch_hold);
        let hold_until = (!hold.is_zero())
            .then(|| s.since.checked_add(hold))
            .flatten();
        ResidentState {
            ready: Some(i),
            hold_until,
        }
    }

    /// The features on the NIC cores that model `idx`'s load (or pre-open multi-card Rule 8
    /// admission) left off (`None`: not decided yet).
    pub(super) fn insight_off(&self, idx: usize) -> Option<Vec<crate::nic::options::Unavailable>> {
        if let Some(loaded) = self.slot.lock().unwrap().insight_off.get(idx).cloned().flatten() {
            return Some(loaded);
        }
        let id = &self.models.get(idx)?.id;
        self.comparison
            .as_ref()
            .and_then(|c| c.options_off(id))
            .map(<[_]>::to_vec)
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn is_image_request(&self, body: &JsonValue) -> bool {
        self.images.as_ref().is_some_and(|images| body.get("model").and_then(JsonValue::as_str)
            .is_some_and(|id| images.ids().any(|i| i.eq_ignore_ascii_case(id))))
    }

    /// The model a chat request names: the resident one when it names none, the first one when
    /// it names one that is not served (clients send model names of their own).
    pub(super) fn find_model(&self, requested: Option<&str>) -> usize {
        let Some(name) = requested.filter(|s| !s.is_empty()) else {
            return self.slot.lock().unwrap().resident_idx.unwrap_or(0);
        };
        self.model_named(name).unwrap_or(0)
    }

    /// The served model of id `name` (an exact match first, then one that differs only in case);
    /// `None`: no served model has that id.
    pub(super) fn model_named(&self, name: &str) -> Option<usize> {
        self.models
            .iter()
            .position(|m| m.id == name)
            .or_else(|| {
                self.models
                    .iter()
                    .position(|m| m.id.eq_ignore_ascii_case(name))
            })
    }

    /// Why no load of this start's settings can serve model `idx`; `None`: nothing rules it out.
    pub(super) fn refusal(&self, idx: usize) -> Option<&str> {
        self.refused.get(&self.models[idx].id).map(String::as_str)
    }

    pub(super) fn publish_engine_event(&self) {
        let hello = self.hello_json();
        let eng = self.engine_status_json(true);
        self.hub.publish(hello);
        self.hub.publish(eng);
    }

    /// The drafter the configuration gives model `idx` ([`planned_drafter_of`]).
    pub(super) fn planned_drafter(&self, idx: usize) -> Option<(Option<PathBuf>, &'static str, Vec<u64>)> {
        planned_drafter_of(&self.cfg, &self.models[idx].id)
    }

    /// How model `idx` runs: read from its engine while it is resident, else what the
    /// configuration will load (`from_engine == false`).
    pub(super) fn run_facts(&self, idx: usize) -> RunFacts {
        {
            let s = self.slot.lock().unwrap();
            if let (Some(f), Lifecycle::Ready(r)) = (&s.facts, &s.lifecycle) {
                if *r == idx {
                    return f.clone();
                }
            }
        }
        let m = &self.models[idx];
        // the configured precision, else the engine's automatic one: FP8 graphs for a
        // block-FP8 checkpoint, and the checkpoint's own formats on a Direct engine
        let configured = self
            .cfg
            .per_model
            .iter()
            .find(|(id, _)| *id == m.id)
            .and_then(|(_, o)| o.precision)
            .unwrap_or(crate::engine::fp8_graph::WeightPrecision::Auto);
        let resolved_precision = {
            use crate::engine::fp8_graph::WeightPrecision as P;
            let direct = self.is_direct(idx);
            match configured {
                P::Auto if direct => P::Auto.of_checkpoint(&m.spec),
                P::Auto if m.spec.fp8_quantized => P::Fp8All,
                format => format,
            }
        };
        // A load that settles its formats part by part says them itself, as its start will
        // (a load its start refuses never runs: the words of its precision stand in).
        let own_formats = m.spec.nemochonk.as_deref().and_then(|nc| {
            use crate::engine::nemochonk::runtime::engine::formats_for_cards;
            let cards = self.cfg.per_model.iter().find(|(id, _)| *id == m.id).and_then(|(_, o)| o.cards.as_deref());
            let formats = self.comparison.as_ref().and_then(|c| c.nemo_formats(&m.id))
                .or_else(|| formats_for_cards(nc, configured, cards, m.ctx_budget.slots as u64).ok().map(|v| v.0))?;
            Some((formats.spec_flags(), formats.parts(m.spec.vocab).to_vec()))
        });
        let (flags, parts) = own_formats.unzip();
        let (fp8_weights, fp8_moe_experts) = flags.unwrap_or_else(|| resolved_precision.runs(m.spec.family));
        let fp8_moe_experts = fp8_moe_experts || (m.spec.family == ModelFamily::NemoChonk
            && resolved_precision == crate::engine::fp8_graph::WeightPrecision::HybridMoeFp8);
        let lbf16_weights = resolved_precision == crate::engine::fp8_graph::WeightPrecision::Lbf16;
        // the readout matrix the load will settle on (a request it refuses never loads)
        let lm_head = {
            let req = self
                .cfg
                .per_model
                .iter()
                .find(|(id, _)| *id == m.id)
                .and_then(|(_, o)| o.lm_head)
                .unwrap_or_default();
            let mut s = m.spec.clone();
            s.fp8_weights = fp8_weights;
            s.fp8_moe_experts = fp8_moe_experts;
            s.lbf16_weights = lbf16_weights;
            match crate::engine::lm_head::resolve(req, &mut s, false) {
                Ok(()) => s.lm_head,
                Err(_) => Default::default(),
            }
        };
        let (kv_asked, values, idx_asked) = self
            .cfg
            .per_model
            .iter()
            .find(|(id, _)| *id == m.id)
            .map_or((None, None, None), |(_, o)| (o.kv_dtype, o.kv_fp8_values, o.indexer_kv_dtype));
        let kv_default = m.spec.kv_dtype;
        let fp8_values = self.is_direct(idx) && {
            let kv_dtype = kv_asked.unwrap_or(kv_default);
            let spec = ModelSpec { fp8_weights, kv_dtype, is_embedding: m.spec.is_embedding || self.cfg.embeddings, ..m.spec.clone() };
            crate::engine::planned_fp8_values(spec, values)
        };
        RunFacts {
            from_engine: false,
            fp8_weights,
            fp8_moe_experts,
            lbf16_weights,
            lm_head,
            moe_routed: planned_moe_routed(
                &m.spec,
                self.cfg
                    .per_model
                    .iter()
                    .find(|(id, _)| *id == m.id)
                    .and_then(|(_, o)| o.moe_form)
                    .unwrap_or(crate::verified::IkMoeForm::IkMoeAuto),
            ),
            moe_slots: Default::default(),
            kv_dtype: kv_asked.unwrap_or(kv_default),
            fp8_values,
            indexer_kv_dtype: idx_asked.or(m.spec.indexer_kv_dtype),
            drafter: self.planned_drafter(idx).map(|(dir, kind, mut ks)| {
                let is_q4_dflash = m.spec.family == ModelFamily::Qwen4Moe && kind == "dflash2";
                let is_q4_mtp = m.spec.family == ModelFamily::Qwen4Moe && kind == "mtp";
                let direct = self.is_direct(idx);
                if is_q4_dflash && direct {
                    ks = vec![7, 3, 1];
                } else if is_q4_dflash {
                    ks = crate::engine::qwen4::Q4_DEFAULT_WIDTHS.to_vec();
                    crate::engine::qwen4::fit_wave_defaults(
                        &mut ks,
                        m.lanes,
                        fp8_moe_experts,
                        crate::mme::start::started().is_some_and(|s| s.buckets_requested),
                    );
                } else if is_q4_mtp {
                    ks = crate::engine::qwen4::Q4_MTP_DEFAULT_WIDTHS.to_vec();
                } else if direct && m.card_lanes() > 1 && m.spec.family == ModelFamily::Qwen35Dense {
                    direct::lanes_widths(&mut ks);
                }
                ks.sort_unstable_by(|a, b| b.cmp(a));
                DrafterFacts {
                    kind: kind.to_string(),
                    draft_k: ks,
                    samples: if direct {
                        matches!(m.spec.family, ModelFamily::Qwen35Dense | ModelFamily::Qwen4Moe | ModelFamily::MuseGlimmer | ModelFamily::NemoChonk)
                    } else {
                        !(is_q4_dflash || is_q4_mtp || kind == "dfusion")
                    },
                    tree: None,
                    matrix: formats::served(&m.id).and_then(|(c, _)| c.draft_fp8).map(|fp8| {
                        use crate::synapse::ffi::SynDataType::{Bf16, Fp8_143};
                        if fp8 { Fp8_143 } else { Bf16 }
                    }),
                    checkpoint: dir.as_deref().and_then(dir_name),
                }
            }),
            parts: parts.unwrap_or_default(),
            vision: m.vision.is_some(),
            hbm_bytes: None,
        }
    }

    /// Data types of model `idx`'s step graph under `facts` (built once per precision / form).
    pub(super) fn step_dtypes(
        &self,
        idx: usize,
        facts: &RunFacts,
    ) -> Option<crate::engine::qwen3_traffic::StepDtypes> {
        let key = (
            idx,
            facts.fp8_weights,
            facts.moe_routed,
            facts.kv_name(),
            format!(
                "{:?} {:?} {} {}",
                facts.moe_slots, facts.lm_head, facts.fp8_moe_experts, facts.lbf16_weights
            ),
        );
        if let Some(v) = self.dtypes.lock().unwrap().get(&key) {
            return v.clone();
        }
        let spec = readout::run_spec(&self.models[idx].spec, facts);
        // a graph description only; a shape the builders refuse yields no data types
        let v = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            crate::engine::qwen3_traffic::step_dtypes(&spec)
        }))
        .ok()
        .flatten();
        self.dtypes.lock().unwrap().insert(key, v.clone());
        v
    }

    pub(super) fn model_desc_with(&self, idx: usize, facts: &RunFacts) -> String {
        let m = &self.models[idx];
        let dt = self.step_dtypes(idx, facts);
        readout::model_desc_json(
            &m.id,
            &dir_name(&m.dir).unwrap_or_else(|| m.id.clone()),
            &m.spec,
            m.max_ctx,
            facts,
            dt.as_ref(),
        )
    }

    pub(super) fn engine_info_json(&self, idx: usize, startup_s: Option<f64>) -> String {
        let m = &self.models[idx];
        let facts = self.run_facts(idx);
        let desc = self.model_desc_with(idx, &facts);
        let (greedy, sampled, loaded, greedy_only) = readout::method_set(facts.drafter.as_ref());
        let selectable = readout::selectable_methods(facts.drafter.as_ref(), self.spec_off_ok(idx));
        let startup_str = startup_s
            .filter(|_| facts.from_engine)
            .map(|v| format!(",\"startup_s\":{v:.1}"))
            .unwrap_or_default();
        format!(
            "{{\"model\":{},\"precision\":{},\"n_ctx\":{},\"greedy\":{},\"sampled\":{},\
             \"methods\":{},\"greedy_only\":[{}],\"selectable\":{},\"speculative\":{},\"build\":{}{startup_str},\
             \"context_budget\":{{\"total\":{},\"slots\":{},\"per_slot\":{}}},\"model_desc\":{desc}}}",
            jq(&m.id),
            jq(readout::precision_word(&facts)),
            m.max_ctx,
            jq(&greedy),
            jq(&sampled),
            jq(&loaded),
            greedy_only
                .iter()
                .map(|g| jq(g))
                .collect::<Vec<_>>()
                .join(","),
            jq_list(&selectable),
            facts.drafter.is_some(),
            jq(&format!("gaudium-rust {}", crate::version())),
            m.ctx_budget.total,
            m.ctx_budget.slots,
            m.max_ctx,
        )
    }

    pub(super) fn hello_json(&self) -> String {
        let (res_idx, state_str, warmup_s) = {
            let s = self.slot.lock().unwrap();
            (
                s.resident_idx.unwrap_or(0),
                s.lifecycle.as_str(),
                s.last_warmup_s,
            )
        };
        let m = &self.models[res_idx];
        let facts = self.run_facts(res_idx);
        let info = self.engine_info_json(res_idx, warmup_s);
        let desc = self.model_desc_with(res_idx, &facts);
        let (greedy, sampled, loaded, greedy_only) = readout::method_set(facts.drafter.as_ref());
        let selectable = readout::selectable_methods(facts.drafter.as_ref(), self.spec_off_ok(res_idx));
        format!(
            "{{\"type\":\"hello\",\"backend\":\"engine\",\"model\":{},\"n_ctx\":{},\"vision\":{},\
             \"speculative\":{},\"logprobs\":{},\"precision\":{},\
             \"methods\":{{\"greedy\":{},\"sampled\":{},\"loaded\":{},\"greedy_only\":[{}],\"selectable\":{}}},\
             \"engine_info\":{info},\"model_desc\":{desc},\
             \"build\":{},\"supports_inject\":false,\"mock_card\":false,\
             \"state\":{},\"ui\":{{\"root\":\"gaudium\",\"gaudium\":\"/\",\"llama\":null}},\
             \"api\":{{\"events\":\"/gaudium/events\",\"live\":\"/gaudium/live\",\"observatory\":\"/gaudium/observatory\",\"waterfall\":\"/gaudium/waterfall\",\"engine\":\"/gaudium/engine\",\
             \"count_tokens\":\"/gaudium/count_tokens\",\"version\":1}}}}",
            jq(&m.id),
            m.max_ctx,
            facts.vision,
            facts.drafter.is_some(),
            self.host_readout(res_idx),
            jq(readout::precision_word(&facts)),
            jq(&greedy),
            jq(&sampled),
            jq(&loaded),
            greedy_only.iter().map(|g| jq(g)).collect::<Vec<_>>().join(","),
            jq_list(&selectable),
            jq(&format!("gaudium-rust {}", crate::version())),
            jq(state_str),
        )
    }

    pub(super) fn engine_status_json(&self, include_type: bool) -> String {
        // per-model facts first: `run_facts` takes the slot lock itself
        let per_model: Vec<(bool, &'static str, String, String, Vec<String>)> = (0..self.models.len())
            .map(|i| {
                let f = self.run_facts(i);
                let (g, smp, _, _) = readout::method_set(f.drafter.as_ref());
                let sel = readout::selectable_methods(f.drafter.as_ref(), self.spec_off_ok(i));
                (f.drafter.is_some(), readout::precision_word(&f), g, smp, sel)
            })
            .collect();
        let s = self.slot.lock().unwrap();
        let res_idx = s.resident_idx.unwrap_or(0);
        let state_for_s = s.since.elapsed().as_secs();
        let idle_for_s = s.last_activity.elapsed().as_secs();
        let active_reqs = s.active_requests;
        let waiting_total: u64 = s.waiting.iter().sum();
        let state_str = s.lifecycle.as_str();
        let detail = s.detail.clone();
        let hold = s.hold;
        let switch_hold_left_s = match s.lifecycle {
            Lifecycle::Ready(r) => {
                let hold = self.models.get(r).map_or(Duration::ZERO, |m| m.switch_hold);
                let rem = hold.saturating_sub(s.since.elapsed());
                u64::try_from(rem.as_millis().saturating_add(999) / 1000).unwrap_or(u64::MAX)
            }
            _ => 0,
        };
        let admin_parked = s.admin_parked;
        let load = s.loads.json(|i| self.models[i].id.clone());
        let switches = s.switches;
        let last_switch_s = s.last_switch_s;
        let last_warmup_s = s.last_warmup_s;
        let last_error = match &s.lifecycle {
            Lifecycle::Failed(err) => err.clone(),
            _ => String::new(),
        };
        let resident_id = self.models[res_idx].id.clone();
        let switching_to = match s.lifecycle {
            Lifecycle::Loading(idx) if Some(idx) != s.resident_idx => {
                Some(self.models[idx].id.clone())
            }
            Lifecycle::Stopping | Lifecycle::Parked | Lifecycle::Loading(_) => {
                s.switching_for.map(|idx| self.models[idx].id.clone())
            }
            _ => None,
        };
        let mut models_arr = String::from("[");
        for (i, m) in self.models.iter().enumerate() {
            if i > 0 {
                models_arr.push(',');
            }
            let mstate = match &s.lifecycle {
                Lifecycle::Ready(r) if *r == i => "ready",
                Lifecycle::Loading(r) if *r == i => "loading",
                Lifecycle::Failed(_) if s.resident_idx == Some(i) => "failed",
                _ => "parked",
            };
            let is_res = s.resident_idx == Some(i) && matches!(s.lifecycle, Lifecycle::Ready(_));
            models_arr.push_str(&format!(
                "{{\"id\":{},\"state\":{},\"resident\":{},\"running\":{},\"waiting\":{},\"n_ctx\":{},\"switch_hold_s\":{},\"vision\":{},\"speculative\":{},\"precision\":{},\"greedy\":{},\"sampled\":{},\"selectable\":{}}}",
                jq(&m.id),
                jq(mstate),
                is_res,
                if is_res { active_reqs } else { 0 },
                s.waiting.get(i).copied().unwrap_or(0),
                m.max_ctx,
                m.switch_hold.as_secs(),
                m.vision.is_some(),
                per_model[i].0,
                jq(per_model[i].1),
                jq(&per_model[i].2),
                jq(&per_model[i].3),
                jq_list(&per_model[i].4),
            ));
        }
        models_arr.push(']');
        drop(s);

        let info = self.engine_info_json(res_idx, last_warmup_s);
        // the mock engine (`--mock-engine`) never holds the card
        let mock = self.cfg.mock_engine.is_some();
        let mut state_str = state_str;
        let mut detail = detail;
        let holds = !mock && (state_str == "ready" || state_str == "loading");
        let owner = self
            .cfg
            .card_queue
            .as_ref()
            .map_or("server/gaudium-rust", |c| c.owner.as_str());
        let mut holder = if holds { Some(owner.to_string()) } else { None };
        // jobs that wait: this server's own requests, or (in the card queue) the other tickets
        let mut waiting_jobs = waiting_total;
        // a member of the card queue: where it stands there, and who has the card
        let mut card_queue = String::new();
        if let Some(cq) = &self.card {
            let q = cq.status(last_warmup_s);
            if let Some((st, d)) = q.show {
                state_str = st;
                detail = d;
            }
            holder = q.other_holder.or(q.holds.then(|| owner.to_string()));
            waiting_jobs = q.waiters;
            card_queue = format!(",\"card_queue\":{}", q.json);
        }
        let holder_str = jq(holder.as_deref().unwrap_or(""));
        let card_holder_str = holder.as_deref().map_or("null".into(), jq);
        let owner = jq(owner);
        let warmup_val = last_warmup_s
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "null".into());
        // the last measured start of this process; unknown (null) before the first one
        let expected_ready = warmup_val.clone();
        // outside the queue the only idle rule: release after `--idle-park` seconds idle
        let (yield_s, release_s) = match &self.cfg.card_queue {
            Some(c) => (c.limits.yield_s, c.limits.release_s),
            None => (self.cfg.idle_park_secs, self.cfg.idle_park_secs),
        };
        let idle_yield = if yield_s > 0 {
            format!("\"idle_yield_s\":{yield_s},")
        } else {
            String::new()
        };

        let busy_now = crate::live_report::current_busy();
        let busy_json = match &busy_now {
            Some((secs, what)) => format!("\"busy\":{},\"busy_for_s\":{secs},", jq(what)),
            None => "\"busy\":null,\"busy_for_s\":null,".into(),
        };

        let mut out = String::with_capacity(1024);
        out.push('{');
        if include_type {
            out.push_str("\"type\":\"engine\",");
        }
        // the card's power, temperature and utilization (`--card-telemetry`), when sampled
        if let Some(t) = telemetry::active() {
            out.push_str(&format!("\"telemetry\":{},", t.json()));
        }
        out.push_str(&format!(
            "\"available\":true,\"mock\":{mock},\"state\":{},\"detail\":{},\"state_for_s\":{},{busy_json}\
             \"holder\":{holder_str},\"owner\":{owner},\"waiting_jobs\":{waiting_jobs},\
             \"idle_s\":{idle_for_s},\"idle_for_s\":{idle_for_s},{idle_yield}\
             \"idle_release_s\":{},\"idle_park_s\":{},\
             \"expected_ready_s\":{expected_ready},\"last_warmup_s\":{warmup_val},\"last_start_to_ready_s\":{warmup_val},\
             \"last_error\":{},\"info\":{info},\
             \"hold\":{hold},\"switch_hold_left_s\":{switch_hold_left_s},\"admin_parked\":{admin_parked},\"running\":{active_reqs},\"residency\":\"swap\",\"resident\":{},\
             \"switching_to\":{},\"load\":{load},\"switches\":{switches},\"last_switch_s\":{},\"models\":{models_arr},\
             \"card\":{{\"owner\":{owner},\"holder\":{card_holder_str},\"waiting_jobs\":{waiting_jobs}}}{card_queue}}}",
            jq(state_str),
            jq(&detail),
            state_for_s,
            release_s,
            self.cfg.idle_park_secs,
            jq(&last_error),
            jq(&resident_id),
            switching_to.as_deref().map(jq).unwrap_or_else(|| "null".into()),
            last_switch_s
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "null".into()),
        ));
        out
    }

    /// Hands the event stream the launch waterfall's new frames (once: the hub sends them to
    /// every listener).
    pub(super) fn publish_waterfall(&self) {
        if crate::synapse::waterfall::pending() {
            let w = crate::synapse::waterfall::drain();
            if !w.frames.is_empty() {
                self.hub.publish(readout::waterfall_json(&w, Some("waterfall")));
            }
        }
    }

    pub(super) fn live_snapshot_json(&self) -> String {
        let (last_live, last_req) = {
            let s = self.slot.lock().unwrap();
            (s.last_live_json.clone(), s.last_request_json.clone())
        };
        let mut out = format!(
            "{{\"hello\":{},\"engine\":{}",
            self.hello_json(),
            self.engine_status_json(true),
        );
        if let Some(r) = last_req {
            out.push_str(&format!(",\"request\":{r}"));
        }
        if let Some(live) = last_live {
            out.push_str(&format!(",\"live\":{live}"));
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(images) = &self.images {
            out.push_str(&format!(",\"image_slots\":{}", images.slots()));
        }
        out.push_str(&format!(",\"seq\":{}}}", self.hub.last_seq()));
        out
    }

    /// The slots of the resident model: one per lane (`--parallel`), each with its state and its
    /// request, and what the model runs as.
    pub(super) fn slots_json(&self) -> String {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(images) = &self.images {
            let slots = images.slots();
            if slots != "[]" || images.resident() { return slots; }
        }
        let (active, idx) = {
            let s = self.slot.lock().unwrap();
            (s.active_requests, s.resident_idx.unwrap_or(0))
        };
        let m = &self.models[idx];
        let facts = self.run_facts(idx);
        let (greedy, sampled, _, _) = readout::method_set(facts.drafter.as_ref());
        let kv_cache = (!m.is_embedding && m.spec.n_full_attention_layers() > 0)
            .then(|| facts.kv_name());
        let view = if m.lanes > 1 {
            self.lanes.view(idx)
        } else {
            Vec::new()
        };
        let mut out = String::from("[");
        for lane in 0..m.lanes.max(1) {
            if lane > 0 {
                out.push(',');
            }
            let v = view.get(lane);
            let state = v.map_or(
                if m.lanes <= 1 && active > 0 {
                    "busy"
                } else {
                    "free"
                },
                |v| v.state,
            );
            let processing = if m.lanes > 1 {
                state != "free"
            } else {
                active > 0
            };
            let precision = match (m.spec.nemochonk.is_some(), facts.fp8_weights, facts.fp8_moe_experts) {
                (false, ..) => readout::precision_word(&facts),
                (true, false, false) => "bf16+mxfp4",
                (true, true, false) => "fp8+mxfp4",
                (true, false, true) => "bf16+fp8",
                (true, true, true) => "fp8+fp8",
            };
            let gd = m.gen_defaults;
            out.push_str(&format!(
                "{{\"id\":{lane},\"is_processing\":{processing},\"state\":{},\"model\":{},\"n_ctx\":{},\
                 \"speculative\":{},\"precision\":{},\"greedy\":{},\"sampled\":{},\"loaded\":{},\
                 \"params\":{{\"temperature\":{},\"top_k\":{},\"top_p\":{},\"min_p\":{}}}",
                jq(state),
                jq(&m.id),
                m.max_ctx,
                facts.drafter.is_some(),
                jq(precision),
                jq(&greedy),
                jq(&sampled),
                facts.from_engine,
                gd.temperature,
                gd.top_k,
                gd.top_p,
                gd.min_p,
            ));
            if let Some(name) = kv_cache {
                out.push_str(&format!(",\"kv_cache\":{}", jq(name)));
            }
            if let Some(nc) = m.spec.nemochonk.as_deref() {
                let dense = if facts.fp8_weights { "fp8" } else { "bf16" };
                let idx_keys = match facts.indexer_kv_dtype {
                    Some(d) => if crate::verified::kv_is_fp8(d) { "fp8" } else { "bf16" },
                    None => if nc.dsa.fp8_indexer { "fp8" } else { "bf16" },
                };
                let experts = if facts.fp8_moe_experts { "fp8" } else { "mxfp4" };
                out.push_str(&format!(
                    ",\"dense\":{},\"experts\":{},\"indexer_keys\":{},\"recurrent_state\":\"fp32\"{}",
                    jq(dense),
                    jq(experts),
                    jq(idx_keys),
                    facts.parts_member(),
                ));
            }
            if let Some(v) = v.filter(|v| v.job.is_some()) {
                out.push_str(&format!(
                    ",\"job\":{},\"prompt_tokens\":{},\"reused_tokens\":{},\"generated\":{}",
                    v.job.unwrap_or(0),
                    v.prompt_tokens,
                    v.reused,
                    v.generated
                ));
            }
            out.push('}');
        }
        out.push(']');
        out
    }

    /// Publishes a `request` event of request `job` and keeps it for `/gaudium/live` and as that
    /// request's newest event in the recent-requests table (`/gaudium/requests`).
    pub(super) fn publish_request(&self, job: u64, json: String) {
        self.recent.record(job, &json);
        self.slot.lock().unwrap().last_request_json = Some(json.clone());
        self.hub.publish(json);
    }

    pub(super) fn model_entry_json(&self, idx: usize) -> String {
        let m = &self.models[idx];
        let facts = self.run_facts(idx);
        let (greedy, sampled, _, _) = readout::method_set(facts.drafter.as_ref());
        let s = self.slot.lock().unwrap();
        let (status_val, resident) = match &s.lifecycle {
            Lifecycle::Ready(r) if *r == idx => ("loaded", true),
            Lifecycle::Loading(r) if *r == idx => ("loading", false),
            Lifecycle::Failed(_) if s.resident_idx == Some(idx) => ("failed", false),
            _ if self.refusal(idx).is_some() => ("failed", false),
            _ => ("unloaded", false),
        };
        drop(s);

        let n_ctx_train = m.n_ctx_train.map_or("null".to_string(), |n| n.to_string());
        let n_ctx_max = m.n_ctx_max.map_or("null".to_string(), |n| n.to_string());
        // both API shapes in one object: `object`, `owned_by` and `created` (OpenAI), `type`,
        // `display_name` and `created_at` (Messages); the two share `id` and clash nowhere
        let mut out = format!(
            "{{\"id\":{},\"object\":\"model\",\"owned_by\":\"gaudium\",\"created\":{MODEL_CREATED},\
             \"type\":\"model\",\"display_name\":{},\"created_at\":{},\
             \"context_length\":{},\"architecture\":{{\"input_modalities\":{}}},\
             \"meta\":{{\"n_ctx_train\":{n_ctx_train},\"n_ctx_max\":{n_ctx_max},\"speculative\":{},\"precision\":{},\
             \"greedy\":{},\"sampled\":{},\"family\":{},\"layers\":{},\"hidden\":{}",
            jq(&m.id),
            jq(&m.id),
            jq(MODEL_CREATED_AT),
            m.max_ctx,
            input_modalities_json(m),
            facts.drafter.is_some(),
            jq(readout::precision_word(&facts)),
            jq(&greedy),
            jq(&sampled),
            jq(&format!("{:?}", m.spec.family)),
            m.spec.n_layers,
            m.spec.hidden,
        );
        out.push_str(&format!(
            ",\"embedding\":{},\"pooling\":{}",
            m.is_embedding,
            jq(m.pooling.as_str())
        ));
        if !m.is_embedding {
            // the configured total, the slots it is split over and one slot's share
            // (`context_length` above is that share, the limit of one request)
            out.push_str(&format!(
                ",\"context_budget\":{{\"total\":{},\"slots\":{},\"per_slot\":{}}}",
                m.ctx_budget.total, m.ctx_budget.slots, m.max_ctx
            ));
        }
        if let Some(d) = &facts.drafter {
            out.push_str(&format!(",\"drafter\":{}", jq(&d.kind)));
        }
        out.push('}');
        if self.models.len() > 1 {
            out.push_str(&format!(
                ",\"status\":{{\"value\":{}}},\"resident\":{}",
                jq(status_val),
                resident
            ));
        }
        out.push('}');
        out
    }

    // A checkpoint may have a graph alias and a Direct batch alias. Only
    // advertise host-side controls when the selected worker returns rows.
    pub(super) fn host_readout(&self, idx: usize) -> bool {
        let m = &self.models[idx];
        if m.is_embedding {
            return false;
        }
        if let Some(readout) = self.comparison.as_ref().and_then(|c| c.host_readout(&m.id)) {
            return readout;
        }
        crate::engine::has_logprob_readout(m.spec.family, m.card_lanes())
    }

    pub(super) fn is_direct(&self, idx: usize) -> bool {
        self.comparison.as_ref().is_some_and(|owner| owner.direct_alias(&self.models[idx].id))
    }

    /// Whether the engine of model `idx` can run one request without its drafter
    /// (`gaudium_method: "0"`).
    pub(super) fn spec_off_ok(&self, idx: usize) -> bool {
        let m = &self.models[idx];
        crate::engine::spec_off_per_request(m.spec.family, m.card_lanes(), self.is_direct(idx))
    }

    /// The tokens a request of model `idx` bans for the model: its suppressed ones, where a
    /// Direct engine does not mask them on the card. The graph engines do not suppress tokens.
    pub(super) fn host_bans(&self, idx: usize) -> &[u32] {
        let m = &self.models[idx];
        if self.is_direct(idx) && !crate::engine::direct_masks_suppressed(m.spec.family) {
            &m.suppressed
        } else {
            &[]
        }
    }

    pub(super) fn offers_ghosts(&self, idx: usize) -> bool {
        self.cfg.ghost_drafts
            && (if self.is_direct(idx) {
                true
            } else {
                // a graph-path engine whose speculative steps report no drafts offers none
                crate::engine::option_support::honours(
                    self.models[idx].spec.family,
                    crate::engine::option_support::LoadOption::GhostDrafts,
                )
                .is_ok()
            })
            && (!self.is_direct(idx)
                || self.run_facts(idx).drafter.is_some()
                    && self
                        .comparison
                        .as_ref()
                        .is_some_and(|c| c.preview_worker(&self.models[idx].id)))
    }

    pub(super) fn props_json(&self, idx: usize, include_router: bool) -> String {
        let m = &self.models[idx];
        let speculative = self.run_facts(idx).drafter.is_some();
        let gd = m.gen_defaults;
        let (d_temp, d_top_k, d_top_p, d_min_p) = (gd.temperature, gd.top_k, gd.top_p, gd.min_p);
        // tools reach the model through its own chat template (or a segment chat protocol)
        let tools = m.qwen4_protocol
            || m.tekken_meta.is_some()
            || m.chat.as_ref().is_some_and(|t| t.supports_tools);
        // the reasoning-effort levels of the template (the verified plan keeps each of them), or
        // the protocol's own levels
        let (effort_on, effort_levels): (bool, Vec<&str>) = if m.qwen4_protocol {
            (true, chat::QWEN4_EFFORT_LEVELS.to_vec())
        } else if let Some(ref tm) = m.tekken_meta {
            match tm.reasoning_effort.as_ref() {
                Some(e) if !e.values.is_empty() => {
                    (true, e.values.iter().map(String::as_str).collect())
                }
                _ => (false, Vec::new()),
            }
        } else {
            let effort = m.chat.as_ref().map_or(EffortLevels::NONE, |t| t.effort);
            (effort.supported(), effort.advertised())
        };
        let effort_levels = format!(
            "[{}]",
            effort_levels.into_iter().map(jq).collect::<Vec<_>>().join(",")
        );
        let family = jq(template_family(m.spec.family));
        // what a request's images and videos must fit (the Web UI sizes its estimates by it)
        let vision = m.vision.is_some();
        let video = m.vision.as_ref().is_some_and(|v| v.spec.video.is_some());
        // what a request's audio clips must fit (the Web UI's recorder stops at the clip limit)
        let audio = m.audio.is_some();
        let audio_limits = match &m.audio {
            Some(a) => format!(
                "{{\"max_clip_s\":{},\"max_clip_tokens\":{},\"max_tokens\":{},\"rate\":{}}}",
                a.max_clip_s(),
                a.budget.clip_tokens,
                a.budget.request_tokens,
                crate::audio::RATE
            ),
            None => "null".into(),
        };
        let vision_limits = match &m.vision {
            Some(v) => format!(
                "{{\"max_patches\":{},\"max_tokens\":{},\"patch\":{},\"merge\":{},\"min_pixels\":{},\
                 \"max_pixels\":{},\"max_file_bytes\":{},\"max_items\":{},\"max_request_bytes\":{},\"video\":{}}}",
                v.max_patches,
                v.max_tokens,
                v.spec.patch,
                v.spec.merge,
                v.spec.min_pixels,
                v.spec.max_pixels,
                v.limits.max_bytes,
                v.limits.max_items,
                MAX_REQUEST_BODY_BYTES,
                match v.spec.video {
                    Some(x) => format!(
                        "{{\"fps\":{},\"min_frames\":{},\"max_frames\":{},\"min_pixels\":{},\"max_pixels\":{}}}",
                        x.fps, x.min_frames, x.max_frames, x.min_pixels, x.max_pixels
                    ),
                    None => "null".into(),
                },
            ),
            None => "null".into(),
        };
        let bos_token = m
            .chat
            .as_ref()
            .map(|t| t.token("bos_token"))
            .unwrap_or_else(|| if m.tekken_meta.is_some() { "<s>" } else { "" });
        let eos_token = m
            .chat
            .as_ref()
            .map(|t| t.token("eos_token"))
            .unwrap_or_else(|| if m.tekken_meta.is_some() { "</s>" } else { "<|im_end|>" });
        let mut out = format!(
            "{{\"default_generation_settings\":{{\"n_ctx\":{},\"params\":{{\"seed\":-1,\"temperature\":{d_temp},\
             \"top_k\":{d_top_k},\"top_p\":{d_top_p},\"min_p\":{d_min_p},\"max_tokens\":-1,\"n_predict\":-1,\"stream\":false,\
             \"timings_per_token\":false,\"reasoning_format\":\"auto\",\"speculative\":{speculative},\
             \"samplers\":[\"top_k\",\"top_p\",\"min_p\",\"temperature\"]}}}},\
             \"total_slots\":{},\"model_alias\":{},\"model_path\":{},\
             \"modalities\":{{\"vision\":{vision},\"audio\":{audio},\"video\":{video}}},\
             \"vision\":{vision_limits},\"audio\":{audio_limits},\
             \"endpoint_slots\":true,\"endpoint_props\":false,\"endpoint_metrics\":false,\"ui\":{},\
             \"ui_settings\":{{}},\"chat_template\":{family},\
             \"chat_template_caps\":{{\"supports_string_content\":true,\"supports_typed_content\":true,\
             \"supports_tools\":{tools},\"supports_tool_calls\":{tools},\"supports_parallel_tool_calls\":{tools},\
             \"supports_system_role\":true,\"supports_preserve_reasoning\":true,\"supports_reasoning_effort\":{effort_on},\
             \"supports_object_arguments\":false,\"reasoning_effort_levels\":{effort_levels}}},\
             \"bos_token\":{},\"eos_token\":{},\"build_info\":{},\"is_sleeping\":false,\
             \"cors_proxy_enabled\":{},\"a2ui\":{},\"xray\":{}",
            m.max_ctx,
            m.lanes.max(1),
            jq(&m.id),
            jq(&m.dir.display().to_string()),
            self.cfg.ui_dir.is_some(),
            jq(bos_token),
            jq(eos_token),
            jq(&format!("gaudium-rust {}", crate::version())),
            self.proxy.enabled(),
            a2ui::capabilities_json(self.cfg.a2ui, false),
            self.cfg.xray,
        );
        // the repetition guard as the server runs it (a request may set its own)
        out.push_str(&format!(",\"loop_guard\":{}", self.cfg.loop_guard.props_json()));
        if m.is_embedding {
            out.push_str(&format!(
                ",\"embedding\":true,\"pooling\":{},\"embed_batch\":{}",
                jq(m.pooling.as_str()),
                m.embed_batch
            ));
        }
        // (only a server with a feature on the NIC cores says so: nothing is added without one)
        weight_control::props(self, idx, &mut out);
        out.push_str(&insight::props_member(
            self.insight_off(idx).as_deref(),
            &self.models[idx].id,
            self.models[idx].spec.family,
            self.is_direct(idx),
        ));
        out.push_str(&crate::engine::option_support::props_member(self.insight_off(idx).as_deref()));
        // (only a server started with --ghost-drafts says so: nothing is added without it)
        out.push_str(&ghost::props_member(self.offers_ghosts(idx)));
        // what this model is and how it runs (the same description the event stream carries)
        out.push_str(&format!(
            ",\"model_desc\":{}",
            self.model_desc_with(idx, &self.run_facts(idx))
        ));
        // prefix reuse of this model's engine while it is on the card (null: not loaded, or an
        // engine that prefills every prompt whole)
        let prefix = self.prefix_status(Some(idx)).unwrap_or_else(|| "null".into());
        out.push_str(&format!(",\"prefix_cache\":{prefix}"));
        if self.cfg.turn_prefill {
            out.push_str(&format!(",\"turn_prefill\":{}", self.turn.json()));
        }
        // the host-RAM tier: what it holds for every model (null: off), and the resident
        // engine's measured rates while this model is on the card
        // (null too for a model whose engine keeps nothing in it)
        let takes_ram = self.is_direct(idx)
            || crate::engine::option_support::honours(
                self.models[idx].spec.family,
                crate::engine::option_support::LoadOption::CacheRam,
            )
            .is_ok();
        // (a Direct worker's prompts are in its own store, within this server's budget)
        let own = {
            let s = self.slot.lock().unwrap();
            s.prefix.filter(|_| matches!(&s.lifecycle, Lifecycle::Ready(r) if *r == idx)).and_then(|p| p.host)
        };
        let cache_ram = match (own, self.host_cache.as_ref().filter(|_| takes_ram)) {
            (Some(own), _) => {
                let (store, facts) = own.get();
                readout::cache_ram_json(&store, Some(&facts), None)
            }
            (None, Some(c)) => {
                let facts = {
                    let s = self.slot.lock().unwrap();
                    match (&s.lifecycle, s.host_tier) {
                        (Lifecycle::Ready(r), Some(f)) if *r == idx => Some(f),
                        _ => None,
                    }
                };
                let snapshots = (self.is_direct(idx) && self.models[idx].spec.family == ModelFamily::NemoChonk)
                    .then(|| c.snapshot_stats());
                readout::cache_ram_json(&c.stats(), facts.as_ref(), snapshots)
            }
            (None, None) => "null".to_string(),
        };
        out.push_str(&format!(",\"cache_ram\":{cache_ram}"));
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(images) = self.images.as_ref().filter(|_| include_router) {
            let data: Vec<_> = images.ids().filter_map(|id| images.entry(id)).collect();
            out.push_str(&format!(",\"data\":[{}]", data.join(",")));
        }
        if include_router && self.models.len() > 1 {
            out.push_str(",\"role\":\"router\",\"max_instances\":1,\"models_autoload\":true");
        }
        out.push('}');
        out
    }

}
