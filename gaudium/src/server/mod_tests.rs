//! Unit tests for server turn queue, sampler defaults, templates, and static path checks.

use super::{next_turn, TurnLimits, TurnWaiter};

#[test]
fn a_model_that_takes_no_draft_options_keeps_widths_within_its_block() {
    use super::widths_within_block;
    // a 16-row block drafts 15 tokens: the 31-wide step needs the options' lookup rows
    assert_eq!(widths_within_block(&[7, 15, 31], Some(16)), [7, 15]);
    assert_eq!(widths_within_block(&[7, 15], Some(16)), [7, 15]);
    // nothing left, or the block not known here: the list as given (the load reports it)
    assert_eq!(widths_within_block(&[31], Some(16)), [31]);
    assert_eq!(widths_within_block(&[7, 31], None), [7, 31]);
}
use std::time::{Duration, Instant};

#[test]
fn one_turn_prompts_render_through_the_model_template() {
    let d = std::env::temp_dir().join(format!("gaudium-oneturn-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let text = crate::model_text::ModelText::open(&d).unwrap();
    assert!(super::OneTurnTemplate::load(&text).unwrap().is_none());
    std::fs::write(
        d.join("chat_template.jinja"),
        "{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}think={{ enable_thinking | default('unset') }}",
    )
    .unwrap();
    let t = super::OneTurnTemplate::load(&text).unwrap().unwrap();
    assert_eq!(t.render("Hi \"x\"", None, true).unwrap(), "[user:Hi \"x\"]think=unset");
    assert_eq!(
        t.render("Hi", Some("Be brief."), false).unwrap(),
        "[system:Be brief.][user:Hi]think=False"
    );
    let _ = std::fs::remove_dir_all(&d);
}

fn waiters(models: &[usize], now: Instant) -> Vec<TurnWaiter> {
    models
        .iter()
        .enumerate()
        .map(|(i, &model)| TurnWaiter {
            id: i as u64,
            model,
            since: now,
            skips: 0,
        })
        .collect()
}

#[test]
fn turn_queue_runs_the_loaded_model_first_within_its_limits() {
    let now = Instant::now();
    let lim = TurnLimits::default();
    let mut w = waiters(&[1, 0, 0], now);
    assert_eq!(
        next_turn(&w, Some(0), now, lim),
        Some(1),
        "the loaded model goes ahead"
    );
    assert_eq!(
        next_turn(&w, Some(1), now, lim),
        Some(0),
        "the oldest already matches"
    );
    assert_eq!(
        next_turn(&w, None, now, lim),
        Some(0),
        "nothing loaded: arrival order"
    );
    assert_eq!(
        next_turn(&w, Some(2), now, lim),
        Some(0),
        "no waiter for the loaded model"
    );
    w[0].skips = lim.max_skips;
    assert_eq!(
        next_turn(&w, Some(0), now, lim),
        Some(0),
        "passed over too often"
    );
    let mut w = waiters(&[1, 0], now);
    w[0].since = now - lim.max_wait - Duration::from_secs(1);
    assert_eq!(next_turn(&w, Some(0), now, lim), Some(0), "waited too long");
    w[0].since = now - lim.max_wait + Duration::from_secs(60);
    assert_eq!(
        next_turn(&w, Some(0), now, lim),
        Some(1),
        "inside the wait limit"
    );
    assert_eq!(next_turn(&[], Some(0), now, lim), None);
}

#[test]
fn lane_admissions_pass_over_older_waiters_until_one_is_due() {
    let q = TurnQueue::default();
    let lim = TurnLimits::default();
    let t0 = Instant::now();
    let later = |ms: u64| t0 + Duration::from_millis(ms);
    q.mu.lock().unwrap().waiting = waiters(&[1], t0);
    assert!(!q.blocks(later(5), lim), "a fresh waiter blocks nothing");
    // a request that arrived before the waiter does not pass it over
    q.passed_over(q.epoch);
    assert_eq!(q.mu.lock().unwrap().waiting[0].skips, 0);
    for k in 1..=lim.max_skips {
        q.passed_over(later(u64::from(k)));
    }
    assert_eq!(q.mu.lock().unwrap().waiting[0].skips, lim.max_skips);
    assert!(q.blocks(later(10), lim), "due: a younger request may not pass it over");
    assert!(
        !q.blocks(t0, lim),
        "a request that arrived with it (or before) is not blocked by it"
    );
    q.mu.lock().unwrap().waiting[0] = TurnWaiter {
        id: 0,
        model: 1,
        since: t0,
        skips: 0,
    };
    let mut st = q.mu.lock().unwrap();
    st.waiting[0].since = Instant::now() - lim.max_wait;
    let w0 = st.waiting[0].since;
    drop(st);
    assert!(q.blocks(Instant::now(), lim), "waited as long as the limit allows");
    assert!(!q.blocks(w0, lim));
    q.mu.lock().unwrap().waiting.clear();
    assert!(!q.blocks(later(10), lim), "nobody waits");
}

#[test]
fn a_due_waiter_behind_one_that_is_not_due_is_never_passed_over() {
    let now = Instant::now();
    let lim = TurnLimits::default();
    // a lane session queued again (model 0, no skips yet) stands before a waiter that is due
    let mut w = waiters(&[0, 1], now);
    w[1].skips = lim.max_skips;
    assert_eq!(next_turn(&w, Some(0), now, lim), Some(1), "the due waiter goes first");
    assert_eq!(next_turn(&w, None, now, lim), Some(1));
    w[1].skips = 0;
    assert_eq!(next_turn(&w, Some(1), now, lim), Some(1), "then the loaded model");
    assert_eq!(next_turn(&w, Some(2), now, lim), Some(0), "then arrival order");
    let q = TurnQueue::default();
    let t0 = Instant::now();
    {
        let mut st = q.mu.lock().unwrap();
        st.waiting = waiters(&[0, 1], t0);
        st.waiting[1].since = t0 + Duration::from_millis(5);
        st.waiting[1].skips = lim.max_skips;
    }
    assert!(q.blocks(t0 + Duration::from_millis(9), lim), "a due waiter second in line blocks");
    assert!(!q.blocks(t0 + Duration::from_millis(5), lim), "not a request as old as it");
}

// #263: past the max wait no turn starts and no lane session admits more, until the gate opens
#[test]
fn a_closed_gate_starts_no_turn_until_it_opens() {
    let q = std::sync::Arc::new(TurnQueue::default());
    let lim = TurnLimits::default();
    q.set_gate(true);
    assert!(q.blocks(Instant::now(), lim), "a lane session admits nothing more");
    let (tx, rx) = std::sync::mpsc::channel();
    let q2 = std::sync::Arc::clone(&q);
    let h = std::thread::spawn(move || {
        let turn = q2.acquire(0, || Some(0), || lim);
        tx.send(()).unwrap();
        drop(turn);
    });
    assert!(
        rx.recv_timeout(Duration::from_millis(300)).is_err(),
        "the card is free, yet the waiter waits behind the gate"
    );
    q.set_gate(false);
    rx.recv_timeout(Duration::from_secs(5)).expect("the open gate grants the turn");
    h.join().unwrap();
    assert!(!q.blocks(Instant::now(), lim));
}

#[test]
fn taking_the_turn_charges_only_the_waiters_that_arrived_first() {
    let q = TurnQueue::default();
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_millis(5);
    {
        let mut st = q.mu.lock().unwrap();
        st.waiting = waiters(&[1, 2], t0);
        st.waiting[1].since = t1;
        st.next_id = 2;
    }
    let lim = TurnLimits::default();
    // the loaded model's waiter arrives with the second one: it passes over the first only
    let turn = q.acquire_from(0, t1, || Some(0), || lim);
    {
        let st = q.mu.lock().unwrap();
        assert_eq!(st.waiting.iter().map(|w| w.skips).collect::<Vec<_>>(), vec![1, 0]);
    }
    drop(turn);
}

#[test]
fn a_lane_waiter_queued_from_an_earlier_arrival_takes_its_place_in_line() {
    let q = TurnQueue::default();
    let t0 = Instant::now();
    {
        let mut st = q.mu.lock().unwrap();
        st.waiting = waiters(&[1, 2], t0 + Duration::from_millis(10));
        st.waiting[1].since = t0 + Duration::from_millis(30);
        st.next_id = 2;
    }
    let lim = TurnLimits::default();
    // model 0 is loaded, so its waiter goes ahead; it stood between the two, so it passes
    // over only the one that arrived before it
    let turn = q.acquire_from(0, t0 + Duration::from_millis(20), || Some(0), || lim);
    {
        let st = q.mu.lock().unwrap();
        assert_eq!(st.waiting.iter().map(|w| w.model).collect::<Vec<_>>(), vec![1, 2]);
        assert_eq!(st.waiting.iter().map(|w| w.skips).collect::<Vec<_>>(), vec![1, 0]);
    }
    drop(turn);
}

#[test]
fn turn_limits_read_the_queue_settings_file() {
    let d = TurnLimits::default();
    assert_eq!(d.max_wait, Duration::from_secs(45 * 60));
    assert_eq!(d.max_skips, 3);
    let l = TurnLimits::parse(
        "# card queue\ngroup_max_wait_min = 10  # minutes\ngroup_max_skips=5\n",
    );
    assert_eq!(
        l,
        TurnLimits {
            max_wait: Duration::from_secs(600),
            max_skips: 5
        }
    );
    assert_eq!(
        TurnLimits::parse("group_max_wait_min=abc\nother=1\n"),
        d,
        "bad values keep defaults"
    );
    assert_eq!(TurnLimits::read(None), d);
}

#[test]
fn switch_hold_blocks_other_models_until_deadline_while_serving_resident_past_max_skips() {
    let now = Instant::now();
    let lim = TurnLimits::default();
    let hold_until = now + Duration::from_secs(90);
    let held = ResidentState {
        ready: Some(0),
        hold_until: Some(hold_until),
    };

    // Even a non-resident waiter past both max_skips and max_wait cannot swap during hold.
    let mut w_other = waiters(&[1], now);
    w_other[0].skips = lim.max_skips;
    w_other[0].since = now - lim.max_wait - Duration::from_secs(1);
    assert_eq!(next_turn_with_hold(&w_other, held, now, lim), None);

    // If a resident waiter arrives behind it, the resident waiter runs immediately.
    let mut both = waiters(&[1, 0], now);
    both[0].skips = lim.max_skips;
    both[0].since = now - lim.max_wait - Duration::from_secs(1);
    assert_eq!(next_turn_with_hold(&both, held, now, lim), Some(1));

    // Once the hold deadline expires, standard due-waiter priority resumes cleanly.
    assert_eq!(next_turn_with_hold(&both, held, hold_until, lim), Some(0));

    // Lane admission checks do not block the actively held model, and resume after expiry.
    let q = TurnQueue::default();
    {
        let mut st = q.mu.lock().unwrap();
        st.waiting = waiters(&[1], now);
        st.waiting[0].skips = lim.max_skips;
    }
    assert!(
        !q.blocks_for(0, now + Duration::from_millis(5), held, lim),
        "held model is not blocked by due waiters during its switch hold"
    );
    let expired = ResidentState {
        ready: Some(0),
        hold_until: Some(Instant::now() - Duration::from_millis(1)),
    };
    assert!(
        q.blocks_for(0, Instant::now(), expired, lim),
        "due waiter blocks admission once hold expires"
    );
}

#[test]
fn turn_queue_waits_for_switch_hold_and_serves_resident_during_hold() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let q = TurnQueue::default();
    let lim = TurnLimits::default();
    let start = Instant::now();
    let hold_until = start + Duration::from_millis(250);
    let res = || ResidentState {
        ready: Some(0),
        hold_until: Some(hold_until),
    };
    let waiter_entered = AtomicBool::new(false);

    std::thread::scope(|sc| {
        let other = sc.spawn(|| {
            waiter_entered.store(true, Ordering::Release);
            let turn = q
                .acquire_from_unless(1, start, res, || lim, || false)
                .unwrap();
            let elapsed = start.elapsed();
            drop(turn);
            elapsed
        });
        while q.mu.lock().unwrap().waiting.is_empty() {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(waiter_entered.load(Ordering::Acquire));

        // Exceed group_max_skips (3) while hold is active: all 5 resident turns run immediately.
        for _ in 0..5 {
            let turn = q
                .acquire_from_unless(0, Instant::now(), res, || lim, || false)
                .unwrap();
            drop(turn);
        }
        assert!(
            start.elapsed() < Duration::from_millis(200),
            "resident turns must not block behind non-resident waiter during hold"
        );

        let waited = other.join().unwrap();
        assert!(
            waited >= Duration::from_millis(230),
            "non-resident switched too early: {waited:?}"
        );
        assert!(
            waited < Duration::from_secs(2),
            "non-resident did not wake promptly after hold expiry: {waited:?}"
        );
    });
}

#[test]
fn turn_queue_cancels_waiter_during_switch_hold_without_waiting_for_expiry() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let q = TurnQueue::default();
    let lim = TurnLimits::default();
    let start = Instant::now();
    let hold_until = start + Duration::from_secs(10);
    let cancelled = AtomicBool::new(false);

    std::thread::scope(|sc| {
        let h = sc.spawn(|| {
            q.acquire_unless(
                1,
                || ResidentState {
                    ready: Some(0),
                    hold_until: Some(hold_until),
                },
                || lim,
                || cancelled.load(Ordering::Relaxed),
            )
            .is_none()
        });
        while q.mu.lock().unwrap().waiting.is_empty() {
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(30));
        cancelled.store(true, Ordering::Relaxed);
        q.wake();
        assert!(h.join().unwrap());
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "cancelled waiter must exit without waiting for 10s switch hold"
        );
    });
}

use super::*;

#[test]
fn sampler_defaults_come_from_generation_config() {
    let d = sampler_defaults_from_generation_config(
        SamplerDefaults::FALLBACK,
        r#"{"do_sample": true, "temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.02}"#,
    );
    assert_eq!(
        d,
        SamplerDefaults {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.02,
        }
    );
    // Missing or unusable keys keep the base values.
    let d = sampler_defaults_from_generation_config(
        SamplerDefaults::FALLBACK,
        r#"{"top_p": 7.0, "min_p": -0.5}"#,
    );
    assert_eq!(d, SamplerDefaults::FALLBACK);
    assert_eq!(
        sampler_defaults_from_generation_config(SamplerDefaults::FALLBACK, "not json"),
        SamplerDefaults::FALLBACK
    );
}

#[test]
fn sampler_defaults_pin_every_family_and_generation_config_precedence() {
    // Every non-NemoChonk family keeps exact historical fallback defaults unchanged.
    for family in [
        ModelFamily::Qwen3,
        ModelFamily::Qwen3Moe,
        ModelFamily::Qwen35Dense,
        ModelFamily::Qwen35Moe,
        ModelFamily::Qwen4Moe,
        ModelFamily::Gemma4,
        ModelFamily::Gemma4Assistant,
        ModelFamily::Inkling2,
        ModelFamily::MuseGlimmer,
    ] {
        assert_eq!(
            sampler_defaults_for_model(family, None),
            SamplerDefaults {
                temperature: 0.7,
                top_k: 20,
                top_p: 0.8,
                min_p: 0.0,
            },
            "non-NemoChonk family {family:?} fallback changed"
        );
    }
    // Representative checkpoint generation_config.json files keep their exact effective values:
    // Inkling-2-Mini (lacks top_k, top_p, min_p), Qwen3-8B, Qwen3.8/Qwen4, Gemma 4 / Muse Glimmer.
    assert_eq!(
        sampler_defaults_for_model(ModelFamily::Inkling2, Some(r#"{"temperature": 1.0, "do_sample": true}"#)),
        SamplerDefaults { temperature: 1.0, top_k: 20, top_p: 0.8, min_p: 0.0 }
    );
    assert_eq!(
        sampler_defaults_for_model(ModelFamily::Qwen3, Some(r#"{"temperature": 0.6, "top_k": 20, "top_p": 0.95}"#)),
        SamplerDefaults { temperature: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0 }
    );
    assert_eq!(
        sampler_defaults_for_model(ModelFamily::Qwen4Moe, Some(r#"{"temperature": 1.0, "top_k": 20, "top_p": 0.95}"#)),
        SamplerDefaults { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0 }
    );
    assert_eq!(
        sampler_defaults_for_model(ModelFamily::Gemma4, Some(r#"{"temperature": 1.0, "top_k": 64, "top_p": 0.95}"#)),
        SamplerDefaults { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0 }
    );
    assert_eq!(
        sampler_defaults_for_model(ModelFamily::MuseGlimmer, Some(r#"{"temperature": 1.0, "top_k": 64, "top_p": 0.95}"#)),
        SamplerDefaults { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0 }
    );

    // NemoChonk ships no generation_config.json -> gets publisher defaults:
    // temperature=1.0, top_k=0 (off), top_p=1.0, min_p=0.005.
    let nc = sampler_defaults_for_model(ModelFamily::NemoChonk, None);
    assert_eq!(
        nc,
        SamplerDefaults {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.005,
        }
    );
    // generation_config.json wins key-by-key over family defaults while missing keys keep family defaults.
    let nc_override = sampler_defaults_for_model(
        ModelFamily::NemoChonk,
        Some(r#"{"temperature": 0.5, "min_p": 0.02}"#),
    );
    assert_eq!(
        nc_override,
        SamplerDefaults {
            temperature: 0.5,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.02,
        }
    );
}

#[test]
fn build_chat_prompt_formats_multiturn_and_no_think() {
    let body = json::parse_json(
        r#"{
          "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "Hi!"}]}
          ],
          "chat_template_kwargs": {"enable_thinking": false}
        }"#,
    )
    .unwrap();
    let prompt = build_chat_prompt(&body, true).unwrap();
    assert_eq!(
        prompt,
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
}

#[test]
fn gemma4_prompt_follows_the_template_with_and_without_thinking() {
    let body = json::parse_json(
        r#"{"messages": [
            {"role": "system", "content": " Be brief. "},
            {"role": "user", "content": "Hi!"},
            {"role": "assistant", "content": "Hello."},
            {"role": "user", "content": [{"type": "text", "text": "Again?"}]}
        ]}"#,
    )
    .unwrap();
    assert_eq!(
        build_gemma4_chat_prompt(&body, false, true).unwrap(),
        "<bos><|turn>system\nBe brief.<turn|>\n<|turn>user\nHi!<turn|>\n<|turn>model\nHello.<turn|>\n\
         <|turn>user\nAgain?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    );
    // thinking: the system turn opens with the think token and no channel is pre-closed
    assert_eq!(
        build_gemma4_chat_prompt(&body, true, true).unwrap(),
        "<bos><|turn>system\n<|think|>\nBe brief.<turn|>\n<|turn>user\nHi!<turn|>\n<|turn>model\nHello.<turn|>\n\
         <|turn>user\nAgain?<turn|>\n<|turn>model\n"
    );
    let plain =
        json::parse_json(r#"{"messages": [{"role": "user", "content": "Hi"}]}"#).unwrap();
    assert_eq!(
        build_gemma4_chat_prompt(&plain, true, false).unwrap(),
        "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"
    );
    assert_eq!(
        build_gemma4_chat_prompt(&plain, false, false).unwrap(),
        "<bos><|turn>user\nHi<turn|>\n<|turn>model\n"
    );
    assert!(!requested_thinking(&plain, false) && requested_thinking(&plain, true));
    let off =
        json::parse_json(r#"{"chat_template_kwargs": {"enable_thinking": false}}"#).unwrap();
    assert!(!requested_thinking(&off, true));
}

#[test]
fn builtin_formats_and_api_error_shapes() {
    assert_eq!(
        builtin_format(ModelFamily::Qwen35Dense),
        OutputFormat::default()
    );
    let g = builtin_format(ModelFamily::Gemma4);
    assert_eq!(
        (g.think_open.as_str(), g.think_close.as_str()),
        ("<|channel>thought\n", "<channel|>")
    );
    assert!(Api::Chat
        .stream_error(500, "x")
        .ends_with("data: [DONE]\n\n"));
    let e = Api::Messages {
        show_thinking: true,
    }
    .stream_error(503, "busy");
    assert!(e.starts_with("event: error\ndata: {\"type\":\"error\""));
}

#[test]
fn safe_join_blocks_path_traversal() {
    let root = Path::new("/srv/ui");
    assert_eq!(resolve_static_rel("/"), "index.html");
    assert_eq!(resolve_static_rel("/ui/"), "index.html");
    assert_eq!(resolve_static_rel("/sw.js"), "sw-reset.js");
    assert_eq!(resolve_static_rel("/ui/js/main.js"), "js/main.js");
    assert_eq!(
        resolve_static_rel("/ui/vendor/preact/preact.module.js"),
        "vendor/preact/preact.module.js"
    );
    assert_eq!(
        safe_join(root, resolve_static_rel("/ui/js/app.js")),
        Some(PathBuf::from("/srv/ui/js/app.js"))
    );
    assert_eq!(safe_join(root, "../etc/passwd"), None);
    assert_eq!(safe_join(root, "js/../../secret"), None);
    assert_eq!(safe_join(root, "/etc/passwd"), None);
}

#[test]
fn effort_levels_override_only_levels_the_template_renders() {
    let template = || ChatTemplate::from_parts(chat::EFFORT_TEMPLATE, None).unwrap().0;
    let levels = |l: &str| EffortLevels::parse(l).unwrap();
    let mut t = template();
    effort_override(Some(&mut t), levels("low,xhigh")).unwrap();
    assert_eq!(t.effort.advertised(), ["low", "xhigh"]);
    effort_override(Some(&mut t), levels("none")).unwrap();
    assert!(!t.effort.supported());
    // the template raises on high: refused, the detected levels stay
    let mut t = template();
    assert!(effort_override(Some(&mut t), levels("low,high"))
        .unwrap_err()
        .contains("'high'"));
    assert_eq!(t.effort.advertised(), ["low", "medium", "xhigh"]);
    // no chat template: no levels to give
    assert!(effort_override(None, levels("low")).is_err());
    assert!(effort_override(None, levels("none")).is_ok());
    assert_eq!(template_family(ModelFamily::Gemma4Assistant), "gemma4");
}
