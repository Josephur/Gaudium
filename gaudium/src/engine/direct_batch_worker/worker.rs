//! The worker's side: it opens the card behind the grant of its parent, serves requests and lane sessions on the link, and closes.

use super::*;

/// Serves a family whose server lives inside `run`: it opens the card, hands its server to the closure
/// it is given and closes the card.
pub(crate) fn serve_worker_in(profile: WorkerProfile, run: impl FnOnce(Opening<'_>, Serve<'_>) -> Reply<()>) -> Reply<()> {
    let fd = unsafe { OwnedFd::from_raw_fd(0) };
    let socket = UnixStream::from(fd);
    let mut link = Link::new(socket).map_err(|e| e.to_string())?;
    let parent =
        direct_owner::parent(link.code().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let version = link.recv_u64().map_err(|e| e.to_string())?;
    serve_open_in(profile, &mut link, parent, version, run)
}

pub(in crate::engine) fn serve_open<S: BatchLaneServer>(
    profile: WorkerProfile,
    link: &mut Link,
    parent: Option<u32>,
    version: u64,
) -> Reply<()> {
    serve_open_in(profile, link, parent, version, open_serve_close::<S>)
}

pub(super) fn serve_open_in(
    profile: WorkerProfile,
    link: &mut Link,
    parent: Option<u32>,
    version: u64,
    run: impl FnOnce(Opening<'_>, Serve<'_>) -> Reply<()>,
) -> Reply<()> {
    let opened = (|| -> io::Result<Reply<(EngineConfig, PathBuf, u64)>> {
        if version != profile.version {
            return Err(bad(format!(
                "bad {} Direct batch worker open frame",
                profile.short_name
            )));
        }
        let model_dir = PathBuf::from(link.recv_text()?);
        let kernels_dir = PathBuf::from(link.recv_text()?);
        let max_ctx = link.recv_u64()?;
        let rope = RopeScaling::of_words([link.recv_u64()?, link.recv_u64()?]).ok_or_else(|| bad("invalid worker positions"))?;
        let lanes = link.recv_u64()?;
        if !(1..=64).contains(&lanes) {
            return Err(bad("invalid batch lane count"));
        }
        let prefix_slots = link.recv_u64()?;
        let park = (link.recv_u64()?, link.recv_u64()?);
        let store = (PathBuf::from(link.recv_text()?), link.recv_u64()?, link.recv_u64()?, link.recv_u64()? as u8);
        let (patches, tokens) = (link.recv_u64()?, link.recv_u64()?);
        let device = match link.code()? {
            0 => VisDevice::VisCard,
            1 => VisDevice::VisHost,
            _ => return Err(bad("invalid batch worker image device")),
        };
        let host_budget = link.recv_u64()?;
        let audio_tokens = link.recv_u64()?;
        let ask = taps::Ask::read(&mut link.read)?;
        let drafter = link.recv_drafter()?;
        let beside = Some(link.recv_text()?).filter(|dir| !dir.is_empty()).map(PathBuf::from);
        let mut cfg = EngineConfig::new(model_dir, kernels_dir);
        cfg.cards = None;
        // This process runs the features its parent selected and no other.
        cfg.probes_file = ask.probes.clone();
        if ask != taps::Ask::default() {
            ask.configure();
        }
        if let Some((spec, fp8, scales)) = drafter {
            (cfg.spec, cfg.step.draft_fp8, cfg.step.draft_fp8_act) = (Some(spec), fp8, scales);
        }
        cfg.draft_beside = beside;
        cfg.max_ctx = max_ctx;
        cfg.rope_scaling = rope;
        cfg.lanes = lanes;
        cfg.prefix_slots = prefix_slots;
        (cfg.vision_max_patches, cfg.vision_max_tokens) = (patches, tokens);
        (cfg.vision_device, cfg.vision_host_budget_bytes) = (device, host_budget);
        cfg.audio_max_tokens = audio_tokens;
        // What the parent planned and admitted: nothing else is parked here.
        cfg.park_told = Some(park);
        cfg.prompt_store = crate::prompt_store::from_frame(store);
        if profile.dense_conversion {
            direct_owner::recv_weight_files(link, &mut cfg)?;
        }
        let (ple_tier, ple_prefix_reserve) = super::super::qwen4_ple_tier::PleTier::read_worker_cfg(
            link,
            |l| match l.code()? {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(bad("invalid batch worker ple_tier flag")),
            },
            |l| l.recv_u64(),
        )?;
        cfg.ple_tier = ple_tier;
        cfg.ple_prefix_reserve = ple_prefix_reserve;
        cfg.steer_file = super::super::direct_steer::read_worker_source(link, |l| l.recv_text())?;
        let hbm_cap = link.recv_u64()?;
        cfg.hbm_limit_bytes = (hbm_cap > 0).then_some(hbm_cap);
        Ok(Ok((cfg, PathBuf::from(H6_PATH), lanes)))
    })();
    let (mut cfg, h6, lanes) = match opened {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            let _ = link.tag(ERROR);
            let _ = link.send_text(&e);
            let _ = link.flush();
            return Err(e);
        }
        Err(e) => {
            return Err(format!(
                "{} Direct batch worker open: {e}",
                profile.short_name
            ))
        }
    };
    let teardown = Teardown::default();
    cfg.teardown_err = Some(teardown.clone());
    // Verify a physical card is visible to this worker before device acquisition so an inherited
    // `hbm_limit_bytes` cap never masks a missing or ambiguous card after `cfg.cards = None`.
    if let Err(e) = super::super::direct_hbm::verify_worker_card(&mut cfg) {
        let _ = link.tag(ERROR);
        let _ = link.send_text(&e);
        let _ = link.flush();
        return direct_owner::end_of_failed_load(e, &teardown);
    }
    // TODO(rusty-bends-overhaul): a failure before the server is handed over is the load's, which
    // the parent is told of; one after it is not told twice.
    let mut loaded = false;
    let ended = run(Opening { cfg: &cfg, h6: &h6, lanes: lanes as u32, parent }, &mut |srv| {
        loaded = true;
        serve_on_link(profile, link, srv)
    });
    match ended {
        Err(e) if !loaded => {
            let _ = link.tag(ERROR);
            let _ = link.send_text(&e);
            let _ = link.flush();
            direct_owner::end_of_failed_load(e, &teardown)
        }
        ended => after_serving(ended, crate::signals::term_requested()),
    }
}

/// How a worker that has served ends. A stop that was asked for may meet the owner's last look at its
/// programs, behind the last request: that is an ordinary end of a card that closed well.
// TODO(rusty-bends-overhaul): behind its load a worker ends without an error only where its owner
// closed without one, or ended with nothing but the stop that was asked for.
pub(super) fn after_serving(ended: Reply<()>, asked: bool) -> Reply<()> {
    ended.or_else(|e| Ok(Failed::from(e).closed_when(asked).map(|_| ())?))
}

pub(super) fn serve_on_link(
    profile: WorkerProfile,
    link: &mut Link,
    srv: &mut dyn LaneServer,
) -> Reply<Left> {
    let ledger = srv.hbm_bytes();
    let ready = (|| -> io::Result<()> {
        link.tag(READY)?;
        for n in ledger {
            link.send_u64(n)?;
        }
        link.send_u64(profile.version)?;
        link.send_prefix(srv.prefix_stats())?;
        link.send_widths(srv.draft_widths().as_deref())?;
        super::super::direct_steer::write_worker_digest(
            link,
            srv.steer_digest(),
            |l, b| l.tag(b),
            |l, n| l.send_u64(n),
        )?;
        link.flush()
    })();
    if let Err(e) = ready {
        return Err(format!(
            "{} Direct batch worker ready: {e}",
            profile.short_name
        ));
    }
    let mut pending_steer: Option<(usize, super::super::direct_steer::SteerStart, u8)> = None;
    let mut ahead = None;
    loop {
        link.stay_awake(false);
        if let Err(e) = srv.idle(&mut || link.waiting()) {
            return Ok(Failed::from(e).closed_as_usual()?);
        }
        // TODO(rusty-bends-overhaul): a worker that ends on its own has told the parent why, and ends
        // without an error only behind a failure its card is known to be well behind.
        let served = match link.code() {
            Err(_) | Ok(CLOSE) => return Ok(Left::Whole),
            Ok(LANE_SESSION_START) => {
                pending_steer = None;
                serve_session(profile, link, srv)
            }
            Ok(READ_AHEAD) => {
                let Ok(lane) = link.recv_u64() else { return Ok(Left::Whole) };
                ahead = Some(lane as usize);
                Ok(())
            }
            Ok(STEER_DOSE) => {
                // Hold until serve_one runs clear_all(), so a single-request GENERATE /
                // HOST_GENERATE on a multi-lane worker does not wipe the pending dose.
                let (Ok(lane), Ok(dose), Ok(mode)) = (
                    link.recv_u64(),
                    link.recv_f32(),
                    link.code().and_then(super::super::direct_steer::decode_wire_mode),
                ) else {
                    return Ok(Left::Whole);
                };
                pending_steer = Some((lane as usize, super::super::direct_steer::SteerStart::Fixed(dose), mode));
                Ok(())
            }
            Ok(STEER_AUTO) => {
                let Ok(lane) = link.recv_u64() else { return Ok(Left::Whole) };
                let Ok((reading, verdict_row)) =
                    super::super::direct_steer::read_steer_auto(link, |l| l.recv_u64())
                else {
                    return Ok(Left::Whole);
                };
                pending_steer = Some((
                    lane as usize,
                    super::super::direct_steer::SteerStart::Auto { reading, verdict_row },
                    super::super::direct_steer::WIRE_MODE_AUTO_UNARMED,
                ));
                Ok(())
            }
            Ok(code @ (GENERATE | HOST_GENERATE)) => serve_one(link, srv, code == HOST_GENERATE, pending_steer.take(), ahead.take()),
            Ok(CLIP_ROWS) => {
                let rows = srv.clip_rows();
                let sent = link.tag(CLIP_ROWS).and_then(|_| link.send_u64(rows.len() as u64)).and_then(|_| link.send_bf16(&rows)).and_then(|_| link.flush());
                if sent.is_err() {
                    return Ok(Left::Whole);
                }
                Ok(())
            }
            Ok(_) => return Err(format!("unexpected {} Direct batch worker frame", profile.short_name)),
        };
        if let Err(e) = served {
            let _ = link.tag(ERROR);
            let _ = link.send_text(&e.to_string());
            let _ = link.flush();
            return Ok(e.closed_as_usual()?);
        }
    }
}

pub(super) fn serve_session(
    profile: WorkerProfile,
    link: &mut Link,
    srv: &mut dyn LaneServer,
) -> Result<(), Failed> {
    link.stay_awake(true);
    // the taps of the requests in the lanes
    let mut taps: Vec<Option<InsightTap>> = Vec::new();
    loop {
        match link.code().map_err(Failed::link)? {
            LANE_SESSION_END => {
                srv.clear_all();
                srv.check_healthy()?;
                link.tag(DONE)
                    .and_then(|_| link.flush())
                    .map_err(Failed::link)?;
                return Ok(());
            }
            STEER_DOSE => {
                let lane = link.recv_u64().map_err(Failed::link)? as usize;
                let dose = link.recv_f32().map_err(Failed::link)?;
                let mode = link
                    .code()
                    .and_then(super::super::direct_steer::decode_wire_mode)
                    .map_err(Failed::link)?;
                srv.set_steer_dose_next(lane, dose, mode)?;
            }
            STEER_AUTO => {
                let lane = link.recv_u64().map_err(Failed::link)? as usize;
                let (reading, verdict_row) =
                    super::super::direct_steer::read_steer_auto(link, |l| l.recv_u64())
                        .map_err(Failed::link)?;
                srv.set_steer_auto_next(lane, reading, verdict_row)?;
            }
            STEER_DOSE_LIVE => {
                let lane = link.recv_u64().map_err(Failed::link)? as usize;
                let dose = link.recv_f32().map_err(Failed::link)?;
                let mode = link
                    .code()
                    .and_then(super::super::direct_steer::decode_wire_mode)
                    .map_err(Failed::link)?;
                srv.set_steer_dose_live(lane, dose, mode)?;
            }
            code @ (LANE_STEP | HOST_STEP) => {
                let (mut mask, mut lists) = (0, 0);
                if code == HOST_STEP {
                    mask = link.recv_u64().map_err(Failed::link)?;
                    lists = link.recv_u64().map_err(Failed::link)?;
                }
                let n_admits = link.recv_u64().map_err(Failed::link)? as usize;
                let mut admits = Vec::with_capacity(n_admits);
                for _ in 0..n_admits {
                    let lane = link.recv_u64().map_err(Failed::link)? as usize;
                    let admit = recv_request(link, lane, srv).map_err(Failed::link)?;
                    taps.resize(taps.len().max(lane + 1), None);
                    taps[lane] = admit.params.insight.clone();
                    admits.push(admit);
                }
                let n_cancels = link.recv_u64().map_err(Failed::link)? as usize;
                let mut cancels = Vec::with_capacity(n_cancels);
                for _ in 0..n_cancels {
                    cancels.push(link.recv_u64().map_err(Failed::link)? as usize);
                }
                let step = srv.step_lanes(
                    admits,
                    &cancels,
                    HostRows {
                        mask,
                        lists,
                        link: Some(link),
                    },
                )?;
                let send = (|| -> io::Result<()> {
                    taps::write_observations(&mut link.write, OBSERVATION)?;
                    for &(lane, verdict) in &step.steer_verdicts {
                        link.tag(STEER_VERDICT)?;
                        link.send_u64(lane as u64)?;
                        super::super::direct_steer::write_steer_verdict(&mut link.write, &verdict)?;
                    }
                    if let Some((lane, words)) = step.read {
                        link.tag(LANE_READ)?;
                        [lane as u64, words[0], words[1]].into_iter().try_for_each(|w| link.send_u64(w))?;
                    }
                    link.tag(LANE_STEP_RESULT)?;
                    link.send_u64(step.tokens.len() as u64)?;
                    for &(lane, tok) in &step.tokens {
                        link.send_u64(lane as u64)?;
                        link.send_i32(tok)?;
                    }
                    link.send_u64(step.drafted.len() as u64)?;
                    for &(lane, n) in &step.drafted {
                        link.send_u64(lane as u64)?;
                        link.send_u64(n)?;
                    }
                    send_lanes(link, &taps)?;
                    link.send_u64(step.dones.len() as u64)?;
                    for (lane, report) in &step.dones {
                        link.send_u64(*lane as u64)?;
                        link.send_base_report(report, true)?;
                        link.send_acceptance(report)?;
                        link.send_reuse(report)?;
                        link.send_prefix(srv.prefix_stats_of(*lane))?;
                        link.send_vision_report(srv.vision_report_of(*lane).as_ref())?;
                    }
                    link.send_u64(step.refused.len() as u64)?;
                    for (lane, why) in &step.refused {
                        link.send_u64(*lane as u64)?;
                        link.send_text(why)?;
                    }
                    link.flush()
                })();
                send.map_err(Failed::link)?;
                let ended = step.dones.iter().map(|d| d.0).chain(step.refused.iter().map(|r| r.0));
                ended.for_each(|lane| taps[lane] = None);
            }
            CLOSE => {
                srv.clear_all();
                return Ok(());
            }
            _ => {
                return Err(format!("unexpected frame in {} batch session", profile.short_name).into());
            }
        }
    }
}

/// Reads the parent's answers to all but `keep` of the `owed` steps. Returns whether one of them
/// stops the request.
// TODO(rusty-bends-overhaul): every STEPPED frame is answered once and every answer is read
// before the next request, so no answer is ever taken for a pick or a command.
pub(super) fn answers(link: &mut Link, owed: &mut u32, keep: u32, live_dose: &mut Option<(f32, u8)>) -> Result<bool, Failed> {
    let mut stop = false;
    while *owed > keep {
        match link.code().map_err(Failed::link)? {
            GO => {}
            STOP => stop = true,
            GO_DOSE => {
                let dose = link.recv_f32().map_err(Failed::link)?;
                let mode = link
                    .code()
                    .and_then(super::super::direct_steer::decode_wire_mode)
                    .map_err(Failed::link)?;
                *live_dose = Some((dose, mode));
            }
            _ => return Err("unexpected answer to a Direct step".into()),
        }
        *owed -= 1;
    }
    Ok(stop)
}

// TODO(rusty-bends-overhaul): a STEER_DOSE or STEER_AUTO sent immediately before GENERATE /
// HOST_GENERATE is applied after clear_all() so the single-request path on a multi-lane worker
// never loses it.
pub(super) fn serve_one(
    link: &mut Link,
    srv: &mut dyn LaneServer,
    host: bool,
    pending_steer: Option<(usize, super::super::direct_steer::SteerStart, u8)>,
    ahead_in: Option<usize>,
) -> Result<(), Failed> {
    link.stay_awake(true);
    let lists = if host { u64::from(link.code().map_err(Failed::link)? != 0) } else { 0 };
    let own = ahead_in.unwrap_or(0);
    let first = recv_request(link, own, srv).map_err(Failed::link)?;
    let (tap, shows) = (first.params.insight.clone(), first.params.ghost.is_some());
    let (started, mut begun, mut read) = (Instant::now(), false, None);
    srv.clear_all();
    srv.check_healthy()?;
    if let Some((lane, start, mode)) = pending_steer {
        match start {
            super::super::direct_steer::SteerStart::Fixed(dose) => srv.set_steer_dose_next(lane, dose, mode)?,
            super::super::direct_steer::SteerStart::Auto { reading, verdict_row } => {
                srv.set_steer_auto_next(lane, reading, verdict_row)?;
            }
        }
    }
    let mut admits = vec![first];
    let (mut owed, ahead, mut stop) = (0u32, if host || ahead_in.is_some() { 0 } else { AHEAD }, false);
    let mut live_dose = None;
    loop {
        stop |= answers(link, &mut owed, ahead, &mut live_dose)?;
        if let Some((d, m)) = live_dose.take() {
            srv.set_steer_dose_live(0, d, m)?;
        }
        let step = srv.step_lanes(
            std::mem::take(&mut admits),
            if stop { std::slice::from_ref(&own) } else { &[] },
            HostRows {
                mask: u64::from(host),
                lists,
                link: Some(link),
            },
        )?;
        // (a server of several lanes has shown them itself)
        let drafts = srv.take_drafts();
        if shows && !drafts.is_empty() {
            HostRows { link: Some(link), ..HostRows::default() }.show_drafts(0, &drafts).map_err(Failed::link)?;
        }
        for &(lane, verdict) in &step.steer_verdicts {
            link.tag(STEER_VERDICT)
                .and_then(|_| link.send_u64(lane as u64))
                .and_then(|_| super::super::direct_steer::write_steer_verdict(&mut link.write, &verdict))
                .map_err(Failed::link)?;
        }
        for &(_, tok) in &step.tokens {
            link.tag(TOKEN)
                .and_then(|_| link.send_i32(tok))
                .map_err(Failed::link)?;
        }
        // TODO(rusty-bends-overhaul): every token is behind exactly one launch that counts it.
        let launch = match (step.tokens.len(), begun) {
            (0, _) => srv.prompt_rows().filter(|_| !begun).filter(|&r| read.replace(r) != Some(r)).map(|[rows, cached]| Launch::Prompt { rows, cached }),
            (_, false) => Some(Launch::First { ttft_ms: started.elapsed().as_secs_f64() * 1e3 }),
            (_, true) => Some(Launch::step(&drafts, &step.tokens)),
        };
        begun |= !step.tokens.is_empty();
        if let Some(launch) = launch {
            link.tag(LAUNCH).and_then(|_| link.send_launch(launch)).map_err(Failed::link)?;
        }
        send_readouts(link, tap.as_ref()).map_err(|e| Failed::link(e).at("Direct worker readouts"))?;
        if let Some((_, why)) = step.refused.into_iter().next() {
            link.tag(REFUSED).and_then(|_| link.send_text(&why)).and_then(|_| link.flush()).map_err(Failed::link)?;
            return answers(link, &mut owed, 0, &mut live_dose).map(drop);
        }
        if let Some((_, report)) = step.dones.into_iter().next() {
            link.tag(DONE)
                .and_then(|_| link.send_base_report(&report, false))
                .and_then(|_| link.send_acceptance(&report))
                .and_then(|_| link.send_reuse(&report))
                .and_then(|_| link.send_prefix(srv.prefix_stats()))
                .and_then(|_| link.send_vision_report(srv.vision_report().as_ref()))
                .and_then(|_| link.flush())
                .map_err(Failed::link)?;
            return answers(link, &mut owed, 0, &mut live_dose).map(drop);
        }
        link.tag(STEPPED).and_then(|_| link.flush()).map_err(Failed::link)?;
        owed += 1;
    }
}
