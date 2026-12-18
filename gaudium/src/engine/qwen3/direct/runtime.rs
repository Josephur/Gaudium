//! A single target owner. No launch can cross a synchronous section
//! boundary, and a refusal stops the run before launching more work.
use super::{
    graphs,
    image::{self, Images},
    layout::Layout,
    nic,
    step::{self, Compiled},
    stream::Weights,
    Result, KV_CHUNK,
};
use super::{Event, Load, Prepared, Request};
use crate::engine::insight::direct::{observer::{Observer, Reports}, VerifiedArcs};
use crate::engine::qwen4::direct::device::Lease;
use crate::{
    engine::GenReport,
    signals,
    vision::{host_vit::HostVision, VisionReport},
};
use g2cf_exec::{
    runtime::dag::{DagConfig, DagSession, ResidentBuffer},
    tpc::{Coefficients, H6_BYTES, H6_VERSION},
};
use std::sync::mpsc::{Receiver, SyncSender};
use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    time::{Duration, Instant},
};

const V: u32 = 248320;
const MAX: u32 = 4096;
pub(super) struct Runner<'a> {
    pub s: &'a mut DagSession,
    live: &'a crate::live_report::LiveReporter,
    pub slab: ResidentBuffer,
    pub layout: &'a Layout,
    pub lease: &'a Lease,
    code: BTreeMap<(u32, bool), Vec<Compiled>>,
    clear: super::clear::Reset,
    images: Option<Images>,
    hooks: Option<&'a mut nic::Hooks>,
    reports: Option<[Reports; 2]>,
}
fn raw(xs: &[u32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}
impl Runner<'_> {
    fn measure(&self) -> Option<Instant> {
        self.reports.as_ref().map(|_| Instant::now())
    }

    fn observer(&mut self) -> Option<&mut Observer> {
        self.hooks.as_deref_mut().and_then(nic::Hooks::observer)
    }

    fn publish(&mut self, pos: usize, w: u32, count: usize, odd: bool) -> Result<()> {
        if let Some(h) = self.hooks.as_mut() {
            self.lease.verify()?;
            h.step(self.layout, self.s, pos, w, count, odd)?;
        }
        Ok(())
    }
    fn install_images(
        &mut self,
        model: &super::ModelSpec,
        vs: &crate::vision::VisionSpec,
        images: Option<Images>,
    ) -> Result<()> {
        if self.images.is_none() && images.is_none() {
            return Ok(());
        }
        let (cos, sin) = image::positions(model, vs, images.as_ref())?;
        for (name, data) in [("rope_c", cos), ("rope_s", sin)] {
            let f = self.layout.fields.get(name).ok_or("missing rotary table")?;
            if f.bytes != data.len() as u64 || f.offset + f.bytes > self.layout.weight_bytes {
                return Err("invalid rotary table".into());
            }
            self.lease.before_program()?;
            self.s.upload_range(self.slab, f.offset, &data)?;
        }
        self.images = images;
        Ok(())
    }
    // TODO(rusty-bends-overhaul): reset both parity banks, KV and draft
    // rings before row zero. No historic row may survive a model request.
    fn reset(&mut self) -> Result<()> {
        self.lease.before_program()?;
        self.clear.run(self.s)?;
        if self.code.contains_key(&(8, false)) || self.code.contains_key(&(16, false)) {
            let width = if self.code.contains_key(&(16, false)) {
                16
            } else {
                8
            };
            self.put("sp_depth", &(0..width).collect::<Vec<_>>())?;
            self.put(
                "sp_parent",
                &(0..width)
                    .map(|i: u32| i.wrapping_sub(1))
                    .collect::<Vec<_>>(),
            )?;
            self.put("sp_rp_first", &[0])?;
        }
        Ok(())
    }
    fn checked(&self, name: &str, n: u64) -> Result<u64> {
        let f = self
            .layout
            .fields
            .get(name)
            .ok_or_else(|| format!("no such field {name}"))?;
        if n == 0 || n > f.bytes || f.offset < self.layout.weight_bytes {
            return Err(format!("invalid IO {name} {n} / {}", f.bytes).into());
        }
        Ok(f.offset)
    }
    fn put(&mut self, name: &str, v: &[u32]) -> Result<()> {
        let off = self.checked(name, 4 * v.len() as u64)?;
        self.s.upload_range(self.slab, off, &raw(v))
    }
    fn read(&mut self, name: &str, bytes: u64) -> Result<Vec<u8>> {
        self.s
            .download_range(self.slab, self.checked(name, bytes)?, bytes)
    }
    fn get(&mut self, name: &str, n: u32) -> Result<Vec<u32>> {
        let v = self.read(name, u64::from(n) * 4)?;
        Ok(v.chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }
    fn part(&mut self, w: u32, odd: bool, draft: bool, pos: u32) -> Result<()> {
        let program = self.code.get(&(w, odd)).ok_or("unprepared program")?;
        if w == 1 && draft {
            return Err("no single-row drafter".into());
        }
        let count = program.len() - usize::from(w > 1);
        let parts = if draft {
            &program[count..]
        } else {
            &program[..count]
        };
        for (index, buf) in parts.iter().enumerate() {
            let preparing = self.measure();
            self.lease.before_program()?;
            if let (Some(start), Some(stats)) = (preparing, &mut self.reports) {
                stats[usize::from(draft)].prepare += start.elapsed();
            }
            let r = self.s.run(&buf.program)?;
            if let Some(stats) = &mut self.reports {
                stats[usize::from(draft)].add(&r);
            }
            if (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, buf.physical) {
                return Err(format!(
                    "invalid physical MME total {} vs {}",
                    r.mme_passthrough, buf.physical
                )
                .into());
            }

            if !draft && index == 0 {
                if let Some(img) = &self.images {
                    let dst = self
                        .layout
                        .fields
                        .get("x0")
                        .ok_or("missing embedding activation")?;
                    if dst.bytes < 10240 * u64::from(w) || dst.offset < self.layout.weight_bytes {
                        return Err("invalid embedding activation".into());
                    }
                    for r in img.overlap(pos, w)? {
                        self.s.upload_range(
                            self.slab,
                            dst.offset + r.offset,
                            &img.content[r.bytes],
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
    // TODO(rusty-bends-overhaul): each supplied ID indexes the full
    // embedding, and even rejected suffix rows have a valid KV position.
    fn launch(&mut self, ids: &[u32], pos: u32, odd: bool, previous: u32, prefill: bool) -> Result<Vec<u32>> {
        let w = u32::try_from(ids.len())?;
        if !matches!(w, 1 | 8 | 16)
            || pos > MAX - w
            || ids.iter().any(|&x| x >= V)
            || previous >= 16
            || previous > pos
        {
            return Err(format!("invalid cursor/extent at {pos}/{w}/{previous}").into());
        }
        let uploading = self.measure();
        self.put("ids", ids)?;
        self.put("cursor", &[pos])?;
        if w > 1 {
            self.put("a_in", &[previous])?;
        }
        if let (Some(start), Some(stats)) = (uploading, &mut self.reports) {
            stats[0].upload += start.elapsed();
        }
        let bank = (w == 1 && self.layout.split_k0).then_some(odd);
        if !prefill {
            if let Some(observer) = self.observer() { observer.invalidate(bank); }
        }
        self.part(w, odd, false, pos)?;
        if !prefill {
            if let Some(observer) = self.observer() { observer.sample(w, bank.unwrap_or(false)); }
        }
        let reading = self.measure();
        let tokens = self.get("tokens", w)?;
        if let (Some(start), Some(stats)) = (reading, &mut self.reports) {
            stats[0].readout += start.elapsed();
        }
        if tokens.iter().any(|&v| v >= V) {
            return Err(format!("invalid token at {pos}/{w} {tokens:?}").into());
        }
        Ok(tokens)
    }
}

impl Runner<'_> {
    fn next(&mut self, w: u32, odd: bool, anchor: u32) -> Result<Vec<u32>> {
        self.part(w, odd, true, 0)?;
        let reading = self.measure();
        let next = self.get("next_ids", 16)?;
        if let (Some(start), Some(stats)) = (reading, &mut self.reports) {
            stats[1].readout += start.elapsed();
        }
        if next.len() != 16 || next[0] != anchor || next.iter().any(|&id| id >= V) {
            return Err(format!("invalid drafter result: anchor {anchor}, ids {next:?}").into());
        }
        Ok(next)
    }
    fn verify(&mut self) -> Result<()> {
        self.lease.verify()?;
        self.clear.verify(self.s)?;
        for parts in self.code.values() {
            for p in parts {
                self.lease.verify()?;
                self.s.verify_program(&p.program)?;
            }
        }
        Ok(())
    }
}

impl Runner<'_> {
    // TODO(rusty-bends-overhaul): the row index and byte extent must be
    // inside this launch, even when the backing arena holds more rows.
    fn logits(&mut self, w: u32, index: usize) -> Result<Vec<u16>> {
        if !matches!(w, 1 | 8 | 16) || index >= w as usize {
            return Err("invalid logit row".into());
        }
        let stride = u64::from(V) * 2;
        let offset = self.checked("logits", stride * u64::from(w))? + index as u64 * stride;
        let bytes = self.s.download_range(self.slab, offset, stride)?;
        let row: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&x| u16::from_le_bytes(x))
            .collect();
        if row.len() != V as usize || row.iter().any(|b| b & 0x7f80 == 0x7f80) {
            return Err("invalid Direct logit row".into());
        }
        Ok(row)
    }
}

// The stock owner reserves two setup pages in addition to the command
// arena and one H6 coefficient table. All model allocations precede serving.
// TODO(rusty-bends-overhaul): account for every byte including page padding.
pub(super) const SHARED_BYTES: u64 = 64 << 20;
pub(super) const SETUP_BYTES: u64 = 2 * 4096;
pub(super) fn memory(l: &Layout, extra: u64) -> Result<(DagConfig, [u64; 5])> {
    let room = l
        .bytes
        .checked_add(extra)
        .and_then(|b| b.checked_next_multiple_of(4096))
        .ok_or("Direct NIC size overflow")?;
    let cfg = DagConfig {
        hbm_bytes: room,
        shared_bytes: SHARED_BYTES,
    }
    .validate()?;
    let state = l
        .state_end
        .checked_sub(l.weight_bytes)
        .and_then(|b| b.checked_sub(l.kv_bytes))
        .ok_or("bad Direct state size")?;
    let reserved = cfg.shared_bytes + SETUP_BYTES + H6_BYTES;
    let scratch = l
        .bytes
        .checked_sub(l.state_end)
        .ok_or("bad Direct scratch size")?;
    let ledger = [
        l.weight_bytes,
        l.kv_bytes,
        state,
        scratch,
        cfg.hbm_bytes - l.bytes + reserved,
    ];
    if ledger.iter().sum::<u64>() != room + reserved {
        return Err("Direct HBM accounting mismatch".into());
    }
    Ok((cfg, ledger))
}

pub(super) fn run(
    load: Load,
    started: SyncSender<Prepared>,
    requests: Receiver<Request>,
) -> Result<()> {
    use crate::engine::{fp8_pack, insight::direct::DirectPlan};
    let cfg = &load.cfg;
    let mut h = vec![];
    fs::File::open(&load.h6)?
        .take(H6_BYTES + 1)
        .read_to_end(&mut h)?;
    let tables = Coefficients::verify(H6_VERSION, &h)?;
    let gs = graphs(&load.model, &load.dc);
    let mut layout = Layout::build(&gs)?;
    layout.split_k0 = crate::nic::options::get().observatory;
    let taps = nic::plan(&load.model, cfg.probes_file.as_deref())?;
    require_profile(taps.is_some(), load.nic.is_some())?;
    let extra = taps.as_ref().map_or(0, DirectPlan::hbm_bytes);
    let (config, ledger) = memory(&layout, extra)?;
    let report = super::engine::report(&layout, extra, ledger)?;
    let mut host = load
        .vision
        .as_ref()
        .map(|vs| {
            HostVision::load(
                &crate::safetensors::SafetensorsStore::open(&cfg.model_dir)
                    .map_err(|e| e.to_string())?,
                vs,
                cfg.vision_host_budget_bytes,
            )
        })
        .transpose()?;
    let (_guard, lease) = Lease::acquire_for(load.remote.as_ref().and_then(|r| r.queue_member))?;
    if let Some(remote) = &load.remote {
        remote.inherit_queue_membership()
    }
    // Publish in the card owner. The alias parent cannot report a worker's progress.
    let live = crate::live_report::LiveReporter::for_active_device(&cfg.model_dir);
    live.set_phase("loading", "opening Direct DSpine");
    let arcs = VerifiedArcs::default();
    let mut s = match &load.nic {
        Some(path) => nic::open(path, config, &lease, &arcs)?,
        None => DagSession::open_stock_sram(config)?,
    };
    live.set_phase("loading", "preparing Direct DSpine programs");
    super::engine::publish(&report, &live);
    let mut hooks = None;
    let work = (|| -> Result<()> {
        lease.verify()?;
        if s.has_compact_mme() || fs::read_to_string("/proc/self/maps")?.contains("libSynapse.so") {
            return Err("Direct DSpine needs an isolated stock MME owner".into());
        }
        s.set_completion_spin_limit(Duration::from_millis(10))?;
        let slab = s.alloc_hbm(layout.bytes)?;
        s.install_h6(&tables)?;
        let mut lib = step::Library::new();
        let mut programs = vec![];
        for (w, g) in gs {
            for odd in [false, true] {
                let views = layout.bind(slab.span(), w, odd)?;
                let parts = step::lower(&g, views, &mut lib, &cfg.kernels_dir, host.is_some())?;
                programs.push(((w, odd), parts));
            }
        }
        lease.before_program()?;
        let kernels = lib.stage(&mut s)?;
        let mut code = BTreeMap::new();
        for ((w, odd), parts) in programs {
            let mut list = vec![];
            for p in parts {
                lease.before_program()?;
                let prepared = p.build(&mut s, &kernels).map_err(|e| {
                    format!("T{w} parity {} section {}: {e}", u8::from(odd), list.len())
                })?;
                if cfg.verbose {
                    eprintln!("[gaudium] Direct T{w} parity {} section {}: {} nodes, {} MME descriptors, {:?} credits",u8::from(odd),list.len(),p.len(),p.tiles(),prepared.program.window_increments());
                }
                list.push(prepared);
            }
            code.insert((w, odd), list);
        }
        if let Some(plan) = taps {
            lease.before_program()?;
            hooks = Some(nic::Hooks::bind(&layout, &mut s, &arcs, slab, plan, load.model.fp8_weights)?);
        }
        lease.before_program()?;
        let clear = super::clear::Reset::build(&mut s, slab, layout.bytes, layout.weight_bytes)?;
        let mut runner = Runner {
            live: &live,
            s: &mut s,
            lease: &lease,
            slab,
            layout: &layout,
            code,
            clear,
            images: None,
            hooks: hooks.as_mut(),
            reports: None,
        };
        runner.verify()?;
        let act = fp8_pack::act_path_of(cfg);
        let quant = fp8_pack::cache_dir_of(cfg);
        live.set_phase("loading", "uploading Direct DSpine weights");
        Weights {
            live: &live,
            model: &cfg.model_dir,
            draft: &load.draft,
            act: &act,
            quant: quant.as_deref(),
            cache: cfg.cache_dir.as_deref().filter(|_| !cfg.no_cache),
            verbose: cfg.verbose,
        }
        .upload(runner.s, slab, &layout, &load.model, &lease)?;
        lease.before_program()?;
        live.set_phase("idle", "ready");
        started
            .send(Prepared {
                profile: live.profile_handle(),
                ledger,
                tapped: runner.hooks.is_some(),
            })
            .map_err(|_| "Direct load cancelled")?;
        for request in requests {
            let reply = request.reply.clone();
            live.begin_request(
                    request.prompt.len() as u64,
                    "Qwen3.8 Direct-SCAL",
                    if request.widths.is_empty() {
                        "K=0"
                    } else {
                        "DSpine"
                    },
                );
            let result = runner.request(&load, host.as_mut(), request);
            if let Some(observer) = runner.observer() { observer.finish()?; }
            live.end_request_with(match &result {
                    Ok(Event::Done(r, _)) if r.stopped_by_cancel => "cancelled",
                    Ok(Event::Done(_, _)) => "done",
                    _ => "error",
                });
            match result {
                Ok(event) => {
                    let _ = reply.send(Ok(event));
                }
                Err(e) => {
                    let _ = reply.send(Err(e.to_string()));
                    return Err(e);
                }
            }
        }
        runner.verify()
    })();
    // No command or readout may outlive any of its tensor bindings.
    let retired = hooks.map(nic::Hooks::close).transpose();
    live.set_phase("closing", "releasing Direct DSpine");
    let close = s.close();
    if retired.is_err() || close.is_err() {
        let why = format!(
            "Direct DSpine teardown failed, NIC {retired:?}, owner {close:?}, request {work:?}"
        );
        super::engine::record_failure(&load.teardown, &why);
        return Err(why.into());
    }
    work
}

// A linear verify step commits a contiguous prefix. Its last row supplies
// the next anchor, including when every candidate was accepted.
// TODO(rusty-bends-overhaul): no uncommitted position enters a readout,
// recurrence replay or the drafter's attention history.
pub(super) fn accept(ids: &[u32], predictions: &[u32]) -> Result<usize> {
    if ids.len() != predictions.len() || !matches!(ids.len(), 8 | 16) {
        return Err("invalid Direct verify width".into());
    }
    Ok(1 + ids[1..]
        .iter()
        .zip(predictions)
        .take_while(|(a, b)| a == b)
        .count())
}
fn stopped(flag: &std::sync::atomic::AtomicBool) -> bool {
    signals::term_requested() || flag.load(std::sync::atomic::Ordering::Relaxed)
}
fn done(report: GenReport, vision: Option<VisionReport>) -> Event {
    Event::Done(Box::new(report), vision)
}

impl Runner<'_> {
    fn request(&mut self, load: &Load, host: Option<&mut HostVision>, r: Request) -> Result<Event> {
        use super::{readout::Readout, spec::WidthPolicy};
        let start = Instant::now();
        let p = &r.params;
        let prompt = r.prompt.len();
        let plain = r.widths.is_empty();
        let label = if load.model.fp8_weights {
            "FP8"
        } else {
            "BF16"
        };
        let method = if plain {
            format!("K=0 Direct {label}")
        } else {
            format!(
                "dspine K={} Direct {label}",
                r.widths
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            )
        };
        let mut report = GenReport {
            prompt_tokens: prompt,
            method,
            ..GenReport::default()
        };
        let mut vision = None;
        let flag = &r.stop;
        let cancelled = || stopped(flag);
        if cancelled() || r.max_new == 0 {
            report.stopped_by_cancel = cancelled();
            return Ok(done(report, vision));
        }
        if let Some(t) = self.hooks.as_mut() {
            t.begin(p.insight.clone())?
        }
        if let Some(observer) = self.observer() {
            observer.begin(prompt);
            self.reports = Some(Default::default());
        }
        if let Some(vs) = &load.vision {
            let images = if r.images.is_empty() {
                None
            } else {
                let t0 = Instant::now();
                let host = host.ok_or("no Direct vision encoder")?;
                let im = match Images::encode(host, vs, &r.prompt, &r.images, &cancelled) {
                    Ok(im) => im,
                    Err(_) if cancelled() => {
                        report.stopped_by_cancel = true;
                        return Ok(done(report, None));
                    }
                    Err(e) => return Ok(Event::Rejected(e.to_string())),
                };
                vision = Some(VisionReport {
                    images: r.images.len(),
                    patches: r.images.iter().map(|i| (i.grid_h * i.grid_w) as u64).sum(),
                    image_tokens: im.layout.image_tokens() as u64,
                    encode_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    rope_rows: KV_CHUNK,
                    rope_delta: im.layout.delta,
                    ..Default::default()
                });
                Some(im)
            };
            let before = Instant::now();
            self.install_images(&load.model, vs, images)?;
            if let Some(v) = vision.as_mut() {
                v.rope_ms = before.elapsed().as_secs_f64() * 1000.0
            }
        }
        self.reset()?;
        let mut reader = Readout::new(p, prompt, load.model.vocab);
        let remote = load.remote.as_deref();
        let needs_logits = remote.map_or_else(|| reader.needs_logits(), |c| c.needs_row());
        let mut policy = WidthPolicy::new(&r.widths);
        let mut pos = 0usize;
        let mut odd = false;
        let mut previous = 0;
        let mut next = vec![];
        let mut decode = None;
        let mut tested = [0u64; 15];
        let mut accepted = [0u64; 15];
        let max_width = r.widths.first().copied().unwrap_or(0) as usize;
        let mut step_start = Instant::now();
        while report.generated_tokens.len() < r.max_new {
            if cancelled() {
                report.stopped_by_cancel = true;
                break;
            }
            let prefill = pos < prompt;
            let w = if plain {
                1
            } else if prefill {
                max_width + 1
            } else {
                let k = policy.choose(KV_CHUNK - pos as u64);
                if !r.widths.contains(&k) {
                    return Err("Direct width was not prepared".into());
                }
                k as usize + 1
            };
            if prefill
                && remote
                    .map(|c| c.cancelled(pos as u64))
                    .transpose()?
                    .unwrap_or(false)
            {
                report.stopped_by_cancel = true;
                break;
            }
            let covered = if prefill { (prompt - pos).min(w) } else { w };
            let mut ids = [0u32; 16];
            if prefill {
                ids[..covered].copy_from_slice(&r.prompt[pos..pos + covered]);
            } else {
                ids[..w].copy_from_slice(&next[..w]);
            }
            let t = w as u32;
            if !prefill && !plain {
                if let Some(c) = remote {
                    c.preview(&ids[..w])?;
                } else if p.ghost.is_some() {
                    let inputs = ids[..w].iter().map(|&x| x as i32).collect();
                    let room = (r.max_new - report.generated_tokens.len()) as u64;
                    r.reply
                        .send(Ok(Event::Preview(inputs, room)))
                        .map_err(|_| "Direct preview receiver closed")?;
                }
            }
            let mut votes = self.launch(&ids[..w], pos as u32, odd, previous, prefill)?;
            if prefill {
                self.live.prefill_progress((pos + covered) as u64);
            }
            let mut committed = if prefill { covered } else { 0 };
            let mut outputs = Vec::with_capacity(w);
            if !prefill || pos + covered == prompt {
                let reading = self.measure();
                let first = if prefill { covered - 1 } else { 0 };
                for i in first..covered {
                    if cancelled() {
                        report.stopped_by_cancel = true;
                        break;
                    }
                    if i > first && votes[i - 1] != ids[i] {
                        break;
                    }
                    let mut logits = if needs_logits {
                        self.logits(t, i)?
                    } else {
                        vec![]
                    };
                    let index = report.generated_tokens.len() + outputs.len();
                    let choice = if let Some(c) = remote.filter(|_| needs_logits) {
                        let Some(token) = c.pick(votes[i] as i32, &logits)? else {
                            return Ok(Event::Rejected("Direct host selection refused".into()));
                        };
                        super::readout::Choice {
                            token,
                            probabilities: None,
                        }
                    } else {
                        match reader.pick(
                            &mut report,
                            index,
                            (pos + i + 1) as u32,
                            votes[i],
                            &mut logits,
                        ) {
                            Ok(v) => v,
                            Err(e) => return Ok(Event::Rejected(e)),
                        }
                    };
                    if !(0..V as i32).contains(&choice.token) {
                        return Err("out of range Direct target pick".into());
                    }
                    votes[i] = choice.token as u32;
                    let eos = p.stop_on_eos
                        && (load.model.eos_token_ids.contains(&choice.token)
                            || p.extra_eos_ids.contains(&choice.token));
                    outputs.push(choice);
                    committed = i + 1;
                    if eos {
                        report.stopped_by_eos = true;
                        break;
                    }
                    if index + 1 == r.max_new {
                        break;
                    }
                }
                if let (Some(begin), Some(stats)) = (reading, &mut self.reports) {
                    stats[0].readout += begin.elapsed();
                }
                if outputs.is_empty() && report.stopped_by_cancel {
                    break;
                }
                if !prefill {
                    if !plain && committed > accept(&ids[..w], &votes)? {
                        return Err("accepted a rejected proposal".into());
                    }
                    self.publish(pos, t, committed, odd)?;
                }
                if let Some(stats) = &mut self.reports {
                    let [target, draft] = std::mem::take(stats);
                    if let Some(observer) = self.observer() {
                        let (position, rows) = if prefill { (0, prompt as u32) } else { (pos, t) };
                        observer.commit(start.elapsed(), position, rows, outputs.len(), 0, target, draft);
                    }
                }
                let first_output = report.generated_tokens.len();
                for item in outputs {
                    if let (Some(lp), Some(tap)) = (item.probabilities, &p.logprobs) {
                        tap.push(lp)
                    }
                    report.generated_tokens.push(item.token);
                    if remote.is_none() {
                        r.reply
                            .send(Ok(Event::Token(item.token)))
                            .map_err(|_| "Direct token receiver closed")?;
                    }
                }
                // The grouped readouts and committed tokens travel together,
                // once per drain. The child never queues past a cancellation.
                if let Some(c) = remote {
                    let drafted = if prefill { 0 } else { w as u64 - 1 };
                    if c.block(
                        &report.generated_tokens[first_output..],
                        drafted,
                        p.insight.as_ref(),
                    )? {
                        report.stopped_by_cancel = true;
                    }
                }
                if prefill {
                    let now = Instant::now();
                    report.ttft_ms = (now - start).as_secs_f64() * 1000.;
                    self.live.first_token(Some(report.ttft_ms), 1);
                    report.prefill_tok_s = prompt as f64 / (now - start).as_secs_f64();
                    decode = Some(now);
                    step_start = now;
                } else {
                    report.launches += 1;
                    self.live.step(committed as u64, w as u64 - 1, committed as u64 - 1);
                    if !plain {
                        let a = committed - 1;
                        report.drafted += w as u64 - 1;
                        report.draft_accepted += a as u64;
                        for x in &mut tested[..w - 1] {
                            *x += 1
                        }
                        for x in &mut accepted[..a] {
                            *x += 1
                        }
                        policy.observe(w as u64 - 1, a, step_start.elapsed().as_secs_f64() * 1000.);
                        step_start = Instant::now();
                    }
                }
            }
            if report.stopped_by_eos
                || report.stopped_by_cancel
                || report.generated_tokens.len() == r.max_new
            {
                break;
            }
            if cancelled() {
                report.stopped_by_cancel = true;
                break;
            }
            pos += committed;
            let anchor = votes[committed - 1];
            if plain {
                next = vec![anchor];
            } else {
                previous = (committed - 1) as u32;
                // Teacher-forced prefill and host sampling can override the
                // graph's greedy accept. Replace the complete handoff before
                // running the drafter. Replay uses step parity, not position.
                if prefill || needs_logits {
                    let uploading = self.measure();
                    self.put("tokens", &votes)?;
                    self.put("a_out", &[previous])?;
                    self.put("cursor_out", &[pos as u32])?;
                    if let (Some(begin), Some(stats)) = (uploading, &mut self.reports) {
                        stats[1].upload += begin.elapsed();
                    }
                }
                next = self.next(t, odd, anchor)?;
            }
            odd = !odd;
        }
        if let Some(began) = decode {
            report.decode_ms = began.elapsed().as_secs_f64() * 1000.;
            let emitted = report.generated_tokens.len().saturating_sub(1) as f64;
            if report.launches > 0 {
                report.ms_per_step = report.decode_ms / report.launches as f64;
                report.tokens_per_launch = emitted / report.launches as f64;
                if report.decode_ms > 0.0 {
                    report.decode_tok_s = emitted * 1000. / report.decode_ms
                }
            }
        }
        report.accept_per_pos = accepted
            .iter()
            .zip(tested)
            .take_while(|(_, n)| *n > 0)
            .map(|(n, d)| *n as f64 / d as f64)
            .collect();
        Ok(done(report, vision))
    }
}

// An explicitly staged, authenticated profile may stay idle for a
// same-firmware control run. Requested taps still require an active plan.
fn require_profile(planned: bool, profile: bool) -> Result<()> {
    let options = crate::nic::options::get();
    if planned != profile && (planned || options.observatory || options.any()) {
        return Err("enable Radar, Mind Reader or Observatory together with a staged Direct NIC profile".into());
    }
    Ok(())
}

pub(super) fn plan(
    cfg: &crate::engine::EngineConfig,
    model: &super::ModelSpec,
    dc: &super::DSpineCfg,
    profile: bool,
) -> Result<crate::engine::mem_report::MemReport> {
    let layout = Layout::build(&graphs(model, dc))?;
    let taps = nic::plan(model, cfg.probes_file.as_deref())?;
    require_profile(taps.is_some(), profile)?;
    let extra = taps.as_ref().map_or(0, |p| p.hbm_bytes());
    super::engine::report(&layout, extra, memory(&layout, extra)?.1)
}
