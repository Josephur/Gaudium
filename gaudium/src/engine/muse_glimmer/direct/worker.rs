//! Worker subprocess for routed Muse Glimmer Direct serving (1-lane 1M + multi-lane 4K-8K).
//!
//! A Direct-SCAL owner cannot share a process with Synapse (the SCAL runtime
//! refuses to open when `libSynapse.so` is mapped), so the routed server runs
//! the engine in a child process that never loads Synapse and talks over a
//! private Unix socket. Only token IDs and report scalars cross the boundary.
//! The H6 coefficients travel as the child's stdout file descriptor, which
//! supports the launcher's anonymous H6 memfd without copying it to disk.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::batch::{BatchLaneServer, DirectLaneAdmit};
use crate::{
    engine::{
        EngineConfig, FeedHead, GenEngine, GenParams, GenReport, LaneDone, LaneFeed, LaneJob,
        LaneOut, LaneSteps, LaneView,
    },
    model_spec::ModelSpec,
    vision::{preprocess::PreparedImage, VisionSpec},
};
use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Read, Write},
    os::unix::net::UnixStream,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

type Reply<T> = Result<T, String>;
type Teardown = Arc<Mutex<Option<String>>>;

const OPEN: u8 = 1;
const READY: u8 = 2;
const GENERATE: u8 = 3;
const TOKEN: u8 = 4;
const DONE: u8 = 5;
const ERROR: u8 = 6;
const CLOSE: u8 = 7;
const SET_IMAGES: u8 = 8;
const LANE_SESSION_START: u8 = 9;
const LANE_STEP: u8 = 10;
const LANE_STEP_RESULT: u8 = 11;
const LANE_SESSION_END: u8 = 12;
const VERSION: u64 = u64::from_le_bytes(*b"MGOWNER2");
const H6_PATH: &str = "/proc/self/fd/1";

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}

struct Link {
    read: BufReader<UnixStream>,
    write: BufWriter<UnixStream>,
}

impl Link {
    fn new(socket: UnixStream) -> io::Result<Self> {
        Ok(Self {
            read: BufReader::new(socket.try_clone()?),
            write: BufWriter::new(socket),
        })
    }
    fn tag(&mut self, code: u8) -> io::Result<()> {
        self.write.write_all(&[code])
    }
    fn send_u64(&mut self, n: u64) -> io::Result<()> {
        self.write.write_all(&n.to_le_bytes())
    }
    fn send_u32(&mut self, n: u32) -> io::Result<()> {
        self.write.write_all(&n.to_le_bytes())
    }
    fn send_i32(&mut self, n: i32) -> io::Result<()> {
        self.write.write_all(&n.to_le_bytes())
    }
    fn send_f32(&mut self, n: f32) -> io::Result<()> {
        self.send_u32(n.to_bits())
    }
    fn send_f64(&mut self, n: f64) -> io::Result<()> {
        self.send_u64(n.to_bits())
    }
    fn send_text(&mut self, s: &str) -> io::Result<()> {
        self.send_u64(s.len() as u64)?;
        self.write.write_all(s.as_bytes())
    }
    fn send_path(&mut self, p: &Path) -> io::Result<()> {
        self.send_text(&p.to_string_lossy())
    }
    fn flush(&mut self) -> io::Result<()> {
        self.write.flush()
    }
    fn word<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0; N];
        self.read.read_exact(&mut b)?;
        Ok(b)
    }
    fn recv_u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.word()?))
    }
    fn recv_u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.word()?))
    }
    fn recv_i32(&mut self) -> io::Result<i32> {
        Ok(i32::from_le_bytes(self.word()?))
    }
    fn recv_f32(&mut self) -> io::Result<f32> {
        Ok(f32::from_bits(self.recv_u32()?))
    }
    fn recv_f64(&mut self) -> io::Result<f64> {
        Ok(f64::from_bits(self.recv_u64()?))
    }
    fn recv_text(&mut self) -> io::Result<String> {
        let n = self.recv_u64()? as usize;
        if n > (1 << 20) {
            return Err(bad("worker text too long"));
        }
        let mut buf = vec![0u8; n];
        self.read.read_exact(&mut buf)?;
        String::from_utf8(buf).map_err(|_| bad("worker text not utf-8"))
    }
    fn code(&mut self) -> io::Result<u8> {
        Ok(self.word::<1>()?[0])
    }

    fn send_params(&mut self, p: &GenParams) -> io::Result<()> {
        self.send_u64(p.max_new)?;
        self.send_f32(p.temperature)?;
        self.send_f32(p.top_p)?;
        self.send_u64(p.top_k)?;
        self.send_u64(p.seed)?;
        self.tag(u8::from(p.stop_on_eos))?;
        self.send_u64(p.extra_eos_ids.len() as u64)?;
        for &t in &p.extra_eos_ids {
            self.send_i32(t)?;
        }
        match &p.force_tokens {
            Some(forced) => {
                self.send_u64(forced.len() as u64 + 1)?;
                for &t in forced {
                    self.send_i32(t)?;
                }
            }
            None => self.send_u64(0)?,
        }
        Ok(())
    }

    fn recv_params(&mut self) -> io::Result<GenParams> {
        let max_new = self.recv_u64()?;
        let temperature = self.recv_f32()?;
        let top_p = self.recv_f32()?;
        let top_k = self.recv_u64()?;
        let seed = self.recv_u64()?;
        let stop_on_eos = self.code()? != 0;
        let n_eos = self.recv_u64()? as usize;
        let mut extra_eos_ids = Vec::with_capacity(n_eos);
        for _ in 0..n_eos {
            extra_eos_ids.push(self.recv_i32()?);
        }
        let force_len = self.recv_u64()?;
        let force_tokens = if force_len == 0 {
            None
        } else {
            let mut forced = Vec::with_capacity((force_len - 1) as usize);
            for _ in 0..force_len - 1 {
                forced.push(self.recv_i32()?);
            }
            Some(forced)
        };
        let mut params = GenParams::default();
        params.max_new = max_new;
        params.temperature = temperature;
        params.top_p = top_p;
        params.top_k = top_k;
        params.seed = seed;
        params.stop_on_eos = stop_on_eos;
        params.extra_eos_ids = extra_eos_ids;
        params.force_tokens = force_tokens;
        Ok(params)
    }

    fn send_report(&mut self, report: &GenReport, include_tokens: bool) -> io::Result<()> {
        self.send_u64(report.prompt_tokens as u64)?;
        self.send_u64(report.generated_tokens.len() as u64)?;
        if include_tokens {
            for &t in &report.generated_tokens {
                self.send_i32(t)?;
            }
        }
        self.send_f64(report.ttft_ms)?;
        self.send_f64(report.prefill_tok_s)?;
        self.send_f64(report.decode_ms)?;
        self.send_f64(report.decode_tok_s)?;
        self.send_f64(report.ms_per_step)?;
        self.tag(u8::from(report.stopped_by_eos))?;
        self.tag(u8::from(report.stopped_by_cancel))?;
        self.send_u64(report.launches)?;
        self.send_f64(report.tokens_per_launch)?;
        self.send_text(&report.method)?;
        Ok(())
    }

    fn recv_report(&mut self, generated: Option<Vec<i32>>) -> io::Result<GenReport> {
        let mut report = GenReport::default();
        report.prompt_tokens = self.recv_u64()? as usize;
        let n = self.recv_u64()? as usize;
        match generated {
            Some(toks) => {
                if n != toks.len() {
                    return Err(bad("worker token count mismatch"));
                }
                report.generated_tokens = toks;
            }
            None => {
                let mut toks = Vec::with_capacity(n);
                for _ in 0..n {
                    toks.push(self.recv_i32()?);
                }
                report.generated_tokens = toks;
            }
        }
        report.ttft_ms = self.recv_f64()?;
        report.prefill_tok_s = self.recv_f64()?;
        report.decode_ms = self.recv_f64()?;
        report.decode_tok_s = self.recv_f64()?;
        report.ms_per_step = self.recv_f64()?;
        report.stopped_by_eos = self.code()? != 0;
        report.stopped_by_cancel = self.code()? != 0;
        report.launches = self.recv_u64()?;
        report.tokens_per_launch = self.recv_f64()?;
        report.method = self.recv_text()?;
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Parent side: a GenEngine proxy owning the child process.
// ---------------------------------------------------------------------------

struct Proxy {
    link: Link,
    child: Child,
    spec: ModelSpec,
    vision_spec: Option<VisionSpec>,
    pending_images: Vec<PreparedImage>,
    max_ctx: u64,
    lanes: usize,
    ledger: [u64; 5],
    teardown: Teardown,
    broken: bool,
}

pub fn start(cfg: &EngineConfig, h6: &Path) -> Reply<Box<dyn GenEngine>> {
    let spec = super::descriptor(cfg)?;
    let lanes = cfg.lanes.max(1);
    let (mem_report, planned_total): (crate::engine::mem_report::MemReport, u64) = if lanes > 1 {
        super::batch::plan_report_batch(lanes as u32, cfg.max_ctx as u32)?
    } else {
        super::engine::plan_report()?
    };
    if !mem_report.matches_plan(planned_total) {
        return Err("Muse Glimmer Direct memory plan does not match its layout total".into());
    }
    mem_report.log_plan();
    mem_report.publish_live(&crate::live_report::LiveReporter::for_active_device(&cfg.model_dir));
    let h6_file = File::open(h6).map_err(|e| format!("open Direct H6: {e}"))?;
    let (parent, socket) = UnixStream::pair().map_err(|e| e.to_string())?;
    let link = Link::new(parent).map_err(|e| e.to_string())?;
    let child = Command::new("/proc/self/exe")
        .arg("--mg-direct-worker")
        .stdin(Stdio::from(std::os::unix::io::OwnedFd::from(socket)))
        .stdout(Stdio::from(h6_file))
        .spawn()
        .map_err(|e| format!("spawn Muse Glimmer Direct worker: {e}"))?;
    let teardown: Teardown = cfg.teardown_err.clone().unwrap_or_default();
    let vision_spec = if lanes == 1 {
        super::super::vision::vision_spec(&spec)
    } else {
        None
    };
    let mut proxy = Proxy {
        link,
        child,
        spec: spec.clone(),
        vision_spec,
        pending_images: Vec::new(),
        max_ctx: cfg.max_ctx,
        lanes: lanes as usize,
        ledger: [0; 5],
        teardown,
        broken: false,
    };
    let init = (|| -> io::Result<Reply<()>> {
        proxy.link.tag(OPEN)?;
        proxy.link.send_u64(VERSION)?;
        proxy.link.send_path(&cfg.model_dir)?;
        proxy.link.send_path(&cfg.kernels_dir)?;
        proxy.link.send_u64(cfg.max_ctx)?;
        proxy.link.send_u64(lanes)?;
        proxy.link.flush()?;
        match proxy.link.code()? {
            READY => {
                for n in &mut proxy.ledger {
                    *n = proxy.link.recv_u64()?;
                }
                if proxy.link.recv_u64()? != VERSION {
                    return Ok(Err("incompatible Muse Glimmer Direct worker".into()));
                }
                Ok(Ok(()))
            }
            ERROR => Ok(Err(proxy.link.recv_text()?)),
            _ => Err(bad("Muse Glimmer Direct worker missing readiness")),
        }
    })();
    match init {
        Ok(Ok(())) => Ok(Box::new(proxy)),
        Ok(Err(e)) => {
            let _ = proxy.child.kill();
            Err(e)
        }
        Err(e) => {
            let _ = proxy.child.kill();
            Err(format!("start Muse Glimmer Direct worker: {e}"))
        }
    }
}

impl Drop for Proxy {
    fn drop(&mut self) {
        let _ = self.link.tag(CLOSE);
        let _ = self.link.flush();
        for _ in 0..100 {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) => std::thread::sleep(Duration::from_millis(50)),
                Err(_) => return,
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn publish_views(
    active: &[Option<LaneJob>],
    prompt_lens: &[u64],
    generated: &[u64],
    feed: &mut dyn LaneFeed,
) {
    let views: Vec<LaneView> = active
        .iter()
        .enumerate()
        .map(|(i, slot)| match slot {
            Some(job) => LaneView {
                state: if generated[i] > 0 { "decode" } else { "prefill" },
                job: Some(job.id),
                prompt_tokens: prompt_lens[i],
                generated: generated[i],
                reused: 0,
                busy: true,
            },
            None => LaneView {
                state: "free",
                ..LaneView::default()
            },
        })
        .collect();
    feed.lanes(&views);
}

fn fail_active(active: &mut [Option<LaneJob>], err: &str) {
    for slot in active.iter_mut() {
        if let Some(mut job) = slot.take() {
            (job.out)(LaneOut::Done(Box::new(LaneDone {
                report: Err(err.to_string()),
                vision: None,
                prefix: None,
                host_tier: None,
            })));
        }
    }
}

impl GenEngine for Proxy {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn vision_spec(&self) -> Option<&VisionSpec> {
        self.vision_spec.as_ref()
    }
    fn set_request_images(&mut self, images: Vec<PreparedImage>) -> Reply<()> {
        if self.vision_spec.is_none() && !images.is_empty() {
            return Err("this Muse Glimmer Direct configuration has no vision tower".into());
        }
        self.pending_images = images;
        Ok(())
    }
    fn max_ctx(&self) -> u64 {
        self.max_ctx
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }
    fn lanes(&self) -> usize {
        self.lanes
    }
    fn is_poisoned(&self) -> bool {
        self.broken
    }
    fn teardown_status(&self) -> Option<Teardown> {
        Some(self.teardown.clone())
    }
    fn generate_cancellable(
        &mut self,
        prompt: &[i32],
        p: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Reply<GenReport> {
        if self.broken {
            return Err("closed Muse Glimmer Direct worker".into());
        }
        let run = (|| -> io::Result<Reply<GenReport>> {
            let images = std::mem::take(&mut self.pending_images);
            if self.lanes == 1 {
                self.link.tag(SET_IMAGES)?;
                self.link.send_u64(images.len() as u64)?;
                for img in &images {
                    self.link.send_u64(img.grid_h as u64)?;
                    self.link.send_u64(img.grid_w as u64)?;
                    self.link.send_u64(img.row_len as u64)?;
                    self.link.send_u64(img.merge as u64)?;
                    self.link.send_u64(img.width as u64)?;
                    self.link.send_u64(img.height as u64)?;
                    self.link.send_u64(img.pixels.len() as u64)?;
                    let bytes: Vec<u8> = img.pixels.iter().flat_map(|v| v.to_le_bytes()).collect();
                    self.link.write.write_all(&bytes)?;
                }
            }
            self.link.tag(GENERATE)?;
            self.link.send_u64(prompt.len() as u64)?;
            for &t in prompt {
                self.link.send_i32(t)?;
            }
            self.link.send_params(p)?;
            self.link.flush()?;
            let mut generated = Vec::new();
            loop {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    self.broken = true;
                    return Ok(Err("request cancelled".into()));
                }
                match self.link.code()? {
                    TOKEN => {
                        let id = self.link.recv_i32()?;
                        generated.push(id);
                        on_token(id);
                    }
                    DONE => {
                        let report = self.link.recv_report(Some(generated))?;
                        return Ok(Ok(report));
                    }
                    ERROR => return Ok(Err(self.link.recv_text()?)),
                    _ => return Err(bad("unexpected Muse Glimmer Direct worker frame")),
                }
            }
        })();
        match run {
            Ok(Ok(report)) => Ok(report),
            Ok(Err(e)) => {
                if e != "request cancelled" {
                    self.broken = true;
                }
                Err(e)
            }
            Err(e) => {
                self.broken = true;
                Err(format!("Muse Glimmer Direct worker link: {e}"))
            }
        }
    }

    fn serve_lanes(&mut self, feed: &mut dyn LaneFeed) -> Reply<()> {
        if self.lanes <= 1 {
            return crate::engine::serve_lanes_serially(self, feed);
        }
        if self.broken {
            return Err("closed Muse Glimmer Direct worker".into());
        }
        let b = self.lanes;
        let mut active: Vec<Option<LaneJob>> = (0..b).map(|_| None).collect();
        let mut prompt_lens = vec![0u64; b];
        let mut generated = vec![0u64; b];
        let mut lane_steps = vec![LaneSteps::default(); b];
        let mut exclusive_active = false;

        let res = (|| -> Reply<()> {
            self.link
                .tag(LANE_SESSION_START)
                .and_then(|_| self.link.flush())
                .map_err(|e| format!("Direct worker session start: {e}"))?;
            loop {
                let mut cancels = Vec::new();
                for (i, slot) in active.iter().enumerate() {
                    if let Some(job) = slot {
                        if job.cancel.load(Ordering::Relaxed) {
                            cancels.push(i);
                        }
                    }
                }
                let mut admit_indices = Vec::new();
                while !exclusive_active {
                    let Some(free_idx) = active.iter().position(|s| s.is_none()) else {
                        break;
                    };
                    let idle = active.iter().all(|s| s.is_none());
                    match feed.head(idle) {
                        FeedHead::End => {
                            if idle {
                                self.link
                                    .tag(LANE_SESSION_END)
                                    .and_then(|_| self.link.flush())
                                    .map_err(|e| format!("Direct worker session end: {e}"))?;
                                match self.link.code().map_err(|e| e.to_string())? {
                                    DONE => {
                                        publish_views(&active, &prompt_lens, &generated, feed);
                                        return Ok(());
                                    }
                                    ERROR => {
                                        return Err(self
                                            .link
                                            .recv_text()
                                            .unwrap_or_else(|_| "worker error".into()));
                                    }
                                    _ => return Err("unexpected frame ending lane session".into()),
                                }
                            }
                            break;
                        }
                        FeedHead::Empty => break,
                        FeedHead::Job { exclusive } => {
                            if exclusive && !idle {
                                break;
                            }
                            let Some(mut job) = feed.take() else {
                                break;
                            };
                            if job.has_images() {
                                (job.out)(LaneOut::Done(Box::new(LaneDone {
                                    report: Err(
                                        "batched Muse Glimmer Direct is text-only; use --parallel 1 for vision".into(),
                                    ),
                                    vision: None,
                                    prefix: None,
                                    host_tier: None,
                                })));
                                continue;
                            }
                            if job.prompt.is_empty() || job.prompt.len() >= self.max_ctx as usize {
                                (job.out)(LaneOut::Done(Box::new(LaneDone {
                                    report: Err(format!(
                                        "prompt length {} out of range 1..{}",
                                        job.prompt.len(),
                                        self.max_ctx
                                    )),
                                    vision: None,
                                    prefix: None,
                                    host_tier: None,
                                })));
                                continue;
                            }
                            (job.out)(LaneOut::Started { lane: free_idx, steps: true });
                            prompt_lens[free_idx] = job.prompt.len() as u64;
                            generated[free_idx] = 0;
                            lane_steps[free_idx] = LaneSteps::default();
                            active[free_idx] = Some(job);
                            admit_indices.push(free_idx);
                            if exclusive {
                                exclusive_active = true;
                                break;
                            }
                        }
                    }
                }
                if active.iter().all(|s| s.is_none()) {
                    if matches!(feed.head(true), FeedHead::End) {
                        self.link
                            .tag(LANE_SESSION_END)
                            .and_then(|_| self.link.flush())
                            .map_err(|e| format!("Direct worker session end: {e}"))?;
                        let _ = self.link.code();
                        publish_views(&active, &prompt_lens, &generated, feed);
                        return Ok(());
                    }
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                }
                if !admit_indices.is_empty() {
                    publish_views(&active, &prompt_lens, &generated, feed);
                }

                // Send LANE_STEP
                let send_res = (|| -> io::Result<()> {
                    self.link.tag(LANE_STEP)?;
                    self.link.send_u64(admit_indices.len() as u64)?;
                    for &idx in &admit_indices {
                        let job = active[idx].as_ref().unwrap();
                        self.link.send_u64(idx as u64)?;
                        self.link.send_u64(job.prompt.len() as u64)?;
                        for &t in &job.prompt {
                            self.link.send_i32(t)?;
                        }
                        self.link.send_params(&job.params)?;
                    }
                    self.link.send_u64(cancels.len() as u64)?;
                    for &idx in &cancels {
                        self.link.send_u64(idx as u64)?;
                    }
                    self.link.flush()
                })();
                if let Err(e) = send_res {
                    return Err(format!("Direct worker lane step send: {e}"));
                }

                // Receive LANE_STEP_RESULT
                match self.link.code().map_err(|e| format!("Direct worker lane step recv: {e}"))? {
                    LANE_STEP_RESULT => {
                        let n_toks = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                        for _ in 0..n_toks {
                            let idx = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                            let tok = self.link.recv_i32().map_err(|e| e.to_string())?;
                            if let Some(job) = active.get_mut(idx).and_then(|s| s.as_mut()) {
                                generated[idx] += 1;
                                (job.out)(LaneOut::Token(tok));
                                lane_steps[idx].report(generated[idx], 0, 0, &mut job.out);
                            }
                        }
                        let n_dones = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                        for _ in 0..n_dones {
                            let idx = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                            let report = self.link.recv_report(None).map_err(|e| e.to_string())?;
                            if let Some(mut job) = active.get_mut(idx).and_then(|s| s.take()) {
                                prompt_lens[idx] = 0;
                                generated[idx] = 0;
                                (job.out)(LaneOut::Done(Box::new(LaneDone {
                                    report: Ok(report),
                                    vision: None,
                                    prefix: None,
                                    host_tier: None,
                                })));
                            }
                        }
                        if exclusive_active && active.iter().all(|s| s.is_none()) {
                            exclusive_active = false;
                        }
                        if n_toks > 0 || n_dones > 0 {
                            publish_views(&active, &prompt_lens, &generated, feed);
                        }
                    }
                    ERROR => {
                        let msg = self
                            .link
                            .recv_text()
                            .unwrap_or_else(|_| "Direct worker error".into());
                        return Err(msg);
                    }
                    _ => return Err("unexpected frame during Direct worker lane step".into()),
                }
            }
        })();

        if let Err(ref e) = res {
            self.broken = true;
            fail_active(&mut active, e);
            publish_views(&active, &prompt_lens, &generated, feed);
        }
        res
    }
}

// ---------------------------------------------------------------------------
// Worker side (`gaudium --mg-direct-worker`, a fresh process with no Synapse)
// ---------------------------------------------------------------------------

pub fn serve_worker() -> Reply<()> {
    use std::os::unix::io::{FromRawFd, OwnedFd};
    let fd = unsafe { OwnedFd::from_raw_fd(0) };
    let socket = UnixStream::from(fd);
    let mut link = Link::new(socket).map_err(|e| e.to_string())?;
    serve(&mut link)
}

fn serve(link: &mut Link) -> Reply<()> {
    let opened = (|| -> io::Result<Reply<(EngineConfig, PathBuf, u64)>> {
        if link.code()? != OPEN || link.recv_u64()? != VERSION {
            return Err(bad("bad Muse Glimmer Direct worker open frame"));
        }
        let model_dir = PathBuf::from(link.recv_text()?);
        let kernels_dir = PathBuf::from(link.recv_text()?);
        let max_ctx = link.recv_u64()?;
        let lanes = link.recv_u64()?.max(1);
        let mut cfg = EngineConfig::new(model_dir, kernels_dir);
        cfg.max_ctx = max_ctx;
        cfg.lanes = lanes;
        Ok(Ok((cfg, PathBuf::from(H6_PATH), lanes)))
    })();
    let (cfg, h6, lanes) = match opened {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            let _ = link.tag(ERROR);
            let _ = link.send_text(&e);
            let _ = link.flush();
            return Err(e);
        }
        Err(e) => return Err(format!("Muse Glimmer Direct worker open: {e}")),
    };

    if lanes > 1 {
        let mut batch_srv = match BatchLaneServer::load(&cfg, &h6, lanes as u32) {
            Ok(s) => s,
            Err(e) => {
                let _ = link.tag(ERROR);
                let _ = link.send_text(&e);
                let _ = link.flush();
                return Err(e);
            }
        };
        let ledger = batch_srv.hbm_bytes();
        let ready = (|| -> io::Result<()> {
            link.tag(READY)?;
            for n in ledger {
                link.send_u64(n)?;
            }
            link.send_u64(VERSION)?;
            link.flush()
        })();
        if let Err(e) = ready {
            let _ = batch_srv.close();
            return Err(format!("Muse Glimmer Direct batch worker ready: {e}"));
        }
        loop {
            let code = match link.code() {
                Ok(c) => c,
                Err(_) => break,
            };
            match code {
                CLOSE => break,
                LANE_SESSION_START => {
                    if let Err(e) = serve_batch_session(link, &mut batch_srv) {
                        let _ = link.tag(ERROR);
                        let _ = link.send_text(&e);
                        let _ = link.flush();
                        break;
                    }
                }
                GENERATE => {
                    if let Err(e) = serve_one_batch(link, &mut batch_srv) {
                        let _ = link.tag(ERROR);
                        let _ = link.send_text(&e);
                        let _ = link.flush();
                        break;
                    }
                }
                _ => {
                    let _ = batch_srv.close();
                    return Err("unexpected Muse Glimmer Direct batch worker frame".into());
                }
            }
        }
        let _ = batch_srv.close();
        return Ok(());
    }

    let mut engine = match super::load(&cfg, &h6) {
        Ok(engine) => engine,
        Err(e) => {
            let _ = link.tag(ERROR);
            let _ = link.send_text(&e);
            let _ = link.flush();
            return Err(e);
        }
    };
    let ledger = engine.hbm_bytes();
    let ready = (|| -> io::Result<()> {
        link.tag(READY)?;
        for n in ledger {
            link.send_u64(n)?;
        }
        link.send_u64(VERSION)?;
        link.flush()
    })();
    if let Err(e) = ready {
        return Err(format!("Muse Glimmer Direct worker ready: {e}"));
    }
    loop {
        let code = match link.code() {
            Ok(c) => c,
            Err(_) => break,
        };
        match code {
            CLOSE => break,
            SET_IMAGES => {
                if let Err(e) = serve_images(link, engine.as_mut()) {
                    let _ = link.tag(ERROR);
                    let _ = link.send_text(&e);
                    let _ = link.flush();
                    break;
                }
            }
            GENERATE => {
                if let Err(e) = serve_one(link, engine.as_mut()) {
                    let _ = link.tag(ERROR);
                    let _ = link.send_text(&e);
                    let _ = link.flush();
                    break;
                }
            }
            _ => return Err("unexpected Muse Glimmer Direct worker frame".into()),
        }
    }
    drop(engine);
    Ok(())
}

fn serve_batch_session(link: &mut Link, srv: &mut BatchLaneServer) -> Reply<()> {
    loop {
        match link.code().map_err(|e| format!("batch session read: {e}"))? {
            LANE_SESSION_END => {
                srv.clear_all();
                link.tag(DONE)
                    .and_then(|_| link.flush())
                    .map_err(|e| format!("batch session end ack: {e}"))?;
                return Ok(());
            }
            LANE_STEP => {
                let n_admits = link.recv_u64().map_err(|e| e.to_string())? as usize;
                let mut admits = Vec::with_capacity(n_admits);
                for _ in 0..n_admits {
                    let lane = link.recv_u64().map_err(|e| e.to_string())? as usize;
                    let plen = link.recv_u64().map_err(|e| e.to_string())? as usize;
                    let mut prompt = Vec::with_capacity(plen);
                    for _ in 0..plen {
                        prompt.push(link.recv_i32().map_err(|e| e.to_string())?);
                    }
                    let params = link.recv_params().map_err(|e| e.to_string())?;
                    admits.push(DirectLaneAdmit {
                        lane,
                        prompt,
                        params,
                    });
                }
                let n_cancels = link.recv_u64().map_err(|e| e.to_string())? as usize;
                let mut cancels = Vec::with_capacity(n_cancels);
                for _ in 0..n_cancels {
                    cancels.push(link.recv_u64().map_err(|e| e.to_string())? as usize);
                }
                let step = srv
                    .step_lanes(admits, &cancels)
                    .map_err(|e| e.to_string())?;
                let send = (|| -> io::Result<()> {
                    link.tag(LANE_STEP_RESULT)?;
                    link.send_u64(step.tokens.len() as u64)?;
                    for &(lane, tok) in &step.tokens {
                        link.send_u64(lane as u64)?;
                        link.send_i32(tok)?;
                    }
                    link.send_u64(step.dones.len() as u64)?;
                    for (lane, report) in &step.dones {
                        link.send_u64(*lane as u64)?;
                        link.send_report(report, true)?;
                    }
                    link.flush()
                })();
                send.map_err(|e| format!("batch step reply: {e}"))?;
            }
            CLOSE => {
                srv.clear_all();
                return Ok(());
            }
            _ => return Err("unexpected frame in batch lane session".into()),
        }
    }
}

fn serve_one_batch(link: &mut Link, srv: &mut BatchLaneServer) -> Reply<()> {
    let n = link.recv_u64().map_err(|e| e.to_string())? as usize;
    let mut prompt = Vec::with_capacity(n);
    for _ in 0..n {
        prompt.push(link.recv_i32().map_err(|e| e.to_string())?);
    }
    let params = link.recv_params().map_err(|e| e.to_string())?;
    srv.clear_all();
    let mut admits = vec![DirectLaneAdmit {
        lane: 0,
        prompt,
        params,
    }];
    loop {
        let step = srv
            .step_lanes(std::mem::take(&mut admits), &[])
            .map_err(|e| e.to_string())?;
        for &(_, tok) in &step.tokens {
            send_token(link, tok).map_err(|e| e.to_string())?;
        }
        if let Some((_, report)) = step.dones.into_iter().next() {
            link.tag(DONE)
                .and_then(|_| link.send_report(&report, false))
                .and_then(|_| link.flush())
                .map_err(|e| e.to_string())?;
            return Ok(());
        }
    }
}

fn serve_images(link: &mut Link, engine: &mut dyn GenEngine) -> Reply<()> {
    let frame = (|| -> io::Result<Reply<Vec<PreparedImage>>> {
        let n = link.recv_u64()? as usize;
        if n > 64 {
            return Err(bad("worker image count too large"));
        }
        let mut images = Vec::with_capacity(n);
        for _ in 0..n {
            let grid_h = link.recv_u64()? as usize;
            let grid_w = link.recv_u64()? as usize;
            let row_len = link.recv_u64()? as usize;
            let merge = link.recv_u64()? as usize;
            let width = link.recv_u64()? as usize;
            let height = link.recv_u64()? as usize;
            let npx = link.recv_u64()? as usize;
            if npx > (1 << 28) {
                return Err(bad("worker image too large"));
            }
            let mut bytes = vec![0u8; npx * 2];
            link.read.read_exact(&mut bytes)?;
            let pixels: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|p| u16::from_le_bytes([p[0], p[1]]))
                .collect();
            images.push(PreparedImage {
                src_width: width,
                src_height: height,
                width,
                height,
                grid_h,
                grid_w,
                row_len,
                merge,
                pixels,
            });
        }
        Ok(Ok(images))
    })();
    let images = match frame {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return Err(e),
        Err(e) => return Err(format!("Muse Glimmer Direct worker images: {e}")),
    };
    engine.set_request_images(images)
}

fn serve_one(link: &mut Link, engine: &mut dyn GenEngine) -> Reply<()> {
    let frame = (|| -> io::Result<Reply<(Vec<i32>, GenParams)>> {
        let n = link.recv_u64()? as usize;
        if n > (1 << 21) {
            return Err(bad("worker prompt too long"));
        }
        let mut prompt = Vec::with_capacity(n);
        for _ in 0..n {
            prompt.push(link.recv_i32()?);
        }
        let params = link.recv_params()?;
        Ok(Ok((prompt, params)))
    })();
    let (prompt, params) = match frame {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return Err(e),
        Err(e) => return Err(format!("Muse Glimmer Direct worker request: {e}")),
    };
    let stop = Arc::new(AtomicBool::new(false));
    let result = engine.generate_cancellable(&prompt, &params, Some(&stop), &mut |id| {
        if send_token(link, id).is_err() {
            stop.store(true, Ordering::Relaxed);
        }
    });
    match result {
        Ok(report) => {
            let done = (|| -> io::Result<()> {
                link.tag(DONE)?;
                link.send_report(&report, false)?;
                link.flush()
            })();
            done.map_err(|e| format!("Muse Glimmer Direct worker reply: {e}"))
        }
        Err(e) => Err(e),
    }
}

fn send_token(link: &mut Link, id: i32) -> io::Result<()> {
    link.tag(TOKEN)?;
    link.send_i32(id)?;
    link.flush()
}
