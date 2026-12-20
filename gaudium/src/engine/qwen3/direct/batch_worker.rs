//! Worker subprocess for routed multi-lane Qwen 3.8 27B Direct-SCAL serving (`--parallel 2..=64`).
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::batch::{Q3BatchLaneServer, Q3LaneAdmit};
use crate::{
    engine::{
        EngineConfig, FeedHead, GenEngine, GenParams, GenReport, LaneDone, LaneFeed, LaneJob,
        LaneOut, LaneSteps, LaneView,
    },
    model_spec::ModelSpec,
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

use crate::engine::direct_owner;
const READY: u8 = 2;
const GENERATE: u8 = 3;
const TOKEN: u8 = 4;
const DONE: u8 = 5;
const ERROR: u8 = 6;
const CLOSE: u8 = 7;
const LANE_SESSION_START: u8 = 9;
const LANE_STEP: u8 = 10;
const LANE_STEP_RESULT: u8 = 11;
const LANE_SESSION_END: u8 = 12;
const VERSION: u64 = u64::from_le_bytes(*b"Q3BDRAW1");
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
    fn tag(&mut self, code: u8) -> io::Result<()> { self.write.write_all(&[code]) }
    fn send_u64(&mut self, n: u64) -> io::Result<()> { self.write.write_all(&n.to_le_bytes()) }
    fn send_u32(&mut self, n: u32) -> io::Result<()> { self.write.write_all(&n.to_le_bytes()) }
    fn send_i32(&mut self, n: i32) -> io::Result<()> { self.write.write_all(&n.to_le_bytes()) }
    fn send_f32(&mut self, n: f32) -> io::Result<()> { self.send_u32(n.to_bits()) }
    fn send_f64(&mut self, n: f64) -> io::Result<()> { self.send_u64(n.to_bits()) }
    fn send_text(&mut self, s: &str) -> io::Result<()> {
        self.send_u64(s.len() as u64)?;
        self.write.write_all(s.as_bytes())
    }
    fn send_path(&mut self, p: &Path) -> io::Result<()> { self.send_text(&p.to_string_lossy()) }
    fn flush(&mut self) -> io::Result<()> { self.write.flush() }
    fn word<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0; N];
        self.read.read_exact(&mut b)?;
        Ok(b)
    }
    fn recv_u64(&mut self) -> io::Result<u64> { Ok(u64::from_le_bytes(self.word()?)) }
    fn recv_u32(&mut self) -> io::Result<u32> { Ok(u32::from_le_bytes(self.word()?)) }
    fn recv_i32(&mut self) -> io::Result<i32> { Ok(i32::from_le_bytes(self.word()?)) }
    fn recv_f32(&mut self) -> io::Result<f32> { Ok(f32::from_bits(self.recv_u32()?)) }
    fn recv_f64(&mut self) -> io::Result<f64> { Ok(f64::from_bits(self.recv_u64()?)) }
    fn recv_text(&mut self) -> io::Result<String> {
        let n = self.recv_u64()? as usize;
        if n > (1 << 20) {
            return Err(bad("worker text too long"));
        }
        let mut buf = vec![0u8; n];
        self.read.read_exact(&mut buf)?;
        String::from_utf8(buf).map_err(|_| bad("worker text not utf-8"))
    }
    fn code(&mut self) -> io::Result<u8> { Ok(self.word::<1>()?[0]) }

    fn send_params(&mut self, p: &GenParams) -> io::Result<()> {
        self.send_u64(p.max_new)?;
        self.send_f32(p.temperature)?;
        self.send_f32(p.top_p)?;
        self.send_f32(p.min_p)?;
        self.tag(u8::from(p.coupled) | (u8::from(p.draft_trunc) << 1))?;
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
        let min_p = self.recv_f32()?;
        let sampling = self.code()?;
        if sampling > 3 {
            return Err(bad("unknown Direct sampler flags"));
        }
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
        params.min_p = min_p;
        params.coupled = sampling & 1 != 0;
        params.draft_trunc = sampling & 2 != 0;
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

struct Proxy {
    link: Link,
    child: Child,
    spec: ModelSpec,
    max_ctx: u64,
    lanes: usize,
    ledger: [u64; 5],
    teardown: Teardown,
    broken: bool,
}

pub fn start(cfg: &EngineConfig, h6: &Path) -> Reply<Box<dyn GenEngine>> {
    start_with_grant(cfg, h6, None)
}

pub(crate) fn start_with_grant(
    cfg: &EngineConfig,
    h6: &Path,
    grant: direct_owner::Grant<'_>,
) -> Reply<Box<dyn GenEngine>> {
    crate::nic::options::untapped_reason("Qwen3.8 Direct batch", "its step taps are not wired yet")?;
    let spec = crate::engine::model_spec(&cfg.model_dir)?;
    let lanes = cfg.lanes.max(1);
    let (mem_report, planned_total): (crate::engine::mem_report::MemReport, u64) = super::batch::plan_report_batch(lanes as u32, cfg.max_ctx as u32)?;
    if !mem_report.matches_plan(planned_total) {
        return Err("Qwen3.8 Direct batch memory plan does not match layout total".into());
    }
    mem_report.log_plan();
    let h6_file = File::open(h6).map_err(|e| format!("open Direct H6: {e}"))?;
    let (parent, socket) = UnixStream::pair().map_err(|e| e.to_string())?;
    let link = Link::new(parent).map_err(|e| e.to_string())?;
    let mut cmd = Command::new("/proc/self/exe");
    direct_owner::stock_environment(&mut cmd)?;
    let open = direct_owner::configure(&mut cmd, grant)?;
    let child = cmd
        .arg("--q3-direct-batch-worker")
        .stdin(Stdio::from(std::os::unix::io::OwnedFd::from(socket)))
        .stdout(Stdio::from(h6_file))
        .spawn()
        .map_err(|e| format!("spawn Qwen3.8 Direct batch worker: {e}"))?;
    drop(cmd);
    let teardown: Teardown = cfg.teardown_err.clone().unwrap_or_default();
    let mut proxy = Proxy {
        link,
        child,
        spec,
        max_ctx: cfg.max_ctx,
        lanes: lanes as usize,
        ledger: [0; 5],
        teardown,
        broken: false,
    };
    let init = (|| -> io::Result<Reply<()>> {
        proxy.link.tag(open)?;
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
                    return Ok(Err("incompatible Qwen3.8 Direct batch worker".into()));
                }
                Ok(Ok(()))
            }
            ERROR => Ok(Err(proxy.link.recv_text()?)),
            _ => Err(bad("Qwen3.8 Direct batch worker missing readiness")),
        }
    })();
    match init {
        Ok(Ok(())) if proxy.ledger == mem_report.totals() => Ok(Box::new(proxy)),
        Ok(Ok(())) => Err("Direct worker memory ledger differs from its plan".into()),
        Ok(Err(e)) => {
            Err(e)
        }
        Err(e) => {
            Err(format!("start Qwen3.8 Direct batch worker: {e}"))
        }
    }
}

impl Drop for Proxy {
    fn drop(&mut self) {
        let _ = self.link.tag(CLOSE);
        let _ = self.link.flush();
        direct_owner::finish_child(&mut self.child, self.link.read.get_ref(), &self.teardown);
    }
}

fn publish_views(active: &[Option<LaneJob>], prompt_lens: &[u64], generated: &[u64], feed: &mut dyn LaneFeed) {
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
            None => LaneView { state: "free", ..LaneView::default() },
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
    fn spec(&self) -> &ModelSpec { &self.spec }
    fn max_ctx(&self) -> u64 { self.max_ctx }
    fn hbm_bytes(&self) -> [u64; 5] { self.ledger }
    fn lanes(&self) -> usize { self.lanes }
    fn is_poisoned(&self) -> bool { self.broken }
    fn teardown_status(&self) -> Option<Teardown> { Some(self.teardown.clone()) }

    fn generate_cancellable(
        &mut self,
        prompt: &[i32],
        p: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Reply<GenReport> {
        if self.broken {
            return Err("closed Qwen3.8 Direct batch worker".into());
        }
        let run = (|| -> io::Result<Reply<GenReport>> {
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
                    DONE => return Ok(Ok(self.link.recv_report(Some(generated))?)),
                    ERROR => return Ok(Err(self.link.recv_text()?)),
                    _ => return Err(bad("unexpected Qwen3.8 Direct batch worker frame")),
                }
            }
        })();
        match run {
            Ok(Ok(r)) => Ok(r),
            Ok(Err(e)) => {
                if e != "request cancelled" {
                    self.broken = true;
                }
                Err(e)
            }
            Err(e) => {
                self.broken = true;
                Err(format!("Qwen3.8 Direct batch worker link: {e}"))
            }
        }
    }

    fn serve_lanes(&mut self, feed: &mut dyn LaneFeed) -> Reply<()> {
        if self.broken {
            return Err("closed Qwen3.8 Direct batch worker".into());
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
                .map_err(|e| format!("Q3 batch worker session start: {e}"))?;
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
                    let Some(free_idx) = active.iter().position(|s| s.is_none()) else { break };
                    let idle = active.iter().all(|s| s.is_none());
                    match feed.head(idle) {
                        FeedHead::End => {
                            if idle {
                                self.link
                                    .tag(LANE_SESSION_END)
                                    .and_then(|_| self.link.flush())
                                    .map_err(|e| e.to_string())?;
                                match self.link.code().map_err(|e| e.to_string())? {
                                    DONE => {
                                        publish_views(&active, &prompt_lens, &generated, feed);
                                        return Ok(());
                                    }
                                    ERROR => return Err(self.link.recv_text().unwrap_or_else(|_| "worker error".into())),
                                    _ => return Err("unexpected frame ending Q3 lane session".into()),
                                }
                            }
                            break;
                        }
                        FeedHead::Empty => break,
                        FeedHead::Job { exclusive } => {
                            if exclusive && !idle { break; }
                            let Some(mut job) = feed.take() else { break };
                            if job.has_images() || job.prompt.is_empty() || job.prompt.len() >= self.max_ctx as usize {
                                (job.out)(LaneOut::Done(Box::new(LaneDone {
                                    report: Err("invalid prompt or vision request for batched Q3 Direct".into()),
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
                        let _ = self.link.tag(LANE_SESSION_END).and_then(|_| self.link.flush());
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
                    return Err(format!("Q3 batch worker send: {e}"));
                }
                match self.link.code().map_err(|e| e.to_string())? {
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
                    ERROR => return Err(self.link.recv_text().unwrap_or_else(|_| "Q3 worker error".into())),
                    _ => return Err("unexpected frame during Q3 lane step".into()),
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

pub fn serve_worker() -> Reply<()> {
    use std::os::unix::io::{FromRawFd, OwnedFd};
    let fd = unsafe { OwnedFd::from_raw_fd(0) };
    let socket = UnixStream::from(fd);
    let mut link = Link::new(socket).map_err(|e| e.to_string())?;
    let parent = direct_owner::parent(link.code().map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let opened = (|| -> io::Result<Reply<(EngineConfig, PathBuf, u64)>> {
        if link.recv_u64()? != VERSION {
            return Err(bad("bad Q3 Direct batch worker open frame"));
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
        Err(e) => return Err(format!("Q3 Direct batch worker open: {e}")),
    };
    let mut srv = match Q3BatchLaneServer::open_with_parent(&cfg, &h6, lanes as u32, parent) {
        Ok(s) => s,
        Err(e) => {
            let _ = link.tag(ERROR);
            let _ = link.send_text(&e);
            let _ = link.flush();
            return Err(e);
        }
    };
    let ledger = srv.hbm_bytes();
    let ready = (|| -> io::Result<()> {
        link.tag(READY)?;
        for n in ledger {
            link.send_u64(n)?;
        }
        link.send_u64(VERSION)?;
        link.flush()
    })();
    if let Err(e) = ready {
        let _ = srv.close();
        return Err(format!("Q3 Direct batch worker ready: {e}"));
    }
    loop {
        let code = match link.code() {
            Ok(c) => c,
            Err(_) => break,
        };
        match code {
            CLOSE => break,
            LANE_SESSION_START => {
                if let Err(e) = serve_session(&mut link, &mut srv) {
                    let _ = link.tag(ERROR);
                    let _ = link.send_text(&e);
                    let _ = link.flush();
                    break;
                }
            }
            GENERATE => {
                if let Err(e) = serve_one(&mut link, &mut srv) {
                    let _ = link.tag(ERROR);
                    let _ = link.send_text(&e);
                    let _ = link.flush();
                    break;
                }
            }
            _ => {
                let _ = srv.close();
                return Err("unexpected Q3 Direct batch worker frame".into());
            }
        }
    }
    srv.close().map_err(|e| format!("Direct batch close: {e}"))
}

fn serve_session(link: &mut Link, srv: &mut Q3BatchLaneServer) -> Reply<()> {
    loop {
        match link.code().map_err(|e| e.to_string())? {
            LANE_SESSION_END => {
                srv.clear_all();
                link.tag(DONE).and_then(|_| link.flush()).map_err(|e| e.to_string())?;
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
                    admits.push(Q3LaneAdmit { lane, prompt, params });
                }
                let n_cancels = link.recv_u64().map_err(|e| e.to_string())? as usize;
                let mut cancels = Vec::with_capacity(n_cancels);
                for _ in 0..n_cancels {
                    cancels.push(link.recv_u64().map_err(|e| e.to_string())? as usize);
                }
                let step = srv.step_lanes(admits, &cancels).map_err(|e| e.to_string())?;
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
                send.map_err(|e| e.to_string())?;
            }
            CLOSE => {
                srv.clear_all();
                return Ok(());
            }
            _ => return Err("unexpected frame in Q3 batch session".into()),
        }
    }
}

fn serve_one(link: &mut Link, srv: &mut Q3BatchLaneServer) -> Reply<()> {
    let n = link.recv_u64().map_err(|e| e.to_string())? as usize;
    let mut prompt = Vec::with_capacity(n);
    for _ in 0..n {
        prompt.push(link.recv_i32().map_err(|e| e.to_string())?);
    }
    let params = link.recv_params().map_err(|e| e.to_string())?;
    srv.clear_all();
    let mut admits = vec![Q3LaneAdmit { lane: 0, prompt, params }];
    loop {
        let step = srv.step_lanes(std::mem::take(&mut admits), &[]).map_err(|e| e.to_string())?;
        for &(_, tok) in &step.tokens {
            link.tag(TOKEN).and_then(|_| link.send_i32(tok)).and_then(|_| link.flush()).map_err(|e| e.to_string())?;
        }
        if let Some((_, report)) = step.dones.into_iter().next() {
            link.tag(DONE).and_then(|_| link.send_report(&report, false)).and_then(|_| link.flush()).map_err(|e| e.to_string())?;
            return Ok(());
        }
    }
}

#[test]
fn batch_wire_preserves_draw_settings() -> io::Result<()> {
    let (sender, receiver) = UnixStream::pair()?;
    let mut tx = Link::new(sender)?;
    let mut rx = Link::new(receiver)?;
    for (coupled, draft_trunc) in [(true, false), (false, true)] {
        let p = GenParams {
            temperature: 0.65,
            top_k: 30,
            top_p: 0.92,
            min_p: 0.07,
            seed: 0xbbaa_9988_7766_5544,
            coupled,
            draft_trunc,
            ..Default::default()
        };
        tx.send_params(&p)?;
        tx.flush()?;
        let q = rx.recv_params()?;
        assert_eq!((q.temperature, q.top_p, q.min_p), (p.temperature, p.top_p, p.min_p));
        assert_eq!((q.seed, q.top_k), (p.seed, p.top_k));
        assert_eq!((q.coupled, q.draft_trunc), (coupled, draft_trunc));
    }
    Ok(())
}
