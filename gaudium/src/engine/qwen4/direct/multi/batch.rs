//! Generalized continuous-batching Direct-SCAL engine for Qwen 4 35B-A3B (BF16).
//! A single lane uses packed prompt rows and T=1 decode. Independent lanes use T=2/4/8/16/32/64,
//! greedy + parallel host temperature/top-k/top-p sampling, standalone JSONL CLI
//! (`--q4-direct-batch`), and `--serve --parallel N` HTTP multi-lane serving.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod panels;
mod spec;
use panels::{Panel, Plans, WidePrompt};
use super::live::{reset::Reset, Buffers, Pair};
use super::{line_bytes, packed, rows, Lease, Library, Result, RowsPlan};
use crate::engine::{
    direct_batch_pick::{HostRows, Lane, Picks},
    direct_owner::Owner,
    host_pick::Picker,
    mem_report::MemReport,
    qwen4::{HostPle, KV_CHUNK},
    qwen4_ple::PleContext,
    EngineConfig, GenParams, GenReport,
};
use crate::model_spec::ModelSpec;
use crate::safetensors::SafetensorsStore;
use g2cf_exec::{
    arena::CACHE_LINE,
    runtime::dag::{DagConfig, DagSession, ResidentBuffer},
    tpc::{Coefficients, H6_BYTES, H6_VERSION},
};
use std::fs::File;
use crate::dfusion::BatchTeacher;
pub use crate::engine::direct_batch_worker::{
    BatchLaneAdmit as Q4LaneAdmit, BatchLaneStepResult as Q4LaneStepResult,
};
pub use crate::engine::direct_sampling::SampleSpec as Q4SampleSpec;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

const VOCAB: usize = 248_320;
const HIDDEN: usize = 2048;
const METHOD: &str = "q4-direct-batch";

// TODO(rusty-bends-overhaul): map 1..=64 lanes to the smallest audited step width >= lanes
// in {1, 2, 4, 8, 16, 32, 64}, refusing 0 and > 64.
pub fn step_width_for_lanes(lanes: u32) -> std::result::Result<u64, String> {
    if !(1..=64).contains(&lanes) {
        return Err(format!("q4 direct batch lanes must be 1..=64, got {lanes}"));
    }
    let w = [1u64, 2, 4, 8, 16, 32, 64]
        .into_iter()
        .find(|&w| w >= u64::from(lanes))
        .unwrap_or(64);
    Ok(w)
}

pub fn serving_bytes_batch(spec: &ModelSpec, lanes: u32, max_ctx: u64) -> std::result::Result<u64, String> {
    Ok(Plans::build(spec, lanes, max_ctx)?.reserved())
}

pub(crate) fn plan_report_batch(
    spec: &ModelSpec,
    lanes: u32,
    max_ctx: u64,
) -> std::result::Result<(MemReport, u64), String> {
    Ok(ledger(&Plans::build(spec, lanes, max_ctx)?))
}

fn ledger(plans: &Plans) -> (MemReport, u64) {
    let layout = &plans.steps[0].layout;
    let total = plans.reserved();
    let mut r = MemReport::new();
    r.add(
        crate::verified::HbmCat::CatWeights,
        "target-weights",
        "qwen4 bf16 weights",
        layout.weights,
    );
    r.add(
        crate::verified::HbmCat::CatKv,
        "kv-batch",
        "batched kv and qsa caches",
        layout.kv,
    );
    r.add(
        crate::verified::HbmCat::CatCheckpoints,
        "recurrent-batch",
        "batched gdn and ple states",
        layout.recurrent,
    );
    r.add(
        crate::verified::HbmCat::CatScratch,
        "direct-batch-scratch",
        "batched activations and staging",
        layout.step_io + plans.scratch + plans.ids + plans.reset,
    );
    let accounted = r.total_bytes();
    if total > accounted {
        r.add(
            crate::verified::HbmCat::CatOther,
            "session",
            "data reserve, commands, H6, Compact tables and padding",
            total - accounted,
        );
    }
    (r, total)
}

fn read_row(bytes: &[u8]) -> std::result::Result<Vec<u16>, String> {
    if bytes.len() != VOCAB * 2 {
        return Err("invalid Qwen4 logit row length".into());
    }
    super::super::finite(&[bytes])?;
    Ok(bytes.as_chunks::<2>().0.iter().copied().map(u16::from_le_bytes).collect())
}

fn check_prediction(
    row: &[u16],
    greedy: i32,
) -> std::result::Result<(), String> {
    let (_, order) = crate::engine::qwen4::sample_check_top(row)?;
    if order[0] as i32 != greedy {
        return Err(format!(
            "Qwen4 batch argmax disagrees: card {greedy}, host {}", order[0]
        ));
    }
    Ok(())
}

/// What a Qwen4 lane keeps beside the shared request state.
struct Q4Lane {
    ple: PleContext,
    previous_slot: usize,
    /// First cursor position of the replay regime (`0` initially, advanced by
    /// committed wide prompt panels so the first replay step sees `cursor == sp_rp_first`).
    replay_first: usize,
    /// For requests picked in this process. Lanes whose server owns the grammar,
    /// the counts or the logprob sink use [HostRows] instead.
    picker: Picker,
    forks: Vec<crate::engine::qwen3::ForkRecord>,
}

type ServerLane = Lane<i32, Q4Lane>;

// Ordinary greedy and seeded rows use the shared picks. These settings
// need the lane's own history or the raw row next to the card's argmax.
// TODO(rusty-bends-overhaul): every producing lane has exactly one source:
// its server, this process with history, a seeded draw or the card argmax.
fn needs_history(p: &GenParams) -> bool {
    p.host_picked() || p.force_tokens.is_some() || p.logprobs.is_some() || p.sample_check
}

/// Owned Qwen4 Direct-SCAL engine. All panels share one physical session.
pub struct Q4BatchLaneServer {
    panels: Vec<Panel>,
    reset: Option<Reset>,
    // Drop the session before its owner (reporter and exclusive grant), including on error.
    session: DagSession,
    owner: Owner,
    buf: Buffers,
    ple: HostPle,
    odd: bool,
    lanes: usize,
    slots: Vec<Option<ServerLane>>,
    eos_ids: Vec<i32>,
    ledger: [u64; 5],
}

fn load_h6(h6: &Path) -> std::result::Result<Vec<u8>, String> {
    let mut h6_bytes = Vec::new();
    File::open(h6)
        .and_then(|f| f.take(H6_BYTES + 1).read_to_end(&mut h6_bytes))
        .map_err(|e| format!("read H6: {e}"))?;
    if h6_bytes.len() as u64 != H6_BYTES {
        return Err(format!("H6 size {}, expected {H6_BYTES}", h6_bytes.len()));
    }
    Ok(h6_bytes)
}

fn verify_h6(bytes: &[u8]) -> std::result::Result<Coefficients<'_>, String> {
    Coefficients::verify(H6_VERSION, bytes).map_err(|e| e.to_string())
}

fn open_ple(
    model_dir: &Path,
    store: &SafetensorsStore,
    spec: &ModelSpec,
) -> std::result::Result<HostPle, String> {
    let cfg_text = std::fs::read_to_string(model_dir.join("config.json"))
        .map_err(|e| format!("read config.json: {e}"))?;
    let root = crate::json::parse_json(&cfg_text)
        .map_err(|e| format!("parse config.json: {e}"))?;
    let ple = HostPle::open(
        model_dir,
        store,
        root.get("text_config").unwrap_or(&root),
        &[1],
        spec.n_layers,
    )?
    .ok_or_else(|| "missing Direct-SCAL PLE table".to_string())?;
    if ple.dim != HIDDEN || ple.tables.len() != 1 || ple.tables[0].0 != 1 {
        return Err("unexpected Direct-SCAL PLE layout".into());
    }
    Ok(ple)
}

fn open_compact_session(
    dcfg: DagConfig,
    lease: &Lease,
) -> std::result::Result<DagSession, String> {
    // A routed worker runs on its alias's staged profile, which `open` verifies.
    let staged = crate::engine::direct_owner::staged_profile();
    // TODO(rusty-bends-overhaul): Choose the firmware offline. Never attempt
    // a second device open after an authentication or initialization failure.
    let reports = staged.is_some() || match g2cf_exec::runtime::dag_report_preflight() {
        Ok(()) => true,
        Err(reports) => {
            g2cf_exec::runtime::dag_compact_preflight().map_err(|compact|
                format!("unverified batch firmware (Reports: {reports}, Compact: {compact})"))?;
            false
        }
    };
    lease.before_program().map_err(|e| e.to_string())?;
    crate::engine::direct_hbm::check_free(dcfg.hbm_bytes.saturating_add(dcfg.shared_bytes))?;
    let mut session = if let Some(root) = staged {
        super::super::nic_profile::open(&root, super::super::options::Reader::G2r1Reports, dcfg, lease,
            &crate::engine::insight::direct::VerifiedArcs::default())
    } else if reports {
        DagSession::open_compact_mme_reports(dcfg)
    } else {
        DagSession::open_compact_mme(dcfg)
    }.map_err(|e| format!("open batch SCAL session: {e}"))?;
    if std::thread::available_parallelism().map_or(false, |n| n.get() >= 3) {
        let _ = session.set_completion_spin_limit(std::time::Duration::from_millis(10));
    }
    Ok(session)
}

impl Q4BatchLaneServer {
    pub fn open(cfg: &EngineConfig, h6: &Path, lanes: u32) -> std::result::Result<Self, String> {
        Self::open_with_parent(cfg, h6, lanes, None)
    }

    pub(crate) fn open_with_parent(
        cfg: &EngineConfig,
        h6: &Path,
        lanes: u32,
        parent: Option<u32>,
    ) -> std::result::Result<Self, String> {
        Self::open_panels(cfg, h6, lanes, parent, WidePrompt::Off)
    }

    fn open_panels(
        cfg: &EngineConfig,
        h6: &Path,
        lanes: u32,
        parent: Option<u32>,
        wide_prompt: WidePrompt,
    ) -> std::result::Result<Self, String> {
        if super::replay::prefill_commit_env()? {
            return Err(format!(
                "{}=1 is not supported on --q4-direct-batch (batched decode already uses 1-row gdn_f32v)",
                super::replay::PREFILL_COMMIT_ENV
            ));
        }
        let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
        spec.moe_routed = true;
        let t = step_width_for_lanes(lanes)?;
        let max_ctx = if cfg.max_ctx == 0 { KV_CHUNK } else { cfg.max_ctx };
        let plans = Plans::build_with_wide_prompt(&spec, lanes, max_ctx, wide_prompt)?;
        let libraries = plans.libraries(&cfg.kernels_dir)
            .map_err(|e| format!("q4 batch offline preflight: {e}"))?;
        let (report, planned) = ledger(&plans);

        let h6_bytes = load_h6(h6)?;
        let coeffs = verify_h6(&h6_bytes)?;

        let store = SafetensorsStore::open(&cfg.model_dir)
            .map_err(|e| format!("open safetensors: {e}"))?;
        let ple = open_ple(&cfg.model_dir, &store, &spec)?;

        let dcfg = plans.dag()?;
        if !report.matches_plan(planned) {
            return Err("inconsistent Qwen4 batch memory plan".into());
        }
        crate::signals::register_direct()?;
        let mut owner = crate::engine::direct_owner::Owner::open(&cfg.model_dir, lanes, &report, parent)?;
        let mut session = open_compact_session(dcfg, &owner.lease)?;
        let mut panels = Vec::with_capacity(plans.steps.len());
        let opened = (|| -> std::result::Result<_, String> {
            session.install_h6(&coeffs).map_err(|e| e.to_string())?;

            let plan = &plans.steps[0];
            let buf = Buffers {
                model: session.alloc_hbm(plan.layout.bytes()).map_err(|e| e.to_string())?,
                scratch: session.alloc_hbm(plans.scratch).map_err(|e| e.to_string())?,
                ids: session.alloc_hbm(plans.ids).map_err(|e| e.to_string())?,
                sram: None,
            };
            eprintln!(
                "[q4-batch] layout ready: lanes={lanes} (width={t}) max_ctx={max_ctx} (nch={}) HBM={:.2} GiB (weights={:.2} GiB, kv={:.2} GiB, recurrent={:.2} GiB, scratch={:.1} MiB)",
                max_ctx / KV_CHUNK,
                planned as f64 / (1u64 << 30) as f64,
                plan.layout.weights as f64 / (1u64 << 30) as f64,
                plan.layout.kv as f64 / (1u64 << 30) as f64,
                plan.layout.recurrent as f64 / (1u64 << 30) as f64,
                plans.scratch as f64 / (1u64 << 20) as f64,
            );

            for (plan, lib) in plans.steps.into_iter().zip(&libraries) {
                let width = plan.rows;
                let panel = Panel::build(&mut session, &owner.lease, buf, plan, lib)
                    .map_err(|e| format!("q4 batch T{width} build DAGs: {e}"))?;
                eprintln!(
                    "[q4-batch] T{width} 40-layer Compact-MME DAGs ready (sections={}, free_pages={})",
                    panel.programs[0].len(),
                    session.free_command_pages()
                );
                panels.push(panel);
            }
            let plan = &panels[0].plan;
            let t_up = Instant::now();
            owner.live.set_phase("loading", "uploading Direct-SCAL batch weights");
            let bindings = plan.bind(buf.model.span(), buf.scratch.span())?;
            packed::upload(plan, &bindings, &store, &spec, &mut session, buf.model, &owner.lease, &owner.live)
                .map_err(|e| format!("q4 batch upload weights: {e}"))?;
            eprintln!("[q4-batch] weights uploaded in {:.2}s", t_up.elapsed().as_secs_f64());

            let reset = if lanes == 1 {
                Some(Reset::target(&mut session, &owner.lease, buf, plan)
                    .map_err(|e| format!("q4 batch reset: {e}"))?)
            } else {
                // Zero the tail after weights (KV, recurrent states, checkpoints, step I/O, zero_slot).
                let mut off = plan.layout.weights;
                let zeros = vec![0u8; 8 << 20];
                while off < plan.layout.bytes() {
                    owner.lease.before_program().map_err(|e| e.to_string())?;
                    let len = (plan.layout.bytes() - off).min(zeros.len() as u64);
                    session
                        .upload_range(buf.model, off, &zeros[..len as usize])
                        .map_err(|e| e.to_string())?;
                    off += len;
                }
                None
            };
            Ok((buf, reset))
        })();
        let (buf, reset) = match opened {
            Ok(value) => value,
            Err(e) => {
                owner.ended(failure_status());
                return super::cleanup::finish(
                    Err(e.into()),
                    "close incomplete batch",
                    close_batch(session, panels, None, &owner),
                ).map_err(|e| e.to_string());
            }
        };

        let ledger = owner.ledger;
        owner.live.set_phase("idle", "Direct-SCAL batch ready");
        let eos_ids = spec.eos_token_ids.clone();
        Ok(Self {
            panels,
            reset,
            session,
            owner,
            buf,
            ple,
            odd: false,
            lanes: lanes as usize,
            slots: (0..lanes as usize).map(|_| None).collect(),
            eos_ids,
            ledger,
        })
    }

    pub fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }

    pub fn clear_all(&mut self) {
        self.owner.clear();
        for s in &mut self.slots {
            *s = None;
        }
    }

    fn reset_lane(&mut self, lane: usize) -> Result<()> {
        if let Some(reset) = &self.reset {
            reset.reset(&mut self.session, &self.owner.lease)?;
            self.odd = false;
            return Ok(());
        }
        let bindings = self.panels[0].plan.bind(self.buf.model.span(), self.buf.scratch.span())?;
        let pfx = format!("s{lane}_");
        let zeros = vec![0u8; 2 << 20];
        for l in 0..40usize {
            // Reset PLE state ps_in, and for GDN layers reset S_in and cs_in on current parity.
            for key in [
                format!("{pfx}L{l}_ps_in"),
                format!("{pfx}L{l}_S_in"),
                format!("{pfx}L{l}_cs_in"),
            ] {
                if let Ok(sp) = bindings.tensor(&key, self.odd) {
                    let mut done = 0u64;
                    while done < sp.bytes() {
                        let chunk = (sp.bytes() - done).min(zeros.len() as u64);
                        self.session.upload_range(
                            self.buf.model,
                            (sp.address() - self.buf.model.address()) + done,
                            &zeros[..chunk as usize],
                        )?;
                        done += chunk;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn step_lanes(
        &mut self,
        admits: Vec<Q4LaneAdmit>,
        cancels: &[usize],
    ) -> Result<Q4LaneStepResult> {
        self.step_with_host(admits, cancels, Default::default())
    }

    pub(crate) fn step_with_host(
        &mut self,
        admits: Vec<Q4LaneAdmit>,
        cancels: &[usize],
        host: HostRows<'_>,
    ) -> Result<Q4LaneStepResult> {
        let result = self.run_step(admits, cancels, host);
        if result.is_err() {
            self.owner.ended("error");
        }
        result
    }

    fn run_step(
        &mut self,
        admits: Vec<Q4LaneAdmit>,
        cancels: &[usize],
        mut host: HostRows<'_>,
    ) -> Result<Q4LaneStepResult> {
        self.owner.lease.before_program()?;
        let b = self.lanes;
        let max_ctx = self.panels[0].plan.max_ctx as usize;
        let mut dones = Vec::new();
        for &lane in cancels {
            if let Some(st) = self.slots.get_mut(lane).and_then(|s| s.take()) {
                self.owner.retire(lane);
                dones.push((lane, finish_report(st, false, true)));
            }
        }
        if !dones.is_empty() && self.slots.iter().all(Option::is_none) {
            self.owner.ended("cancelled");
        }
        for admit in admits {
            if admit.lane >= b || self.slots[admit.lane].is_some() {
                return Err("invalid or occupied Qwen4 batch lane".into());
            }
            validate_request(&admit.prompt, &admit.params, max_ctx)?;
            self.owner.admit(admit.lane, admit.prompt.len());
            let auxiliary = Q4Lane {
                ple: PleContext::new(&self.ple.cfg),
                previous_slot: 0,
                replay_first: 0,
                picker: Picker::begin(&admit.params, admit.prompt.len()),
                forks: Vec::new(),
            };
            // The request's clock includes the lane reset.
            let st = ServerLane::new(admit.prompt, admit.params, auxiliary);
            self.reset_lane(admit.lane)?;
            self.slots[admit.lane] = Some(st);
        }

        let remaining = self.slots[0].as_ref().map_or(0, |st| st.prompt.len().saturating_sub(st.pos));
        let allow_prompt_only = b == 1
            && self.slots[0]
                .as_ref()
                .is_some_and(|st| st.pos == st.auxiliary.replay_first && st.auxiliary.previous_slot == 0);
        let panel_specs: Vec<(u64, bool)> = self
            .panels
            .iter()
            .map(|p| (p.plan.rows, p.plan.prompt_only))
            .collect();
        let index = panels::select_panel(&panel_specs, remaining, allow_prompt_only);
        let panel = &self.panels[index];
        let t = panel.plan.rows as usize;
        let advance = if b == 1 { t } else { 1 };
        let gate_step = if b == 1 {
            if let Some(st) = self.slots[0].as_ref() {
                Some(panels::check_and_step_replay_gate(
                    st.pos,
                    st.auxiliary.previous_slot,
                    st.auxiliary.replay_first,
                    st.prompt.len(),
                    advance,
                    panel.plan.prompt_only,
                )?)
            } else {
                None
            }
        } else {
            if panel.plan.prompt_only {
                return Err("committed wide prompt panel requires single-lane mode".into());
            }
            None
        };
        let mut tok_ids = vec![0i32; t];
        let mut cursors = vec![0i32; t];
        let mut ple_bytes = vec![0u8; 2 * HIDDEN * t];
        let mut picks = Picks::default();
        // Lanes that pick here with their own history, and the card predictions to read.
        let mut local = Vec::new();
        let mut argmax = Vec::new();
        let mut any_active = false;

        if b > 1 {
            self.ple.tables[0].1.request(self.slots.iter().flatten().filter_map(|st| {
                let next = st.prompt.get(st.pos..st.pos + 1).or_else(|| st.generated.last().map(std::slice::from_ref))?;
                Some((&st.auxiliary.ple, next))
            }));
        }
        for i in 0..b {
            if let Some(st) = self.slots[i].as_mut() {
                any_active = true;
                cursors[i] = st.pos as i32;
                st.launches += 1;
                // TODO(rusty-bends-overhaul): every real row is committed once.
                // The last prompt prediction comes from the final real row.
                let end = st.pos.checked_add(advance).filter(|&v| v <= max_ctx)
                    .ok_or("Qwen4 prompt tile outside context")?;
                if end >= st.prompt.len() {
                    let p = &st.params;
                    if !host.needs(i) && needs_history(p) {
                        local.push(i);
                        if p.temperature <= 0. || p.sample_check {
                            argmax.push(i);
                        }
                    } else {
                        // The draw is keyed by the last real input row of the lane.
                        picks.add(i, st, end - 1, &host)?;
                    }
                }
                let input = if st.pos < st.prompt.len() {
                    st.prompt.get(st.pos..end).ok_or("incomplete Qwen4 prompt tile")?
                } else {
                    std::slice::from_ref(st.generated.last().ok_or("missing Qwen4 decode token")?)
                };
                tok_ids[i..i+advance].copy_from_slice(input);
                self.ple.tables[0].1.lookup_bf16_bytes(
                    &st.auxiliary.ple, input, &mut ple_bytes[i * 2 * HIDDEN..(i + advance) * 2 * HIDDEN],
                )?;
                st.auxiliary.ple.advance(input);
            }
        }
        if !any_active {
            self.owner.completed();
            return Ok(Q4LaneStepResult {
                tokens: Vec::new(),
                dones,
            });
        }

        super::super::finite(&[&ple_bytes])?;
        let bindings = panel.plan.bind(self.buf.model.span(), self.buf.scratch.span())?;
        let odd = self.odd;
        self.buf
            .put(&mut self.session, bindings.tensor("L1_ple_emb", odd)?, &ple_bytes)?;
        if !panel.plan.prompt_only {
            let id_bytes: Vec<u8> = tok_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.buf
                .put(&mut self.session, bindings.tensor("ids", odd)?, &id_bytes)?;
        }
        if t > 1 {
            let mut id_lines = vec![0u8; t * CACHE_LINE as usize];
            for (line, &id) in id_lines
                .chunks_exact_mut(CACHE_LINE as usize)
                .zip(&tok_ids)
            {
                line[..4].copy_from_slice(&id.to_le_bytes());
            }
            self.session.upload_range(self.buf.ids, 0, &id_lines)?;
        }
        if b == 1 {
            let gate = gate_step.ok_or("missing prompt owner")?;
            self.buf.put(
                &mut self.session,
                bindings.tensor("cursor", odd)?,
                &i32::try_from(gate.cursor)?.to_le_bytes(),
            )?;
            if panel.plan.prompt_only {
                self.buf.put(
                    &mut self.session,
                    bindings.tensor("zero_slot", odd)?,
                    &0i32.to_le_bytes(),
                )?;
            } else {
                self.buf.put(
                    &mut self.session,
                    bindings.tensor("a_in", odd)?,
                    &i32::try_from(gate.a_in)?.to_le_bytes(),
                )?;
                self.buf.put(
                    &mut self.session,
                    bindings.tensor("sp_rp_first", odd)?,
                    &i32::try_from(gate.sp_rp_first)?.to_le_bytes(),
                )?;
            }
        } else {
            for i in 0..t {
                let cname = format!("s{i}_cursor");
                self.buf.put(
                    &mut self.session,
                    bindings.tensor(&cname, odd)?,
                    &cursors[i].to_le_bytes(),
                )?;
            }
        }

        for part in &panel.programs[usize::from(odd)] {
            self.owner.lease.before_program()?;
            let r = self.session.run(&part.program)?;
            if r.mme_passthrough != part.stock
                || !rows::counters(
                    panel.widths,
                    part.batches,
                    r.mme_patched.into(),
                    r.mme_skipped.into(),
                )
            {
                return Err(format!(
                    "Q4 batch routing mismatch {}/{}/{} expected stock={}",
                    r.mme_patched, r.mme_skipped, r.mme_passthrough, part.stock
                )
                .into());
            }
        }
        self.odd = !self.odd;

        // An unfilled entry must fail the vocabulary check.
        let mut picked = vec![-1i32; b];
        // TODO(rusty-bends-overhaul): each pick belongs to the last real row
        // of its own lane. Never read a padded or inactive row.
        let row_of = |lane: usize| lane + advance - 1;
        argmax.extend(&picks.greedy);
        if !argmax.is_empty() {
            let raw = self.buf.read(&mut self.session, bindings.tensor("tokens", odd)?)?;
            for lane in argmax {
                let at = row_of(lane) * 4;
                let c = raw.get(at..at + 4).ok_or("short token transfer")?;
                picked[lane] = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        if let Some((first, last)) = span(picks.rows().chain(local.iter().copied())) {
            let stride = VOCAB * 2;
            let output = bindings.tensor("logits", odd)?.subspan(
                (row_of(first) * stride) as u64,
                ((last + 1 - first) * stride) as u64,
            )?;
            let raw = self.buf.read(&mut self.session, output)?;
            std::thread::scope(|scope| -> Result<()> {
                let mut handles = Vec::new();
                for (lane, slot) in self.slots.iter_mut().enumerate() {
                    if !local.contains(&lane) { continue; }
                    let st = slot.as_mut().ok_or("sample without request")?;
                    let at = (lane - first) * stride;
                    let bytes = raw.get(at..at + stride).ok_or("short row transfer")?;
                    let greedy = picked[lane];
                    handles.push((lane, scope.spawn(move || pick_here(st, bytes, greedy, advance))));
                }
                for (lane, handle) in handles {
                    picked[lane] = handle.join().map_err(|_| "Qwen4 sampling worker failed")??;
                }
                Ok(())
            })?;
            for lane in picks.resolve_from(first, &raw, VOCAB, VOCAB, &mut host, &mut picked)? {
                let st = self.slots[lane].take().ok_or("rejected vacant lane")?;
                self.owner.retire(lane);
                dones.push((lane, finish_report(st, false, true)));
            }
        }

        let now = Instant::now();
        let mut tokens = Vec::new();
        for i in 0..b {
            let mut finished: Option<(bool, bool)> = None;
            if let Some(st) = self.slots[i].as_mut() {
                if let Some(gate) = gate_step.filter(|_| i == 0) {
                    st.pos = gate.next_pos;
                    st.auxiliary.previous_slot = gate.next_previous_slot;
                    st.auxiliary.replay_first = gate.next_replay_first;
                } else {
                    st.pos += advance;
                    st.auxiliary.previous_slot = advance - 1;
                }
                let produced = st.pos >= st.prompt.len();
                self.owner.advanced(i, st.pos, now.duration_since(st.started));
                if produced {
                    let tok = picked[i];
                    if !(0..VOCAB as i32).contains(&tok) {
                        return Err("invalid Qwen4 batch prediction".into());
                    }
                    // A server's pick is a prediction: teacher forcing still names the token.
                    let forced = st.params.force_tokens.as_ref();
                    let tok = forced.and_then(|f| f.get(st.generated.len()).copied()).unwrap_or(tok);
                    if st.first_tok_at.is_none() {
                        st.first_tok_at = Some(now);
                    }
                    st.generated.push(tok);
                    tokens.push((i, tok));
                    let is_eos = st.params.stop_on_eos
                        && (self.eos_ids.contains(&tok) || st.params.extra_eos_ids.contains(&tok));
                    if is_eos {
                        finished = Some((true, false));
                    } else if st.generated.len() as u64 >= st.params.max_new || st.pos >= max_ctx {
                        finished = Some((false, false));
                    }
                }
            }
            if let Some((eos, cancelled)) = finished {
                let st = self.slots[i].take().unwrap();
                self.owner.retire(i);
                dones.push((i, finish_report(st, eos, cancelled)));
            }
        }
        self.owner.completed();
        Ok(Q4LaneStepResult { tokens, dones })
    }

    pub fn close(self) -> Result<()> {
        close_batch(self.session, self.panels, self.reset, &self.owner)
    }
}

/// The lowest and highest lane whose logits must leave the card.
fn span(lanes: impl Iterator<Item = usize>) -> Option<(usize, usize)> {
    lanes.fold(None, |seen, i| {
        Some(seen.map_or((i, i), |(a, b): (usize, usize)| (a.min(i), b.max(i))))
    })
}

/// One row of a lane that keeps its own history in this process.
fn pick_here(
    st: &mut ServerLane,
    bytes: &[u8],
    greedy: i32,
    advance: usize,
) -> std::result::Result<i32, String> {
    let mut row = read_row(bytes)?;
    let p = &st.params;
    if p.sample_check {
        check_prediction(&row, greedy)?;
    }
    let prediction = if p.temperature > 0. || p.host_picked() {
        st.auxiliary.picker.pick(p, &mut row, (st.pos + advance - 1) as u64)?
    } else {
        greedy
    };
    Ok(crate::engine::qwen4::record_pick(
        p, VOCAB as u64, st.generated.len(), prediction, Some(&row),
        &mut st.auxiliary.forks, p.sample_check,
    ))
}

// A lane's decode numbers count its own replies. Prompt steps are in the
// time to the first token.
fn finish_report(mut st: ServerLane, stopped_by_eos: bool, stopped_by_cancel: bool) -> GenReport {
    let forks = std::mem::take(&mut st.auxiliary.forks);
    let checked = st.params.sample_check;
    let mut r = st.finish(METHOD, stopped_by_eos, stopped_by_cancel);
    let steps = r.generated_tokens.len().saturating_sub(1) as u64;
    let decode_ms = r.decode_ms;
    crate::engine::qwen4::record_decode(&mut r, steps, steps, decode_ms);
    r.forks = forks;
    if checked {
        r.sample_check_rows = r.generated_tokens.len() as u64;
    }
    r
}

fn failure_status() -> &'static str {
    if crate::signals::term_requested() { "cancelled" } else { "error" }
}

// TODO(rusty-bends-overhaul): pending and published programs are disjoint.
// Keep the reporter and the exclusive guard alive until close returns.
// A failed release must never prevent the remaining releases or SCAL close.
fn close_batch(
    mut session: DagSession,
    panels: Vec<Panel>,
    reset: Option<Reset>,
    owner: &Owner,
) -> Result<()> {
    use super::cleanup::{finish, release_all};
    owner.live.set_phase("closing", "releasing Direct-SCAL batch");
    let reset = reset.map_or(Ok(()), |r| r.release(&mut session));
    let programs = panels.into_iter().flat_map(|p| p.programs).flatten();
    let release = release_all(programs, |p| session.release(p.program));
    let released = finish(reset, "release batch panels", release);
    finish(released, "close Direct session", session.close())
}

// TODO(rusty-bends-overhaul): Every admitted row is a real vocabulary ID and
// the prompt cursor stays inside the lane, including the first prediction.
fn validate_request(prompt: &[i32], p: &GenParams, max_ctx: usize) -> Result<()> {
    super::super::validate_sampler(p)?;
    let invalid = |id: &i32| !(0..VOCAB as i32).contains(id);
    if prompt.is_empty() || prompt.len() > max_ctx || p.max_new == 0 {
        return Err("Qwen4 batch needs a nonempty prompt within context and a reply budget".into());
    }
    if p.spec_k.is_some() || p.force_draft_k.is_some() {
        return Err("Qwen4 Direct batch only supports K=0".into());
    }
    if p.extra_eos_ids.len() > VOCAB || p.extra_eos_ids.iter().any(invalid)
        || prompt.iter().any(invalid) || p.force_tokens.iter().flatten().any(invalid)
    {
        return Err("Qwen4 batch token outside vocabulary".into());
    }
    Ok(())
}

pub fn run_cli(args: &[String]) -> std::result::Result<(), String> {
    // The standalone process must drain at a program boundary on SIGINT or
    // SIGTERM. Check the SDK restore status after every owner has dropped.
    crate::signals::run_direct_command(|| run_guarded(args))
}

fn run_guarded(args: &[String]) -> std::result::Result<(), String> {
    let mut df_args = crate::dfusion::Arguments::default();
    let mut model_dir: Option<PathBuf> = None;
    let mut kernels_dir: Option<PathBuf> = None;
    let mut h6_path: Option<PathBuf> = None;
    let mut prompts_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut draft_model: Option<PathBuf> = None;
    let mut draft_k: Option<String> = None;
    let mut lanes: u32 = 8;
    let mut wide_prompt = WidePrompt::Off;
    let mut max_ctx: u64 = KV_CHUNK;
    let mut max_new: u64 = 128;
    let mut temperature: f32 = 0.0;
    let mut top_k: u64 = 0;
    let mut top_p: f32 = 1.0;
    let mut seed: u64 = 42;
    let mut seed_set = false;
    let mut dfusion_set = false;
    let mut stop_on_eos = true;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> std::result::Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match a {
            flag if flag.starts_with("--dfusion-") => {
                dfusion_set = true;
                df_args.set(flag, next(&mut i, flag)?)?
            }
            "--draft-model" => draft_model = Some(PathBuf::from(next(&mut i, a)?)),
            "--draft-k" => draft_k = Some(next(&mut i, a)?),
            "--model" => model_dir = Some(PathBuf::from(next(&mut i, a)?)),
            "--kernels" => kernels_dir = Some(PathBuf::from(next(&mut i, a)?)),
            "--h6" => h6_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--prompts" | "--input" => prompts_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--out" | "--output" => out_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--lanes" | "--parallel" => lanes = next(&mut i, a)?.parse().map_err(|e| format!("bad lanes: {e}"))?,
            "--max-ctx" => {
                let c: u64 = next(&mut i, a)?.parse().map_err(|e| format!("bad max-ctx: {e}"))?;
                if !(KV_CHUNK..=1_048_576).contains(&c) || !c.is_multiple_of(KV_CHUNK) {
                    return Err(format!("--q4-direct-batch --max-ctx must be 4096..=1048576 (mult 4096), got {c}"));
                }
                max_ctx = c;
            }
            "--max-new" => max_new = next(&mut i, a)?.parse().map_err(|e| format!("bad max-new: {e}"))?,
            "--temperature" => temperature = next(&mut i, a)?.parse().map_err(|e| format!("bad temperature: {e}"))?,
            "--top-k" => top_k = next(&mut i, a)?.parse().map_err(|e| format!("bad top-k: {e}"))?,
            "--top-p" => top_p = next(&mut i, a)?.parse().map_err(|e| format!("bad top-p: {e}"))?,
            "--seed" => {
                seed = next(&mut i, a)?.parse().map_err(|e| format!("bad seed: {e}"))?;
                seed_set = true;
            }
            "--no-eos" => stop_on_eos = false,
            "--q4-prompt-128" => {
                if wide_prompt == WidePrompt::Rows256 {
                    return Err("cannot combine --q4-prompt-128 and --q4-prompt-256".into());
                }
                wide_prompt = WidePrompt::Rows128;
            }
            "--q4-prompt-256" => {
                if wide_prompt == WidePrompt::Rows128 {
                    return Err("cannot combine --q4-prompt-128 and --q4-prompt-256".into());
                }
                wide_prompt = WidePrompt::Rows256;
            }
            _ => return Err(format!("unknown --q4-direct-batch option: {a}")),
        }
        i += 1;
    }
    if draft_model.is_some() || draft_k.is_some() {
        if wide_prompt != WidePrompt::Off || dfusion_set {
            return Err(
                "paired Qwen4 DFlash2 refuses --q4-prompt-128/256 and --dfusion-* options".into(),
            );
        }
        return spec::run_cli(spec::SpecCliArgs {
            model_dir,
            kernels_dir,
            h6_path,
            prompts_path,
            out_path,
            draft_model,
            draft_k,
            lanes,
            max_ctx,
            max_new,
            temperature,
            top_k,
            top_p,
            seed: seed_set.then_some(seed),
            stop_on_eos,
        });
    }
    // The lane count is an option like the others: refuse it before any file or the card.
    step_width_for_lanes(lanes)?;
    if wide_prompt != WidePrompt::Off && lanes != 1 {
        return Err(format!("{} requires --q4-direct-batch --lanes 1", wide_prompt.flag()));
    }
    if wide_prompt == WidePrompt::Rows256 && max_ctx > panels::WIDE_256_MAX_CTX {
        return Err(format!(
            "--q4-prompt-256 currently supports --max-ctx <= {} (8-32K candidate; got --max-ctx {max_ctx})",
            panels::WIDE_256_MAX_CTX
        ));
    }
    let model_dir = model_dir.ok_or("--q4-direct-batch requires --model <dir>")?;
    let kernels_dir = kernels_dir.ok_or("--q4-direct-batch requires --kernels <dir>")?;
    let h6_path = h6_path.ok_or("--q4-direct-batch requires --h6 <path>")?;

    let mut reqs: Vec<(String, Vec<i32>, u64)> = Vec::new();
    if let Some(ref p) = prompts_path {
        let f = File::open(p).map_err(|e| format!("open {}: {e}", p.display()))?;
        for (idx, line) in BufReader::new(f).lines().enumerate() {
            let line = line.map_err(|e| e.to_string())?;
            if line.trim().is_empty() {
                continue;
            }
            reqs.push(crate::engine::direct_owner::command::prompt(
                &line, idx, max_new, VOCAB as u64, max_ctx, None,
            )?);
        }
    } else {
        for r in 0..lanes as usize {
            reqs.push((format!("bench_{r}"), vec![3838, 374, 279, 6722, 315, 9625, 30], max_new));
        }
    }

    super::super::validate_sampler(&GenParams {
        temperature, top_p, top_k, seed, ..Default::default()
    })?;
    for (_, prompt, n) in &reqs {
        validate_request(prompt, &GenParams { max_new: *n, ..Default::default() }, max_ctx as usize)
            .map_err(|e| e.to_string())?;
    }
    // Match --generate on model snapshots with a separate chat terminator.
    let im_end = if stop_on_eos {
        crate::model_text::ModelText::open(&model_dir)?.tokenizer()?.token_id("<|im_end|>")
    } else { None };
    let mut cfg = EngineConfig::new(model_dir, kernels_dir);
    cfg.max_ctx = max_ctx;
    cfg.lanes = u64::from(lanes);
    let teacher = BatchTeacher::open(df_args, &cfg, None)?;
    let mut srv = Q4BatchLaneServer::open_panels(&cfg, &h6_path, lanes, None, wide_prompt)?;

    let run = (|| -> std::result::Result<(), String> {
        let mut replies = crate::engine::direct_owner::command::Replies::new(
            lanes as usize, teacher.as_ref(), out_path.as_deref(),
        )?;
        let foreground = teacher.as_ref().map(BatchTeacher::foreground);
        let b = lanes as usize;
        let mut queue = reqs.into_iter().enumerate();
        let mut completed = 0usize;
        let mut total_prompt = 0u64;
        let mut total_gen = 0u64;
        let mut steps = 0u64;
        let t0 = Instant::now();

        loop {
            if crate::signals::term_requested() {
                return Err("stop requested during Direct batch".into());
            }
            let mut admits = Vec::new();
            for lane in 0..b {
                if replies.vacant(lane) {
                    if let Some((idx, (id, prompt, mn))) = queue.next() {
                        let params = GenParams {
                            max_new: mn, temperature, top_k, top_p, stop_on_eos,
                            seed: seed ^ ((idx as u64) << 16),
                            extra_eos_ids: im_end.into_iter().collect(),
                            ..GenParams::default()
                        };
                        replies.assign(lane, id, &prompt)?;
                        admits.push(Q4LaneAdmit { lane, prompt, params });
                    }
                }
            }
            if replies.empty() {
                break;
            }
            let res = srv.step_lanes(admits, &[]).map_err(|e| e.to_string())?;
            steps += 1;
            for (lane, rep) in res.dones {
                replies.complete(lane, &rep)?;
                // One timing record per completed request, in completion order.
                // tools/quality/sixlet/lanes.py and prefill.py replay these.
                eprintln!(
                    "[q4-batch] lane={lane} prompt={} generated={} ttft_ms={:.3} prefill_tok_s={:.3} decode_ms={:.3} decode_tok_s={:.3}",
                    rep.prompt_tokens, rep.generated_tokens.len(), rep.ttft_ms, rep.prefill_tok_s,
                    rep.decode_ms, rep.decode_tok_s,
                );
                completed += 1;
                total_prompt += rep.prompt_tokens as u64;
                total_gen += rep.generated_tokens.len() as u64;
            }
        }
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gen_tps = total_gen as f64 / (wall_ms / 1000.0).max(1e-6);
        let tot_tps = (total_prompt + total_gen) as f64 / (wall_ms / 1000.0).max(1e-6);
        eprintln!(
            "[q4-batch] DONE: completed={completed} steps={steps} ({:.2} ms/step) prompt_tok={total_prompt} gen_tok={total_gen} wall={wall_ms:.1}ms gen_tps={gen_tps:.1} tok/s total_tps={tot_tps:.1} tok/s",
            wall_ms / steps.max(1) as f64
        );
        drop(foreground);
        if let Some(t) = &teacher {
            t.finish_steps(|first| {
                let admits = first.into_iter()
                    .map(|(prompt, params)| Q4LaneAdmit { lane: 0, prompt, params })
                    .collect();
                srv.step_lanes(admits, &[]).map(|s| s.dones).map_err(|e| e.to_string())
            })?;
        }
        Ok(())
    })();
    if run.is_err() {
        srv.owner.ended(failure_status());
    }
    crate::engine::direct_owner::finish_command(run, srv.close())
}


#[cfg(test)]
mod admission_tests {
    use super::*;

    #[test]
    fn prompt_and_teacher_forced_ids_fit_every_lane() {
        let mut p = GenParams { max_new: 1, ..Default::default() };
        assert!(validate_request(&[0, VOCAB as i32 - 1], &p, 2).is_ok());
        for bad in [&[][..], &[-1], &[VOCAB as i32], &[1, 2, 3]] {
            assert!(validate_request(bad, &p, 2).is_err());
        }
        p.force_tokens = Some(vec![-1]);
        assert!(validate_request(&[1], &p, 2).is_err());
        p.force_tokens = None;
        p.max_new = 0;
        assert!(validate_request(&[1], &p, 2).is_err());
    }

    #[test]
    fn a_sampled_row_must_be_complete_and_finite() {
        let mut bytes = vec![0u8; 2 * VOCAB];
        assert!(read_row(&bytes[1..]).is_err());
        bytes[2*VOCAB-2..].copy_from_slice(&0x7f80u16.to_le_bytes());
        assert!(read_row(&bytes).is_err());
        bytes[2*VOCAB-2..].copy_from_slice(&0x7fc1u16.to_le_bytes());
        assert!(read_row(&bytes).is_err());
        bytes[2*VOCAB-2..].copy_from_slice(&0x3f80u16.to_le_bytes());
        assert_eq!(read_row(&bytes).unwrap().last(), Some(&0x3f80));
    }

    #[test]
    fn only_requests_with_their_own_history_leave_the_shared_picks() {
        let plain = GenParams { temperature: 0.7, seed: 9, ..Default::default() };
        assert!(!needs_history(&plain) && !needs_history(&GenParams::default()));
        for p in [
            GenParams { force_tokens: Some(vec![3]), ..plain.clone() },
            GenParams { sample_check: true, ..Default::default() },
            GenParams { logprobs: Some(crate::logprobs::LogprobTap::new(1)), ..Default::default() },
        ] {
            assert!(needs_history(&p));
        }
        assert_eq!(span([].into_iter()), None);
        assert_eq!(span([5, 2, 9].into_iter()), Some((2, 9)));
    }

    #[test]
    fn the_lane_count_is_refused_with_the_other_options() {
        // No model, kernels or H6 are named: a bad lane count must be the first refusal, so it
        // comes before any file is read or the card is opened.
        let run = |extra: &[&str]| {
            let args: Vec<String> = extra.iter().map(|s| s.to_string()).collect();
            run_guarded(&args).unwrap_err()
        };
        for lanes in ["0", "65"] {
            let err = run(&["--lanes", lanes]);
            assert!(err.contains("lanes must be 1..=64"), "{err}");
            let err = run(&["--lanes", lanes, "--q4-prompt-128"]);
            assert!(err.contains("lanes must be 1..=64"), "{err}");
        }
        assert!(run(&["--lanes", "two"]).contains("bad lanes"));
        // A valid count moves on to the next missing option.
        assert!(run(&["--lanes", "64"]).contains("requires --model"));
        assert!(run(&["--lanes", "2", "--q4-prompt-256"]).contains("requires --q4-direct-batch --lanes 1"));
        // Paired DFlash2 holds its own fixed lane count, also checked before the card.
        let err = run(&["--draft-model", "d", "--draft-k", "3", "--lanes", "3"]);
        assert!(err.contains("requires --lanes 2"), "{err}");
    }

    #[test]
    fn verifier_lane_memory_includes_every_session_reservation() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        for (lanes, ctx) in [(1, 4096), (2, 4096), (3, 8192), (16, 32_768)] {
            let (report, total) = plan_report_batch(&spec, lanes, ctx).unwrap();
            assert_eq!(serving_bytes_batch(&spec, lanes, ctx).unwrap(), total);
            assert!(report.matches_plan(total));
            let [weights, kv, state, scratch, other] = report.totals();
            assert!(weights > 0 && kv > 0 && state > 0 && scratch > 0);
            assert!(other >= (80 << 20) + H6_BYTES);
        }
    }
}
