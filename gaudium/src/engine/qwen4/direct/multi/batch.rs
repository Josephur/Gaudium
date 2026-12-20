//! Generalized continuous-batching Direct-SCAL engine for Qwen 4 35B-A3B (BF16).
//! Supports any `lanes in 2..=64` (mapped to step width `t in {2, 4, 8, 32, 64}`) at 4096 context,
//! greedy + parallel host temperature/top-k/top-p sampling, standalone JSONL CLI
//! (`--q4-direct-batch`), and `--serve --parallel N` HTTP multi-lane serving.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::live::{Buffers, Pair};
use super::{line_bytes, packed, rows, Bound, Library, Result, RowsPlan, ROUTES};
use crate::engine::{
    mem_report::MemReport,
    qwen4::{HostPle, KV_CHUNK},
    qwen4_ple::PleContext,
    EngineConfig, GenParams, GenReport,
};
use crate::model_spec::ModelSpec;
use crate::safetensors::SafetensorsStore;
use g2cf_exec::{
    arena::{Arena, CACHE_LINE},
    runtime::dag::{DagConfig, DagSession, ResidentBuffer},
    tpc::{Coefficients, H6_BYTES, H6_VERSION},
};
use crate::dfusion::BatchTeacher;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

const VOCAB: usize = 248_320;
const HIDDEN: usize = 2048;

pub fn step_width_for_lanes(lanes: u32) -> std::result::Result<u64, String> {
    if !(1..=64).contains(&lanes) {
        return Err(format!("q4 direct batch lanes must be 1..=64, got {lanes}"));
    }
    let w = [2u64, 4, 8, 32, 64]
        .into_iter()
        .find(|&w| w >= u64::from(lanes))
        .unwrap_or(64);
    Ok(w)
}

pub fn serving_bytes_batch(spec: &ModelSpec, lanes: u32, max_ctx: u64) -> std::result::Result<u64, String> {
    let t = step_width_for_lanes(lanes)?;
    let plan = RowsPlan::build_batched_ctx(spec, t, max_ctx)?;
    let (_, total) = batch_allocation(&plan)?;
    if total > (93u64 << 30) {
        return Err(format!(
            "q4 direct batch (lanes={lanes}, width={t}, max_ctx={max_ctx}) needs {:.2} GiB HBM, exceeds the Direct batch budget of 93 GiB",
            total as f64 / (1u64 << 30) as f64
        ));
    }
    Ok(total)
}

// TODO(rusty-bends-overhaul): charge the requested data and shared arenas
// plus the SDK's private regions exactly once. Routes live in the latter.
fn batch_allocation(plan: &RowsPlan) -> std::result::Result<(DagConfig, u64), String> {
    use super::super::decode::{COMPACT, SETUP};
    let data = plan.layout.bytes()
        .checked_add(plan.scratch_bytes)
        .and_then(|v| v.checked_add(line_bytes(plan.rows)))
        .and_then(|v| v.checked_add(16 << 20))
        .and_then(|v| v.checked_next_multiple_of(4096))
        .ok_or("q4 batch HBM overflow")?;
    let cfg = DagConfig {
        hbm_bytes: data,
        shared_bytes: g2cf_exec::runtime::dag::MAX_SHARED_BYTES,
    }.validate_compact().map_err(|e| e.to_string())?;
    let total = data.checked_add(cfg.shared_bytes + SETUP + H6_BYTES + COMPACT)
        .ok_or("q4 batch reservation overflow")?;
    Ok((cfg, total))
}

pub(crate) fn plan_report_batch(
    spec: &ModelSpec,
    lanes: u32,
    max_ctx: u64,
) -> std::result::Result<(MemReport, u64), String> {
    let t = step_width_for_lanes(lanes)?;
    let plan = RowsPlan::build_batched_ctx(spec, t, max_ctx)?;
    let layout = &plan.layout;
    let ids = line_bytes(t);
    let (_, total) = batch_allocation(&plan)?;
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
        layout.step_io + plan.scratch_bytes + ids,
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
    Ok((r, total))
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn xorshift64(mut x: u64) -> u64 {
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn sample_bf16_logits(row_bytes: &[u8], temperature: f32, top_k: usize, top_p: f32, seed: u64) -> u32 {
    let inv_t = 1.0f32 / temperature.max(1e-6);
    let mut max_v = f32::NEG_INFINITY;
    let mut vals = Vec::with_capacity(VOCAB);
    for (i, pair) in row_bytes.chunks_exact(2).enumerate() {
        let v = bf16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
        if v.is_finite() {
            if v > max_v {
                max_v = v;
            }
            vals.push((v, i as u32));
        }
    }
    if vals.is_empty() {
        return 0;
    }
    let cutoff = max_v - 20.0 * temperature;
    vals.retain(|&(v, _)| v >= cutoff);
    vals.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    if top_k > 0 && vals.len() > top_k {
        vals.truncate(top_k);
    }
    let mut probs = Vec::with_capacity(vals.len());
    let mut sum = 0.0f64;
    for &(v, id) in &vals {
        let p = f64::from(((v - max_v) * inv_t).exp());
        sum += p;
        probs.push((p, id));
    }
    if top_p > 0.0 && top_p < 1.0 && probs.len() > 1 {
        let target = sum * f64::from(top_p);
        let mut cum = 0.0f64;
        let mut keep = probs.len();
        for (i, &(p, _)) in probs.iter().enumerate() {
            cum += p;
            if cum >= target {
                keep = i + 1;
                break;
            }
        }
        probs.truncate(keep);
        sum = probs.iter().map(|&(p, _)| p).sum();
    }
    let r = (xorshift64(seed) >> 11) as f64 / ((1u64 << 53) as f64);
    let mut target = r * sum;
    for &(p, id) in &probs {
        target -= p;
        if target <= 0.0 {
            return id;
        }
    }
    probs[0].1
}

pub struct Q4SampleSpec {
    pub lane: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

pub struct Q4LaneAdmit {
    pub lane: usize,
    pub prompt: Vec<i32>,
    pub params: GenParams,
}

pub struct Q4LaneStepResult {
    pub tokens: Vec<(usize, i32)>,
    pub dones: Vec<(usize, GenReport)>,
}

struct ServerLane {
    prompt: Vec<i32>,
    params: GenParams,
    generated: Vec<i32>,
    pos: usize,
    ple_ctx: PleContext,
    started: Instant,
    first_tok_at: Option<Instant>,
    launches: u64,
}

/// Owned batched Qwen4 Direct-SCAL engine for `lanes` (step width `t in {2, 4, 8, 32, 64}`).
pub struct Q4BatchLaneServer {
    plan: Box<RowsPlan>,
    session: DagSession,
    owner: crate::engine::direct_owner::Owner,
    buf: Buffers,
    ple: HostPle,
    // Holds PreparedDags + route storage for parity 0 and 1.
    programs: [Vec<super::live::Part>; 2],
    _route_storage: ResidentBuffer,
    widths: rows::Rows,
    odd: bool,
    lanes: usize,
    step_width: usize,
    slots: Vec<Option<ServerLane>>,
    eos_ids: Vec<i32>,
    ledger: [u64; 5],
}

impl Q4BatchLaneServer {
    pub fn open(cfg: &EngineConfig, h6: &Path, lanes: u32) -> std::result::Result<Self, String> {
        Self::open_with_parent(cfg, h6, lanes, None)
    }

    pub(crate) fn open_with_parent(
        cfg: &crate::engine::EngineConfig,
        h6: &Path,
        lanes: u32,
        parent: Option<u32>,
    ) -> std::result::Result<Self, String> {
        let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
        spec.moe_routed = true;
        let t = step_width_for_lanes(lanes)?;
        let max_ctx = if cfg.max_ctx == 0 { KV_CHUNK } else { cfg.max_ctx };
        let plan = Box::new(RowsPlan::build_batched_ctx(&spec, t, max_ctx)?);

        // Pre-authenticate all kernel ELFs offline using a single valid Gaudi 2 HBM dummy arena.
        let dummy_total = (plan.layout.bytes() + plan.scratch_bytes + line_bytes(t) + ROUTES + (64 << 20))
            .next_multiple_of(4096);
        let mut dummy_arena = Arena::hbm(0x1001_6000_0000_0000, dummy_total)
            .map_err(|e| format!("q4 batch dummy arena ({dummy_total} bytes): {e}"))?;
        let dummy_model = dummy_arena
            .persistent(plan.layout.bytes(), CACHE_LINE)
            .map_err(|e| e.to_string())?;
        let dummy_scratch = dummy_arena
            .persistent(plan.scratch_bytes, CACHE_LINE)
            .map_err(|e| e.to_string())?;
        let dummy_ids = dummy_arena
            .persistent(line_bytes(t), CACHE_LINE)
            .map_err(|e| e.to_string())?;
        let dummy_routes = dummy_arena
            .persistent(ROUTES, CACHE_LINE)
            .map_err(|e| e.to_string())?;
        let dummy_seq = Bound {
            p: &plan,
            b: plan.bind(dummy_model, dummy_scratch)?,
            odd: false,
            id_lines: dummy_ids,
        }
        .lower(dummy_routes)
        .map_err(|e| format!("q4 batch offline lower: {e}"))?;
        let lib = Library::load(&dummy_seq.ops, &cfg.kernels_dir)
            .map_err(|e| format!("q4 batch load kernels: {e}"))?;

        let mut h6_bytes = Vec::new();
        File::open(h6)
            .and_then(|mut f| f.read_to_end(&mut h6_bytes))
            .map_err(|e| format!("read H6: {e}"))?;
        if h6_bytes.len() as u64 != H6_BYTES {
            return Err(format!("H6 size {}, expected {H6_BYTES}", h6_bytes.len()));
        }
        let coeffs = Coefficients::verify(H6_VERSION, &h6_bytes).map_err(|e| e.to_string())?;

        let store = SafetensorsStore::open(&cfg.model_dir)
            .map_err(|e| format!("open safetensors: {e}"))?;
        let cfg_text = std::fs::read_to_string(cfg.model_dir.join("config.json"))
            .map_err(|e| format!("read config.json: {e}"))?;
        let root = crate::json::parse_json(&cfg_text)
            .map_err(|e| format!("parse config.json: {e}"))?;
        let ple = HostPle::open(
            &cfg.model_dir,
            &store,
            root.get("text_config").unwrap_or(&root),
            &[1],
            spec.n_layers,
        )?
        .ok_or_else(|| "missing Direct-SCAL PLE table".to_string())?;

        let (dcfg, _) = batch_allocation(&plan)?;
        let (report, _) = plan_report_batch(&spec, lanes, max_ctx)?;
        let owner = crate::engine::direct_owner::Owner::open(&cfg.model_dir, lanes, &report, parent)?;
        let mut session = DagSession::open_compact_mme_reports(dcfg)
            .or_else(|_| DagSession::open_compact_mme(dcfg))
            .map_err(|e| format!("open Compact MME SCAL: {e}"))?;
        if std::thread::available_parallelism().map_or(false, |n| n.get() >= 3) {
            let _ = session.set_completion_spin_limit(std::time::Duration::from_millis(10));
        }
        session.install_h6(&coeffs).map_err(|e| e.to_string())?;

        let buf = Buffers {
            model: session.alloc_hbm(plan.layout.bytes()).map_err(|e| e.to_string())?,
            scratch: session.alloc_hbm(plan.scratch_bytes).map_err(|e| e.to_string())?,
            ids: session.alloc_hbm(line_bytes(t)).map_err(|e| e.to_string())?,
        };
        eprintln!(
            "[q4-batch] layout ready: lanes={lanes} (width={t}) max_ctx={max_ctx} (nch={}) HBM={:.2} GiB (weights={:.2} GiB, kv={:.2} GiB, recurrent={:.2} GiB, scratch={:.1} MiB)",
            max_ctx / KV_CHUNK,
            (plan.layout.bytes() + plan.scratch_bytes) as f64 / (1u64 << 30) as f64,
            plan.layout.weights as f64 / (1u64 << 30) as f64,
            plan.layout.kv as f64 / (1u64 << 30) as f64,
            plan.layout.recurrent as f64 / (1u64 << 30) as f64,
            plan.scratch_bytes as f64 / (1u64 << 20) as f64,
        );

        let widths = rows::Rows::new(t.min(8) as u32).map_err(|e| e.to_string())?;
        let auth = lib.authenticate(widths).map_err(|e| e.to_string())?;
        let pair = Pair::build(&mut session, &owner.lease, buf, &plan, &auth)
            .map_err(|e| format!("q4 batch build DAGs: {e}"))?;
        eprintln!(
            "[q4-batch] 40-layer Compact-MME DAGs ready (sections={}, free_pages={})",
            pair.programs[0].len(),
            session.free_command_pages()
        );

        let t_up = Instant::now();
        let bindings = plan.bind(buf.model.span(), buf.scratch.span())?;
        packed::upload(&plan, &bindings, &store, &spec, &mut session, buf.model, &owner.lease, &owner.live)
            .map_err(|e| format!("q4 batch upload weights: {e}"))?;
        eprintln!("[q4-batch] weights uploaded in {:.2}s", t_up.elapsed().as_secs_f64());

        // Zero the tail after weights (KV, recurrent states, checkpoints, step I/O, zero_slot).
        let mut off = plan.layout.weights;
        let zeros = vec![0u8; 8 << 20];
        while off < plan.layout.bytes() {
            let len = (plan.layout.bytes() - off).min(zeros.len() as u64);
            session
                .upload_range(buf.model, off, &zeros[..len as usize])
                .map_err(|e| e.to_string())?;
            off += len;
        }

        let ledger = owner.ledger;
        let eos_ids = spec.eos_token_ids.clone();
        let Pair {
            programs,
            storage,
            widths,
            ..
        } = pair;

        owner.live.set_phase("idle", "ready");
        Ok(Self {
            plan,
            session,
            owner,
            buf,
            ple,
            programs,
            _route_storage: storage,
            widths,
            odd: false,
            lanes: lanes as usize,
            step_width: t as usize,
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
        let bindings = self
            .plan
            .bind(self.buf.model.span(), self.buf.scratch.span())?;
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
        let b = self.lanes;
        let t = self.step_width;
        let max_ctx = self.plan.max_ctx as usize;
        let mut dones = Vec::new();
        for &lane in cancels {
            if let Some(st) = self.slots.get_mut(lane).and_then(|s| s.take()) {
                self.owner.retire(lane);
                dones.push((lane, Self::finish_report(&st, false, true)));
            }
        }
        for admit in admits {
            if admit.lane < b {
                self.owner.admit(admit.lane, admit.prompt.len());
                self.reset_lane(admit.lane)?;
                self.slots[admit.lane] = Some(ServerLane {
                    prompt: admit.prompt,
                    params: admit.params,
                    generated: Vec::new(),
                    pos: 0,
                    ple_ctx: PleContext::new(&self.ple.cfg),
                    started: Instant::now(),
                    first_tok_at: None,
                    launches: 0,
                });
            }
        }

        let mut tok_ids = vec![0i32; t];
        let mut cursors = vec![0i32; t];
        let mut ple_bytes = vec![0u8; 2 * HIDDEN * t];
        let mut greedy_lanes = Vec::new();
        let mut sample_specs = Vec::new();
        let mut producing = Vec::new();
        let mut any_active = false;

        for i in 0..b {
            if let Some(st) = self.slots[i].as_mut() {
                any_active = true;
                cursors[i] = st.pos as i32;
                st.launches += 1;
                let id = if st.pos < st.prompt.len() {
                    if st.pos + 1 == st.prompt.len() {
                        producing.push(i);
                    }
                    st.prompt[st.pos]
                } else {
                    producing.push(i);
                    *st.generated.last().unwrap()
                };
                tok_ids[i] = id;
                self.ple.tables[0].1.lookup_bf16_bytes(
                    &st.ple_ctx,
                    &[id],
                    &mut ple_bytes[i * 2 * HIDDEN..(i + 1) * 2 * HIDDEN],
                )?;
                st.ple_ctx.advance(&[id]);
            }
        }
        if !any_active {
            self.owner.completed();
            return Ok(Q4LaneStepResult {
                tokens: Vec::new(),
                dones,
            });
        }

        for &i in &producing {
            let st = self.slots[i].as_ref().unwrap();
            let gi = st.generated.len();
            if st.params.force_tokens.as_ref().is_some_and(|f| gi < f.len()) {
                continue;
            }
            if st.params.temperature <= 0.0 {
                greedy_lanes.push(i);
            } else {
                sample_specs.push(Q4SampleSpec {
                    lane: i,
                    temperature: st.params.temperature,
                    top_k: st.params.top_k as usize,
                    top_p: st.params.top_p,
                    seed: st.params.seed ^ ((i as u64) << 32) ^ (st.pos as u64),
                });
            }
        }

        let bindings = self
            .plan
            .bind(self.buf.model.span(), self.buf.scratch.span())?;
        let odd = self.odd;
        self.buf
            .put(&mut self.session, bindings.tensor("L1_ple_emb", odd)?, &ple_bytes)?;
        let id_bytes: Vec<u8> = tok_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.buf
            .put(&mut self.session, bindings.tensor("ids", odd)?, &id_bytes)?;
        let mut id_lines = vec![0u8; t * CACHE_LINE as usize];
        for (line, &id) in id_lines
            .chunks_exact_mut(CACHE_LINE as usize)
            .zip(&tok_ids)
        {
            line[..4].copy_from_slice(&id.to_le_bytes());
        }
        self.session.upload_range(self.buf.ids, 0, &id_lines)?;
        for i in 0..t {
            let cname = format!("s{i}_cursor");
            self.buf.put(
                &mut self.session,
                bindings.tensor(&cname, odd)?,
                &cursors[i].to_le_bytes(),
            )?;
        }

        self.owner.lease.verify()?;
        for part in &self.programs[usize::from(odd)] {
            let r = self.session.run(&part.program)?;
            if r.mme_passthrough != part.stock
                || !rows::counters(
                    self.widths,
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

        let mut picked = vec![0i32; t];
        if !greedy_lanes.is_empty() {
            let raw = self.buf.read(&mut self.session, bindings.tensor("tokens", odd)?)?;
            for (i, c) in raw.chunks_exact(4).enumerate().take(t) {
                picked[i] = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        if !sample_specs.is_empty() {
            let raw = self.buf.read(&mut self.session, bindings.tensor("logits", odd)?)?;
            let mut results = vec![(0usize, 0u32); sample_specs.len()];
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(sample_specs.len());
                for sp in &sample_specs {
                    let row = &raw[sp.lane * VOCAB * 2..(sp.lane + 1) * VOCAB * 2];
                    let (lane, temp, tk, tp, sd) =
                        (sp.lane, sp.temperature, sp.top_k, sp.top_p, sp.seed);
                    handles.push(scope.spawn(move || (lane, sample_bf16_logits(row, temp, tk, tp, sd))));
                }
                for (dst, h) in results.iter_mut().zip(handles) {
                    *dst = h.join().expect("q4 sample worker panicked");
                }
            });
            for (lane, tok) in results {
                picked[lane] = tok as i32;
            }
        }

        let now = Instant::now();
        let mut tokens = Vec::new();
        for i in 0..b {
            let mut finished: Option<(bool, bool)> = None;
            if let Some(st) = self.slots[i].as_mut() {
                let produced = st.pos + 1 >= st.prompt.len();
                st.pos += 1;
                self.owner.advanced(i, st.pos, now.duration_since(st.started));
                if produced {
                    let gi = st.generated.len();
                    let tok = if let Some(forced) = st.params.force_tokens.as_ref().and_then(|f| f.get(gi)) {
                        *forced
                    } else {
                        picked[i]
                    };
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
                dones.push((i, Self::finish_report(&st, eos, cancelled)));
            }
        }
        self.owner.completed();
        Ok(Q4LaneStepResult { tokens, dones })
    }

    fn finish_report(st: &ServerLane, stopped_by_eos: bool, stopped_by_cancel: bool) -> GenReport {
        let now = Instant::now();
        let ttft_ms = st
            .first_tok_at
            .map(|t| t.duration_since(st.started).as_secs_f64() * 1000.0)
            .unwrap_or_else(|| now.duration_since(st.started).as_secs_f64() * 1000.0);
        let decode_ms = st
            .first_tok_at
            .map(|t| now.duration_since(t).as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let mut r = GenReport::default();
        r.prompt_tokens = st.prompt.len();
        r.generated_tokens = st.generated.clone();
        r.ttft_ms = ttft_ms;
        r.prefill_tok_s = if ttft_ms > 0.0 {
            st.prompt.len() as f64 / (ttft_ms / 1000.0)
        } else {
            0.0
        };
        r.decode_ms = decode_ms;
        r.decode_tok_s = if decode_ms > 0.0 && st.generated.len() > 1 {
            (st.generated.len() - 1) as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        r.ms_per_step = if st.launches > 0 {
            (ttft_ms + decode_ms) / st.launches as f64
        } else {
            0.0
        };
        r.stopped_by_eos = stopped_by_eos;
        r.stopped_by_cancel = stopped_by_cancel;
        r.launches = st.launches;
        r.tokens_per_launch = if st.launches > 0 {
            st.generated.len() as f64 / st.launches as f64
        } else {
            0.0
        };
        r.method = "q4-direct-batch".to_string();
        r
    }

    pub fn close(mut self) -> Result<()> {
        for parts in self.programs {
            for p in parts {
                let _ = self.session.release(p.program);
            }
        }
        self.session.close()?;
        Ok(())
    }
}

pub fn run_cli(args: &[String]) -> std::result::Result<(), String> {
    crate::signals::run_direct_command(|| run_guarded(args))
}

fn run_guarded(args: &[String]) -> std::result::Result<(), String> {
    let mut df_args = crate::dfusion::Arguments::default();
    let mut model_dir: Option<PathBuf> = None;
    let mut kernels_dir: Option<PathBuf> = None;
    let mut h6_path: Option<PathBuf> = None;
    let mut prompts_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut lanes: u32 = 8;
    let mut max_ctx: u64 = KV_CHUNK;
    let mut max_new: u64 = 128;
    let mut temperature: f32 = 0.0;
    let mut top_k: u64 = 0;
    let mut top_p: f32 = 1.0;
    let mut seed: u64 = 42;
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
            "--seed" => seed = next(&mut i, a)?.parse().map_err(|e| format!("bad seed: {e}"))?,
            "--no-eos" => stop_on_eos = false,
            flag if flag.starts_with("--dfusion-") => df_args.set(flag, next(&mut i, flag)?)?,
            _ => return Err(format!("unknown --q4-direct-batch option: {a}")),
        }
        i += 1;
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

    let mut cfg = EngineConfig::new(model_dir, kernels_dir);
    cfg.max_ctx = max_ctx;
    cfg.lanes = u64::from(lanes);
    let teacher = BatchTeacher::open(df_args, &cfg, None)?;
    let mut srv = Q4BatchLaneServer::open(&cfg, &h6_path, lanes)?;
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
    crate::engine::direct_owner::finish_command(run, srv.close())
}

#[cfg(test)]
#[test]
fn verifier_lane_memory_includes_every_session_reservation() {
    let spec = crate::engine::qwen4::tests::spec_35b();
    for (lanes, ctx) in [(2, 4096), (3, 8192)] {
        let (report, total) = plan_report_batch(&spec, lanes, ctx).unwrap();
        assert_eq!(serving_bytes_batch(&spec, lanes, ctx).unwrap(), total);
        assert!(report.matches_plan(total));
        let [weights, kv, state, scratch, other] = report.totals();
        assert!(weights > 0 && kv > 0 && state > 0 && scratch > 0);
        assert!(other >= (80 << 20) + H6_BYTES);
    }
}
