//! Per-card operations run on the existing worker thread between commands.
//! The worker flushes pending border transfers before entering here.
use super::*;
use std::cell::{Cell, RefCell};
use std::fmt::Write as _;

thread_local! {
    static RANK: RefCell<Option<Rank>> = const { RefCell::new(None) };
    static HEAD: Cell<Option<Head>> = const { Cell::new(None) };
    static OPENED: RefCell<Vec<(&'static str, String)>> = const { RefCell::new(Vec::new()) };
}

/// Called where the engine resolves an option that its backend does not keep.
pub(in crate::engine::nemochonk::cards::direct_stage) fn opened(
    key: &'static str,
    value: &impl std::fmt::Debug,
) {
    OPENED.with_borrow_mut(|o| o.push((key, group::word(value))));
}

/// The options this stage runs with, as the engine resolved them. The first ones are always
/// named, the others only when they are not the engine's default.
// TODO(proof #1217): every value comes from the options the stage was opened with, read before any candidate changes one.
fn settings(b: &DirectStageBackend) -> Result<String, String> {
    let (f, p, d) = (&b.arena.formats, &b.prefill_options, &b.dsa_geom);
    let tiles = tile_rule(&b.spec, b.arena.world_size, b.arena.max_ctx)?;
    let on = |x: bool| u8::from(x).to_string();
    let mut all = super::format_words(f, b.spec.vocab_size);
    all.extend([
        ("kv", b.arena.lane_state.kv_format.label().to_owned()),
        (
            "index",
            b.arena.lane_state.indexer_format.label().to_owned(),
        ),
        ("chain", on(b.prefill_chain)),
        ("prompt-order", group::word(&p.dag_order)),
        ("write-order", group::word(&b.stage_order)),
    ]);
    OPENED.with_borrow(|o| all.extend(o.iter().cloned()));
    all.extend([
        ("tile", tiles.tile_rows.to_string()),
        ("slot", p.tiles.slot_h.to_string()),
        ("fine-scan", on(d.even_batches)),
    ]);
    for (key, set) in [
        ("adaptive-tile", tiles.adaptive_tile),
        ("scan-split", p.split_scan),
        ("head-pingpong", p.head_pingpong),
        ("mask-tail", p.mask_tail),
        ("buckets", b.prefill_buckets),
        ("pool-pin", p.tiles.pool_pin),
        ("cross-lane-cache", p.tiles.share_lanes),
        // (the engine refuses the overlap, and nothing else, without V2 experts)
        ("v2-overlap", check_v2_overlap(false).is_err()),
        ("moe-sram", b.arena.moe_sram),
        ("idx-fastpath", d.decode_idx_fastpath),
        ("dsa-dense-short", d.dsa_dense_short),
        ("dsa-fp8-mme", d.dsa_fp8_mme),
        ("dsa-fp8-mme-decode", d.dsa_fp8_mme_decode),
        ("dsa-contig-kv", d.dsa_contig_kv),
        ("async-borders", b.border_banks_layout.is_some()),
        ("prepare-ahead", b.prepares_ahead == crate::decisions::WaitingPrograms::StepsAndTiles),
        ("no-decode-cache", b.bypass_decode_cache),
        ("bf16-join", b.bf16_join),
    ] {
        if set {
            all.push((key, on(true)));
        }
    }
    if b.prepares_ahead == crate::decisions::WaitingPrograms::Steps {
        all.push(("prepare-ahead", "steps".to_owned()));
    }
    let usual = PrefillOptions::default();
    for (key, value, default) in [
        (
            "stages",
            group::word(&f.balance),
            group::word(&StageFormats::BF16.balance),
        ),
        (
            "v2-hbm",
            group::word(&f.v2_compact),
            group::word(&StageFormats::BF16.v2_compact),
        ),
        (
            "attention-order",
            group::word(&p.wave_order),
            group::word(&usual.wave_order),
        ),
        (
            "split-mixer",
            group::word(&p.tiles.split),
            group::word(&usual.tiles.split),
        ),
        (
            "short-tile",
            group::word(&p.tiles.short_tile),
            group::word(&usual.tiles.short_tile),
        ),
    ] {
        if value != default {
            all.push((key, value));
        }
    }
    let items: Vec<_> = all.iter().map(|(k, v)| format!("{k}={v}")).collect();
    Ok(items.join("\t"))
}

/// Where the last stage's latest program left its scores.
#[derive(Clone, Copy)]
struct Head {
    hidden: Span,
    scores: Span,
    rows: u32,
    vocab: u32,
    fp32: bool,
    layout: HeadLogitsLayout,
}

pub(in crate::engine::nemochonk::cards::direct_stage) fn scored(
    [hidden, scores]: [Span; 2],
    rows: u32,
    vocab: u32,
    fp32: bool,
    layout: HeadLogitsLayout,
) {
    HEAD.set(Some(Head {
        hidden,
        scores,
        rows,
        vocab,
        fp32,
        layout,
    }));
}

/// Serving stops when the card names no usable token, for example on scores that are not finite.
/// Here the step ends without a token, and the scores then show what is wrong with the candidate.
// TODO(proof #1217): a step without a usable token never passes the exactness check.
pub(in crate::engine::nemochonk::cards::direct_stage) fn picked(
    tokens: Result<Vec<i32>, String>,
    rows: u32,
) -> Vec<i32> {
    tokens.unwrap_or_else(|e| {
        eprintln!("Rapid: the card named no token: {e}");
        vec![-1; rows as usize]
    })
}

struct Rank {
    root: PathBuf,
    uploaded: u64,
    cards: usize,
    step: u64,
    pool: Pool,
    trials: Vec<Trial>,
    round: usize,
    arm: usize,
    sample: usize,
    start: Option<Start>,
    /// The first control of a round records the graphs and kernels it binds.
    capturing: bool,
    /// The lane as the control left it at the start of each window of a token replay.
    marks: Vec<Option<Start>>,
    /// The control's committed state, by the position a replay or a window of it ended at.
    expected: BTreeMap<u64, Vec<Vec<u8>>>,
    before: Option<[ProgramCacheStats; 5]>,
    /// Measured 4 KiB command pages used by the active workload's control program (live mode).
    control_cmd_pages: usize,
}

pub(in crate::engine::nemochonk::cards::direct_stage) fn install(
    root: PathBuf,
    uploaded: u64,
    cards: usize,
) {
    RANK.set(Some(Rank {
        root,
        uploaded,
        cards,
        step: 0,
        pool: Pool::default(),
        trials: Vec::new(),
        round: 0,
        arm: 0,
        sample: 0,
        start: None,
        capturing: false,
        marks: Vec::new(),
        expected: BTreeMap::new(),
        before: None,
        control_cmd_pages: 0,
    }));
}

pub(in crate::engine::nemochonk::cards::direct_stage) fn worker(
    b: &mut DirectStageBackend,
    operation: &str,
) -> Result<(String, Vec<f32>), String> {
    RANK.with_borrow_mut(|slot| {
        let r = slot.as_mut().ok_or("Rapid worker not initialized")?;
        let (n, cmd) = operation.split_once(' ').ok_or("missing operation index")?;
        if n.parse::<u64>().ok() != r.step.checked_add(1) || r.step == u64::MAX {
            return Err("non-consecutive worker operation".into());
        }
        r.step += 1;
        let (data, scores) = if cmd == "scores" {
            ("ok".into(), r.scores(b)?)
        } else {
            (r.apply(b, cmd)?, Vec::new())
        };
        let proof = format!("{} {} {}\t{data}", b.arena.rank, std::process::id(), r.step);
        Ok((proof, scores))
    })
}

struct Start {
    lane: LaneRuntimeState,
    spans: Vec<(Span, Vec<u8>)>,
}

// TODO(proof #1217): a timed replay saves, restores and compares every KV and index row written behind the prefix (`[prefix, prefix + rows)`), without copying the read-only `[0, prefix)` prefix.
fn rows(b: &DirectStageBackend, t: &Trial) -> Result<Vec<Span>, String> {
    let end = t.positions().ok_or("attempt beyond loaded context")?;
    if end as u64 > b.arena.max_ctx {
        return Err("attempt beyond loaded context".into());
    }
    if t.replay.is_some() {
        // A token replay starts at position zero and writes every row before it reads it. The
        // rows of a whole context are neither saved nor compared. Tokens and scores are, at the
        // places a block is checked: behind its last row read and behind every generated token.
        return Ok(Vec::new());
    }
    Ok(b.bound_lane(0)?
        .append_only_range_spans(t.prefix as u32, t.rows as u32)
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|(_, _, span)| span)
        .collect())
}

impl Start {
    // TODO(proof #1217): the saved lane covers every GDP slot and every KV and index row the replay can read or write.
    fn capture(b: &mut DirectStageBackend, t: &Trial) -> Result<Self, String> {
        let spans = rows(b, t)?;
        Self::at(b, t.prefix as u64, spans)
    }

    /// The lane at `pos` with these rows. A window of a token replay starts from one without
    /// rows: those in front of it stay on the card, and it writes its own before it reads them.
    fn at(b: &mut DirectStageBackend, pos: u64, mut spans: Vec<Span>) -> Result<Self, String> {
        if b.lane_states[0].pos != pos {
            return Err("the lane did not reach the requested position".into());
        }
        for g in &b.bound_lane(0)?.gdp {
            spans.extend([g.state, g.conv]);
            spans.extend(g.kp);
            spans.extend(g.p);
        }
        let mut saved = Vec::new();
        for span in spans {
            saved.push((span, b.download_bytes(span)?));
        }
        Ok(Self {
            lane: b.lane_states[0].clone(),
            spans: saved,
        })
    }

    fn restore(&self, b: &mut DirectStageBackend) -> Result<(), String> {
        for (span, bytes) in &self.spans {
            b.upload_bytes(*span, bytes)?;
        }
        b.lane_states[0] = self.lane.clone();
        Ok(())
    }
}

// TODO(proof #1217): compare committed state and every live KV/index row on every rank, excluding unused scratch.
fn state(b: &mut DirectStageBackend, t: &Trial) -> Result<Vec<Vec<u8>>, String> {
    let end = t.positions().ok_or("partial stage replay")? as u64;
    // A token replay is compared where a stretch of whole blocks ends.
    let pos = b.lane_states[0].pos;
    let whole = t.replay.is_some() && pos != 0 && pos.is_multiple_of(plan::BLOCK_ROWS as u64);
    if pos != end && !(whole && pos < end) {
        return Err("partial stage replay".into());
    }
    let slots = b.lane_states[0].conv_slot.clone();
    let lane = b.bound_lane(0)?;
    let mut live = group::committed(&slots, lane.gdp.len(), |i, slot| {
        let g = &lane.gdp[i];
        let conv = g.conv_slot(slot).map_err(|e| e.to_string())?;
        Ok([b.download_bytes(g.state)?, b.download_bytes(conv)?])
    })?;
    for span in rows(b, t)? {
        live.push(b.download_bytes(span)?);
    }
    Ok(live)
}

impl Rank {
    fn apply(&mut self, b: &mut DirectStageBackend, cmd: &str) -> Result<String, String> {
        let args: Vec<_> = cmd.split_whitespace().collect();
        match args.as_slice() {
            ["hello"] if self.step == 1 => {
                if !b.has_compact_mme
                    || (b.arena.formats.v2_experts
                        && b
                            .arena
                            .blocks
                            .iter()
                            .any(|blk| matches!(blk.ffn, FfnWeightsPlan::ShortcutMoe(_)))
                        && b.moe_v2_plans.is_empty())
                {
                    return Err("requires authenticated reports (and V2 expert weights when experts=fp8-v2)".into());
                }
                return Ok(format!("{} {}", self.uploaded, b.hbm_used_bytes()));
            }
            ["settings"] if self.round == 0 => return settings(b),
            ["round", n, pin, base] => {
                let n = n.parse::<usize>().map_err(|_| "round index")?;
                if n != self.round + 1 || n > group::MAX_ROUNDS {
                    return Err("worker round out of sequence".into());
                }
                let dir = group::slot(&self.root, n);
                let pinned = |file, max, pin: &str| {
                    let raw = text(&dir.join(file), max)?;
                    if hex(&g2cf_proto::crypto::sha384(raw.as_bytes())) != pin {
                        return Err(format!("round {file} changed in transit"));
                    }
                    Ok(raw)
                };
                let base = match *base {
                    "-" => None,
                    pin => Some(group::baseline(&pinned("baseline", MAX_BASELINE, pin)?)?),
                };
                let (control, trials) =
                    group::batch(&pinned("plan", 262144, *pin)?, base, self.cards)?;
                for t in &trials {
                    t.depth(self.cards)?;
                    if let Some(hash) = &t.orders {
                        self.pool.load_orders(&dir, hash)?;
                    }
                    for k in &t.kernels {
                        self.pool.check(&dir, k)?;
                    }
                }
                self.trials = trials;
                self.trials.insert(0, control);
                self.pool.select(b, &self.trials[0])?;
                self.start = None;
                self.capturing = false;
                self.marks.clear();
                self.expected.clear();
                self.before = None;
                self.round = n;
                b.reset_lane(0)?;
                for span in rows(b, &self.trials[0])? {
                    b.upload_bytes(span, &vec![0; span.bytes() as usize])?;
                }
            }
            ["save"] if self.round > 0 && self.start.is_none() => {
                self.start = Some(Start::capture(b, &self.trials[0])?);
            }
            ["select", index, id] if self.start.is_some() && self.before.is_none() => {
                self.arm = index.parse().map_err(|_| "invalid program index")?;
                let t = self.trials.get(self.arm).ok_or("invalid program index")?;
                if *id != t.id || (self.arm != 0 && self.expected.is_empty()) {
                    return Err("worker selected the wrong program".into());
                }
                let capturing = self.expected.is_empty() || (self.arm == 0 && t.replay.is_some());
                self.pool
                    .select_with_budget(b, t, self.control_cmd_pages, capturing)?;
                if capturing {
                    program::capture();
                    self.capturing = true;
                }
                self.sample = 0;
            }
            ["restore"] if self.before.is_none() => {
                self.start
                    .as_ref()
                    .ok_or("missing saved state")?
                    .restore(b)?;
                HEAD.set(None);
                self.before = Some(program::stats(b));
            }
            // TODO(proof #1217): a window starts only from a position the control of this round kept, with its lane and recurrent state.
            ["mark", slot, pos] if self.arm == 0 && self.before.is_some() => {
                let slot = slot.parse::<usize>().map_err(|_| "invalid slot")?;
                let pos = pos.parse::<u64>().map_err(|_| "invalid position")?;
                if slot >= plan::MAX_MARKS || self.trials[0].replay.is_none() {
                    return Err("invalid kept position".into());
                }
                self.marks.resize_with(self.marks.len().max(slot + 1), || None);
                self.marks[slot] = Some(Start::at(b, pos, Vec::new())?);
            }
            ["rewind", slot, pos] if self.start.is_some() => {
                let slot = slot.parse::<usize>().map_err(|_| "invalid slot")?;
                let pos = pos.parse::<u64>().map_err(|_| "invalid position")?;
                let kept = self.marks.get(slot).and_then(Option::as_ref);
                let kept = kept.filter(|k| k.lane.pos == pos).ok_or("no such kept position")?;
                kept.restore(b)?;
                HEAD.set(None);
                if self.before.is_none() {
                    self.before = Some(program::stats(b));
                }
            }
            ["ended"] if self.before.is_some() => return self.settle(b).map(Into::into),
            ["inspect"] => return self.inspect(b),
            ["wait"] if self.before.is_none() => {
                b.live.set_phase("ready", "Rapid waiting for a round")
            }
            ["live_workload", path, pin] if self.before.is_none() => {
                let raw = text(Path::new(path), MAX_BASELINE)?;
                if hex(&g2cf_proto::crypto::sha384(raw.as_bytes())) != *pin {
                    return Err("live control plan changed in transit".into());
                }
                let control = Trial::parse(raw.trim_end_matches('\n'))?;
                control.depth(self.cards)?;
                self.trials = vec![control];
                self.pool.select(b, &self.trials[0])?;
                self.start = None;
                self.capturing = false;
                self.marks.clear();
                self.expected.clear();
                self.before = None;
                self.control_cmd_pages = 0;
                self.round = self.round.saturating_add(1).max(1);
                b.reset_lane(0)?;
            }
            ["live_save"] if self.round > 0 && self.before.is_none() => {
                // Zero everything the measured window writes behind the resident prefix before
                // capturing the baseline start snapshot so every candidate starts identically.
                for span in rows(b, &self.trials[0])? {
                    b.upload_bytes(span, &vec![0; span.bytes() as usize])?;
                }
                self.start = Some(Start::capture(b, &self.trials[0])?);
            }
            ["live_mark_cmd"] if self.round > 0 && self.before.is_none() => {
                let (free, total) = program::code_pool_pages(b)?;
                self.control_cmd_pages = total.saturating_sub(free);
                let slots = plan::code_slots_left(total, self.control_cmd_pages);
                return Ok(format!(
                    "{free} {total} {} {slots} {}",
                    self.control_cmd_pages,
                    self.pool.host_bytes()
                ));
            }
            ["live_budget"] => {
                let (free, total) = program::code_pool_pages(b)?;
                let slots = plan::code_slots_left(total, self.control_cmd_pages);
                return Ok(format!(
                    "{free} {total} {} {slots} {}",
                    self.control_cmd_pages,
                    self.pool.host_bytes()
                ));
            }
            ["live_prepare", path, pin] if self.start.is_some() && self.before.is_none() => {
                let result: Result<(), String> = (|| {
                    let raw = text(Path::new(path), 65536)?;
                    if hex(&g2cf_proto::crypto::sha384(raw.as_bytes())) != *pin {
                        return Err("live candidate request changed in transit".into());
                    }
                    let mut lines = raw.lines();
                    let plan_line = lines.next().ok_or("missing live trial line")?;
                    let trial = Trial::parse(plan_line)?;
                    let control = self.trials.first().ok_or("no active live workload")?;
                    if trial.control() != control.control() {
                        return Err(
                            "candidate changes phase, prefix or rows of the active workload".into(),
                        );
                    }
                    let depth = control.depth(self.cards)?;
                    trial.follows(control, trial.depth(self.cards)? == depth)?;
                    let mut order_path: Option<(String, PathBuf)> = None;
                    let mut kernel_paths: BTreeMap<String, PathBuf> = BTreeMap::new();
                    for line in lines {
                        if line.is_empty() {
                            continue;
                        }
                        let parts: Vec<_> = line.split('\t').collect();
                        match parts.as_slice() {
                            ["order", hash, p] => {
                                order_path = Some(((*hash).to_owned(), PathBuf::from(p)));
                            }
                            ["kernel", target, p] => {
                                kernel_paths.insert((*target).to_owned(), PathBuf::from(p));
                            }
                            _ => return Err("malformed live staging entry".into()),
                        }
                    }
                    let mut new_kernels = 0usize;
                    for k in &trial.kernels {
                        if !self.pool.has_staged(k) {
                            new_kernels += 1;
                        }
                    }
                    if new_kernels > 0 {
                        let (_, total) = program::code_pool_pages(b)?;
                        let slots = plan::code_slots_left(total, self.control_cmd_pages);
                        if new_kernels > slots {
                            return Err(format!(
                                "code-budget-full: need {new_kernels} kernel slot(s), {slots} left"
                            ));
                        }
                    }
                    if let Some(hash) = &trial.orders {
                        let (oh, op) = order_path
                            .as_ref()
                            .ok_or("missing order file path for live candidate")?;
                        if oh != hash {
                            return Err("order hash mismatch in live candidate".into());
                        }
                        self.pool.load_order_file(op, hash)?;
                    }
                    for k in &trial.kernels {
                        let kp = kernel_paths
                            .get(&k.file)
                            .ok_or_else(|| format!("missing object path for {}", k.file))?;
                        self.pool.check_file(kp, k)?;
                    }
                    if self.trials.len() > 1 {
                        self.trials[1] = trial;
                    } else {
                        self.trials.push(trial);
                    }
                    Ok(())
                })();
                return match result {
                    Ok(()) => Ok("ok".into()),
                    Err(e) => Ok(format!("refused\t{}", e.replace(['\n', '\r', '\t'], " "))),
                };
            }
            _ => return Err(format!("invalid Rapid command or stage state: {cmd}")),
        }
        Ok("ok".into())
    }

    /// Every score of the step since the last restore, read back once from where the step left it.
    // TODO(proof #1217): scores are read at most once per restored replay, before any other program runs, so they belong to that replay.
    fn scores(&self, b: &mut DirectStageBackend) -> Result<Vec<f32>, String> {
        if self.before.is_none() {
            return Err("no replay to read scores from".into());
        }
        if b.arena.rank + 1 != b.arena.world_size {
            return Ok(Vec::new());
        }
        let h = HEAD.take().ok_or("the replay left no scores on the card")?;
        let read = b.decode_head_outputs_with_layout(
            h.hidden, h.scores, h.rows, h.vocab, h.fp32, h.layout, None,
        );
        HEAD.set(None);
        Ok(read?.1)
    }

    /// Compare the committed state with the control's at the same position, or keep it as the
    /// control's.
    // TODO(proof #1217): every position a replay or a window ends at has one control state, set by the control before any candidate is compared there.
    fn settle(&mut self, b: &mut DirectStageBackend) -> Result<&'static str, String> {
        let t = self.trials.get(self.arm).ok_or("no program")?;
        let observed = state(b, t)?;
        let end = b.lane_states[0].pos;
        if let Some(expected) = self.expected.get(&end) {
            return Ok(if *expected == observed { "ok" } else { "wrong-state" });
        }
        if self.arm != 0 {
            return Err("missing control state".into());
        }
        self.expected.insert(end, observed);
        Ok("ok")
    }

    fn inspect(&mut self, b: &mut DirectStageBackend) -> Result<String, String> {
        let before = self.before.take().ok_or("no matching restore")?;
        let mut status = "ok";
        if self.sample != 0 {
            let after = program::stats(b);
            if before
                .iter()
                .zip(after)
                .any(|(a, b)| a.misses != b.misses || a.evictions != b.evictions)
            {
                status = "cache-miss";
            } else if before.iter().zip(after).all(|(a, b)| a.hits == b.hits) {
                status = "uncached";
            }
        }
        let first = std::mem::take(&mut self.capturing);
        if self.settle(b)? != "ok" {
            status = "wrong-state";
        }
        let t = self.trials.get(self.arm).ok_or("no program")?;
        self.sample += 1;
        if self.sample != 1 {
            return Ok(status.into());
        }
        let tr = program::finish_sample0();
        if self.arm == 0 && !tr.selective && status == "ok" {
            self.pool.record_base_topology(&tr);
        }
        let mut data = format!(
            "{status}\n{} {} {} {} {}",
            tr.signature(t.tile, t.depth(self.cards)?),
            tr.graphs,
            tr.nodes,
            tr.moved,
            tr.binds
        );
        for (file, (count, pin)) in &tr.targets {
            write!(data, "\nk {file} {count} {}", hex(pin)).unwrap();
        }
        for hash in &tr.hits {
            write!(data, "\no {hash}").unwrap();
        }
        if first {
            for (hash, (count, graph)) in &tr.catalog {
                write!(data, "\ng {hash} {count} {graph}").unwrap();
            }
            for (file, count) in &tr.seen {
                write!(data, "\nt {file} {count}").unwrap();
            }
        }
        if data.len() > 16 << 20 {
            return Err("worker evidence exceeds the wire limit".into());
        }
        Ok(data)
    }
}
