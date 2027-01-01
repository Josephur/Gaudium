//! Coordinator for the native per-card workers. Selection, snapshots and
//! validation are barriers outside the timed pipeline calls.
use super::*;
use crate::engine::multi_card::worker::{pump_card_peer, read_reply, write_cmd, WorkerCmd, WorkerReply};
use plan::Phase;

pub(super) struct Cluster {
    pub(super) cards: CardCluster,
    pub(super) vocab: usize,
    pub(super) pids: Vec<u32>,
    pub(super) operation: u64,
    seq: u64,
}

pub(super) struct Output {
    pub(super) tokens: Vec<i32>,
    pub(super) compute: Vec<f64>,
}

impl Cluster {
    pub(super) fn new(cards: CardCluster, vocab: usize) -> Self {
        Self {
            cards,
            vocab,
            pids: vec![],
            operation: 0,
            seq: 0,
        }
    }

    // TODO(proof #1217): a joined run can start only after every expected opener confirms a matching rank, slice and allocation.
    pub(super) fn verify(
        &mut self,
        pcis: &[String],
        expected: &[u64],
        start: Instant,
    ) -> Result<String, String> {
        if self.cards.world_size() != pcis.len() || expected.len() != pcis.len() {
            return Err("partial launch".into());
        }
        for (i, m) in self.cards.members.iter().enumerate() {
            let WorkerHandle::Process(p) = &m.handle else {
                return Err("expected a live process".into());
            };
            if m.spec.rank != i
                || m.spec.pci.canonical() != pcis[i]
                || m.hbm_used_bytes != expected[i]
            {
                return Err(format!("rank {i} ready with a different PCI, rank or arena. Expected {} and {} bytes, got {} and {}",pcis[i],expected[i],m.spec.pci.canonical(),m.hbm_used_bytes));
            }
            self.pids.push(p.id());
        }
        group::check_cards(pcis.len(), &self.pids)?;
        let mut total = 0u64;
        for (i, reply) in self.send("hello")?.iter().enumerate() {
            let (uploaded, live) = reply.split_once(' ').ok_or("missing load record")?;
            let bytes = uploaded
                .parse::<u64>()
                .map_err(|_| "missing stage weights")?;
            if bytes == 0 || live.parse::<u64>().ok() != Some(expected[i]) {
                return Err("stage size mismatch".into());
            }
            let stage = &self.cards.members[i].spec;
            println!(
                "RAPID\tstage\t{i}\t{}\t{}\t{}\t{}\t{bytes}\t{live}",
                self.pids[i], pcis[i], stage.block_start, stage.block_end
            );
            total = total.checked_add(bytes).ok_or("upload counter overflow")?;
        }
        println!(
            "RAPID\tloaded\t{}\t{total}\t{}",
            std::process::id(),
            start.elapsed().as_micros()
        );
        let ranks = self.send("settings")?;
        let settings = group::agreed(&ranks)?.to_owned();
        event(&format!("settings\t{settings}"));
        Ok(settings)
    }

    // TODO(proof #1217): no work follows a missing, stale or partial acknowledgement from any group member.
    fn exchange(&mut self, operation: &str) -> Result<Vec<(String, Vec<f32>)>, String> {
        if !self.cards.is_healthy() || self.pids.len() != self.cards.members.len() {
            return Err("incomplete worker group".into());
        }
        self.operation = self
            .operation
            .checked_add(1)
            .ok_or("worker sequence overflow")?;
        let cmd = WorkerCmd::Rapid(format!("{} {operation}", self.operation));
        for m in &mut self.cards.members {
            write_cmd(&mut m.sock, &cmd)
                .map_err(|e| format!("rank {} {operation}: {e}", m.spec.rank))?;
        }
        let mut all = Vec::new();
        for (i, m) in self.cards.members.iter_mut().enumerate() {
            let mut input = m.reader(None);
            match read_reply(&mut input).map_err(|e| format!("rank {i} {operation}: {e}"))? {
                WorkerReply::Rapid(data, scores) => {
                    let text = group::receipt(&data, i, self.pids[i], self.operation)?;
                    all.push((text.to_owned(), scores));
                }
                WorkerReply::Error(msg) => return Err(format!("rank {i} {operation}: {msg}")),
                _ => return Err(format!("unexpected reply to {operation} from rank {i}")),
            }
        }
        Ok(all)
    }

    pub(super) fn send(&mut self, operation: &str) -> Result<Vec<String>, String> {
        Ok(self
            .exchange(operation)?
            .into_iter()
            .map(|(text, _)| text)
            .collect())
    }

    /// Every score of the replay that just ended, from the last stage.
    pub(super) fn scores(&mut self) -> Result<Vec<f32>, String> {
        let mut all = self.exchange("scores")?;
        let (_, scores) = all.pop().ok_or("incomplete worker group")?;
        if all.iter().any(|(_, early)| !early.is_empty()) {
            return Err("scores from a stage without a readout".into());
        }
        Ok(scores)
    }

    pub(super) fn barrier(&mut self, operation: &str) -> Result<(), String> {
        if self.send(operation)?.iter().any(|r| r != "ok") {
            return Err(format!("group refused {operation}"));
        }
        Ok(())
    }

    pub(super) fn tile(&mut self, start: usize, tokens: &[i32]) -> Result<Output, String> {
        self.padded(start, tokens, tokens.len())
    }

    /// The first rows of a tile `width` rows wide. The rest of it is padding, as in the last
    /// tile of a prompt.
    fn padded(&mut self, start: usize, tokens: &[i32], width: usize) -> Result<Output, String> {
        self.seq += 1;
        let result = self.cards.run_tile(
            self.seq,
            tokens,
            TileArgs {
                lane: 0,
                start_pos: start as u64,
                active_rows: tokens.len() as u32,
                tile_rows: width as u32,
            },
        )?;
        Ok(Output {
            tokens: result.output_token.into_iter().collect(),
            compute: result.stage_compute_us,
        })
    }

    /// One decode step over `tokens` from `start`, as serving runs it. The scores stay on the card.
    fn step(&mut self, start: usize, tokens: &[i32]) -> Result<Output, String> {
        self.seq += 1;
        let (r, _) = self.cards.run_step_with_logits(
            self.seq,
            tokens,
            &[LaneStepSlice {
                lane: 0,
                row_offset: 0,
                row_count: tokens.len() as u32,
                start_pos: start as u64,
            }],
            false,
            false,
        )?;
        Ok(Output {
            tokens: r.output_tokens,
            compute: r.stage_compute_us,
        })
    }

    /// The replay as serving runs it. The scores stay on the card.
    pub(super) fn replay(&mut self, t: &Trial, s: &Session) -> Result<Output, String> {
        let tokens = &s.tokens[t.prefix..t.prefix + t.rows];
        if t.phase == Phase::Decode {
            return self.step(t.prefix, tokens);
        }
        if t.tile == tokens.len() {
            return self.tile(t.prefix, tokens);
        }
        self.pipeline(s, t, tokens)
    }

    // Use the same per-card command pump as the runtime. A slot returns
    // only once every stage has replied, even with overlapping borders.
    // TODO(proof #1217): a switch or snapshot cannot overtake a tile or its acknowledgement on any worker.
    fn pipeline(&mut self, s: &Session, t: &Trial, tokens: &[i32]) -> Result<Output, String> {
        use std::sync::mpsc;
        let tiles = tokens.len() / t.tile;
        let size = s.cards;
        let mut pending = group::Window::new(tiles, size, t.depth(size)?)?;
        let first = self.seq + 1;
        self.seq += tiles as u64;
        let mut out = Output {
            tokens: vec![],
            compute: vec![0.; size],
        };
        let cards = &self.cards;
        crate::threads::scope_result(|scope| {
            let (done, replies) = mpsc::channel();
            let mut inputs = Vec::with_capacity(size);
            for (rank, member) in cards.members.iter().enumerate() {
                let (tx, rx) = mpsc::channel::<usize>();
                inputs.push(tx);
                let report = done.clone();
                let sock = &member.sock;
                let peer = member.handle.peer();
                let live = &*cards.live;
                let rings = &cards.rings;
                scope.spawn(move || {
                    pump_card_peer(
                        sock,
                        peer,
                        (live, rank),
                        rx,
                        |&i| WorkerCmd::RunTile {
                            step_seq: first + i as u64,
                            input_tokens: if rank == 0 {
                                tokens[i * t.tile..(i + 1) * t.tile].to_vec()
                            } else {
                                Vec::new()
                            },
                            tile: TileArgs {
                                lane: 0,
                                start_pos: (t.prefix + i * t.tile) as u64,
                                active_rows: t.tile as u32,
                                tile_rows: t.tile as u32,
                            },
                            want_logits: false,
                        },
                        |reply, i| report.send(Ok((rank, i, reply))).is_ok(),
                        |err| {
                            for ring in rings {
                                ring.abort();
                            }
                            let _ = report.send(Err(format!("pipeline on rank {rank}: {err}")));
                        },
                    );
                });
            }
            drop(done);
            let mut run = || -> Result<(), String> {
                while !pending.done() {
                    while let Some(i) = pending.issue() {
                        s.available()?;
                        for tx in &inputs {
                            tx.send(i).map_err(|_| "prefill pump closed early")?;
                        }
                    }
                    let (rank, i, reply) =
                        crate::threads::recv(&replies).map_err(|_| "missing prefill reply")??;
                    pending.ack(i, rank)?;
                    let WorkerReply::TileDone {
                        step_seq,
                        compute_us,
                        output_token,
                        ..
                    } = reply
                    else {
                        return Err("expected a prefill tile receipt".into());
                    };
                    if step_seq != first + i as u64 || !compute_us.is_finite() || compute_us < 0. {
                        return Err("invalid prefill sequence or timing".into());
                    }
                    out.compute[rank] += compute_us;
                    if i + 1 == tiles && rank + 1 == size {
                        out.tokens = output_token.into_iter().collect();
                    }
                }
                Ok(())
            };
            let result = run();
            if result.is_err() {
                cards.abort_rings();
            }
            drop(inputs);
            result
        })?;
        Ok(out)
    }
}

#[derive(Default)]
pub(super) struct Evidence {
    pub(super) signature: String,
    pub(super) graphs: usize,
    pub(super) nodes: usize,
    pub(super) moved: usize,
    pub(super) binds: usize,
    pub(super) times: Vec<u64>,
}

#[derive(Default)]
pub(super) struct Trace {
    pub(super) stages: Vec<Evidence>,
    pub(super) targets: BTreeMap<String, (usize, String)>,
    pub(super) hits: BTreeSet<String>,
    pub(super) catalog: BTreeMap<String, (usize, String)>,
    pub(super) seen: BTreeMap<String, usize>,
}

fn size(raw: &str) -> Result<usize, String> {
    raw.parse().map_err(|_| "malformed stage counter".into())
}

impl Trace {
    pub(super) fn add(&mut self, lines: &mut std::str::Lines<'_>) -> Result<(), String> {
        let head: Vec<_> = lines
            .next()
            .ok_or("missing trace")?
            .split_whitespace()
            .collect();
        let [signature, g, n, m, b] = head.as_slice() else {
            return Err("incomplete trace".into());
        };
        self.stages.push(Evidence {
            signature: signature.to_string(),
            graphs: size(g)?,
            nodes: size(n)?,
            moved: size(m)?,
            binds: size(b)?,
            times: vec![],
        });
        for line in lines {
            let args: Vec<_> = line.split_whitespace().collect();
            match args.as_slice() {
                ["k", target, n, pin] => {
                    let entry = self
                        .targets
                        .entry(target.to_string())
                        .or_insert((0, pin.to_string()));
                    if entry.1 != *pin {
                        return Err("workers disagree on kernel pin".into());
                    }
                    entry.0 += size(n)?;
                }
                ["g", hash, n, shape] => {
                    let entry = self
                        .catalog
                        .entry(hash.to_string())
                        .or_insert((0, shape.to_string()));
                    if entry.1 != *shape {
                        return Err("workers disagree on graph".into());
                    }
                    entry.0 += size(n)?;
                }
                ["o", hash] => {
                    self.hits.insert(hash.to_string());
                }
                ["t", file, n] => *self.seen.entry(file.to_string()).or_default() += size(n)?,
                _ => return Err("bad trace record".into()),
            }
        }
        Ok(())
    }

    pub(super) fn save(&self, dir: &Path, n: usize) -> Result<(), String> {
        let write = || -> std::io::Result<()> {
            let mut f = std::fs::File::create(dir.join(format!("graphs-{n:03}.tsv")))?;
            for (hash, (count, shape)) in &self.catalog {
                writeln!(f, "{hash}\t{count}\t{shape}")?;
            }
            let mut f = std::fs::File::create(dir.join(format!("kernels-{n:03}.tsv")))?;
            let known = program::pins();
            for (name, count) in &self.seen {
                if let Some(pin) = known.get(name.as_str()) {
                    writeln!(f, "{name}\t{count}\t{}", hex(pin))?;
                }
            }
            Ok(())
        };
        write().map_err(|e| e.to_string())
    }

    pub(super) fn signature(&self) -> String {
        let bytes: Vec<u8> = self
            .stages
            .iter()
            .flat_map(|s| s.signature.bytes())
            .collect();
        hex(&g2cf_proto::crypto::sha384(&bytes))
    }

    fn report(&self, n: usize, id: &str, b: &Cluster) -> [usize; 4] {
        let mut totals = [0; 4];
        for (i, r) in self.stages.iter().enumerate() {
            let times = r
                .times
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let times = if times.is_empty() { "-" } else { &times };
            println!(
                "RAPID\tworker\t{n}\t{id}\t{i}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{times}",
                b.pids[i], b.operation, r.signature, r.graphs, r.nodes, r.moved, r.binds
            );
            for (total, part) in totals.iter_mut().zip([r.graphs, r.nodes, r.moved, r.binds]) {
                *total += part;
            }
        }
        totals
    }
}

struct Round {
    n: usize,
    samples: usize,
    expected: Option<(Vec<i32>, Vec<u32>)>,
    signatures: BTreeMap<String, String>,
}

impl Round {
    fn arm(&mut self, s: &Session, b: &mut Cluster, t: &Trial, index: usize) -> Result<(), String> {
        s.available()?;
        let n = self.n;
        let id = &t.id;
        let control = index == 0;
        // The first bind also collects the graph catalog. Establish the
        // reference on that pass and rebind a plain control before scoring.
        let prime = control && self.expected.is_none();
        let samples = match (prime, n) {
            (true, 1) => 9, // At most three short groups as the workers settle after upload.
            (true, _) => 1,
            _ => self.samples,
        };
        let setup = Instant::now();
        b.barrier(&format!("select {index} {id}"))?;
        let mut trace = Trace::default();
        let mut timings = Vec::new();
        let mut readouts = Vec::new();
        let mut status = String::from("ok");
        let mut warm = 0;
        let mut signature = String::new();
        for i in 0..=samples {
            s.available()?;
            b.barrier("restore")?;
            let begun = Instant::now();
            let out = b.replay(t, s)?;
            let ns = begun.elapsed().as_nanos();
            if i == 0 {
                warm = setup.elapsed().as_micros();
            }
            // The step as served has ended. Only the exactness check needs every score.
            let begun = Instant::now();
            let scores = b.scores()?;
            let fetch = begun.elapsed().as_nanos();
            for (rank, reply) in b.send("inspect")?.iter().enumerate() {
                let mut lines = reply.lines();
                let result = lines.next().ok_or("missing stage verdict")?;
                if result != "ok" {
                    status = format!("{result}-rank-{rank}");
                }
                if i == 0 {
                    trace.add(&mut lines)?;
                } else {
                    let us = out.compute.get(rank).ok_or("missing compute duration")?;
                    if !us.is_finite() || *us < 0. {
                        return Err("invalid stage duration".into());
                    }
                    trace.stages[rank].times.push((us * 1e3).round() as u64);
                }
            }
            if i == 0 {
                signature = trace.signature();
                if prime {
                    trace.save(&s.root, n)?;
                }
                if status == "ok" {
                    if trace.hits.len() != s.pool.coverage(t, None) {
                        status = "unused-graph".into();
                    } else if t
                        .kernels
                        .iter()
                        .any(|k| !trace.targets.contains_key(&k.file))
                    {
                        status = "unused-kernel".into();
                    } else if trace.stages.iter().any(|x| x.graphs == 0 && x.binds == 0) {
                        status = "no-program".into();
                    } else if let Some(previous) = self.signatures.get(&signature) {
                        if !control {
                            status = format!("duplicate-{previous}");
                        }
                    } else if control && self.expected.is_some() {
                        return Err("control program changed after candidate".into());
                    }
                }
            } else {
                timings.push(ns);
                readouts.push(fetch);
            }
            let count = if t.phase == Phase::Decode { t.rows } else { 1 };
            if out.tokens.len() != count || scores.len() != b.vocab * count {
                return Err(format!(
                    "incomplete last-stage output: got {} tokens and {} logits",
                    out.tokens.len(),
                    scores.len()
                ));
            }
            if let Some(wrong) = group::verdict(&out.tokens, &scores, self.expected.as_ref()) {
                status = wrong.into();
            }
            if prime && self.expected.is_none() {
                let bits = scores.into_iter().map(f32::to_bits).collect();
                self.expected = Some((out.tokens, bits));
            }
            if status != "ok" || (prime && i % 3 == 0 && plan::steady(&timings)) {
                break;
            }
        }
        let timings = group::durations(&timings);
        if prime {
            if status != "ok" {
                return Err(format!(
                    "warm-up control failed ({status}). Discard this run"
                ));
            }
            println!(
                "RAPID\twarmup\t{n}\t{}\t{signature}\t{timings}",
                setup.elapsed().as_micros()
            );
            self.signatures.insert(signature, id.clone());
            return Ok(());
        }
        let [graphs, nodes, moved, binds] = trace.report(n, id, b);
        if let Some(hash) = &t.orders {
            println!(
                "RAPID\torder\t{n}\t{id}\t{}\t{}\t{hash}",
                trace.hits.len(),
                s.pool.coverage(t, None)
            );
        }
        for (file, (count, pin)) in &trace.targets {
            println!("RAPID\tkernel\t{n}\t{id}\t{file}\t{count}\t{pin}");
        }
        println!("RAPID\treadout\t{n}\t{id}\t{}", group::durations(&readouts));
        println!("RAPID\tarm\t{n}\t{id}\t{status}\t{warm}\t{graphs}\t{nodes}\t{moved}\t{binds}\t{}\t{signature}",timings);
        if control && status != "ok" {
            return Err(format!(
                "control failed ({status}). Discard the entire round"
            ));
        }
        if status == "ok" {
            self.signatures.insert(signature, t.id.clone());
        }
        Ok(())
    }
}

/// The worker group as a token replay sees it: one lane, read in the engine's tiles and
/// extended by decode steps.
struct Lane<'a> {
    s: &'a Session,
    b: &'a mut Cluster,
    /// Rows of the tiles the engine reads a prompt of this length in.
    width: usize,
    last: Vec<i32>,
    compute: Vec<f64>,
    label: String,
    /// The first worker whose committed state differs from the control's where a stretch ends.
    state: Option<String>,
}

impl Lane<'_> {
    fn keep(&mut self, out: Output) -> Result<(), String> {
        if out.compute.len() != self.compute.len() {
            return Err("missing compute duration".into());
        }
        for (sum, us) in self.compute.iter_mut().zip(&out.compute) {
            if !us.is_finite() || *us < 0. {
                return Err("invalid stage duration".into());
            }
            *sum += us;
        }
        self.last = out.tokens;
        Ok(())
    }
}

impl group::Stream for Lane<'_> {
    fn turn(&mut self, block: usize, _pos: usize, _total: usize) -> Result<(), String> {
        // The queue may want the cards for a short job between two parts of a long replay.
        if group::queue_turn(block) {
            self.s.gate("end")?;
            self.s.available()?;
            self.s.gate("begin")
        } else {
            self.s.available()
        }
    }
    fn start(&mut self) -> Result<(), String> {
        self.b.barrier("restore")
    }
    fn read(&mut self, ids: &[i32], pos: usize) -> Result<(), String> {
        for (i, rows) in ids.chunks(self.width).enumerate() {
            let out = self.b.padded(pos + i * self.width, rows, self.width)?;
            self.keep(out)?;
        }
        Ok(())
    }
    fn step(&mut self, token: i32, pos: usize) -> Result<(), String> {
        let out = self.b.step(pos, &[token])?;
        self.keep(out)
    }
    // The last stage names one token for a tile: its choice after the last row read.
    fn pick(&mut self) -> Result<i32, String> {
        match std::mem::take(&mut self.last).as_slice() {
            [token] => Ok(*token),
            other => Err(format!(
                "incomplete last-stage output: {} tokens for one row",
                other.len()
            )),
        }
    }
    fn scores(&mut self) -> Result<Vec<f32>, String> {
        let scores = self.b.scores()?;
        if scores.len() != self.b.vocab {
            return Err(format!(
                "incomplete last-stage output: {} logits for one row",
                scores.len()
            ));
        }
        Ok(scores)
    }
    fn mark(&mut self, slot: usize, pos: usize) -> Result<(), String> {
        self.b.barrier(&format!("mark {slot} {pos}"))
    }
    fn rewind(&mut self, slot: usize, pos: usize) -> Result<(), String> {
        self.b.barrier(&format!("rewind {slot} {pos}"))
    }
    fn ended(&mut self, _pos: usize) -> Result<(), String> {
        for (rank, verdict) in self.b.send("ended")?.iter().enumerate() {
            if verdict != "ok" && self.state.is_none() {
                self.state = Some(format!("{verdict}-rank-{rank}"));
            }
        }
        Ok(())
    }
    fn reached(&mut self, done: usize, all: usize) {
        event(&format!("progress\t{}\t{done}\t{all}", self.label));
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Record,
    /// With windows: the control replays them once the way a candidate does, deepest first.
    /// It shows what a candidate that changes nothing shows there.
    Twin,
    Candidate,
    Anchor,
}

/// The replays of one round: the control's record and what every later replay is held against.
struct Walks {
    n: usize,
    record: Option<group::Walk>,
    /// The programs of the control's replay and of its short repeats.
    control: Option<String>,
    anchor: Option<String>,
    /// The programs of the control's own pass through the windows, and the graphs it met there.
    twin: Option<String>,
    inside: Option<BTreeSet<String>>,
    signatures: BTreeMap<String, String>,
}

impl Walks {
    // One replay of the stream: by the control as the record, by a candidate, or by the control
    // again after a candidate.
    fn arm(
        &mut self,
        s: &Session,
        b: &mut Cluster,
        t: &Trial,
        index: usize,
        part: Part,
    ) -> Result<(), String> {
        s.available()?;
        let (n, id) = (self.n, &t.id);
        let replay = t.replay.ok_or("not a replay")?;
        let blocks = t.rows / plan::BLOCK_ROWS;
        let control = part != Part::Candidate;
        let width = s.tiles.rows_per_tile(t.rows, 0) as usize;
        if width == 0 || !plan::BLOCK_ROWS.is_multiple_of(width) {
            return Err(format!(
                "the engine reads this prompt in tiles of {width} rows, which a replay cannot follow"
            ));
        }
        // With windows the control keeps the lane at the start of each while it fills the
        // context. A candidate replays them deepest first, so each still finds the control's
        // rows in front of it. The control then repeats them from the first, which also puts
        // its own rows back.
        let windows = if replay.window == 0 {
            Vec::new()
        } else {
            replay.windows(blocks)
        };
        let spans = match part {
            Part::Record => vec![(0, blocks)],
            Part::Candidate | Part::Twin => replay.windows(blocks).into_iter().rev().collect(),
            Part::Anchor => replay.repeats(blocks),
        };
        // The control's fill shows its state wherever a later repeat of it ends.
        let ends: Vec<usize> = match part {
            Part::Record => replay.repeats(blocks).iter().map(|s| s.1).collect(),
            _ => Vec::new(),
        };
        let route = group::Route {
            spans: &spans,
            windows: &windows,
            keep: part == Part::Record && !windows.is_empty(),
            ends: &ends,
        };
        let setup = Instant::now();
        b.barrier(&format!("select {index} {id}"))?;
        let warm = setup.elapsed().as_micros();
        let mut lane = Lane {
            s,
            width,
            last: vec![],
            compute: vec![0.; s.cards],
            label: format!("{n}\t{id}"),
            state: None,
            b: &mut *b,
        };
        let w = group::walk(&mut lane, &s.tokens, replay, route, self.record.as_ref())?;
        let (compute, state) = (lane.compute, lane.state);
        let mut trace = Trace::default();
        let mut status = state.unwrap_or_else(|| "ok".into());
        for (rank, reply) in b.send("inspect")?.iter().enumerate() {
            let mut lines = reply.lines();
            let result = lines.next().ok_or("missing stage verdict")?;
            if result != "ok" && status == "ok" {
                status = format!("{result}-rank-{rank}");
            }
            trace.add(&mut lines)?;
            let us = compute.get(rank).ok_or("missing compute duration")?;
            trace.stages[rank].times.push((us * 1e3).round() as u64);
        }
        let signature = trace.signature();
        let (mut wrong, mut first) = (0, None);
        if !w.finite {
            status = "nonfinite".into();
        } else if let Some(record) = &self.record {
            // A wrong token says more than the state it leaves behind.
            let (verdict, count, at) = group::against(record, &w, replay)?;
            if verdict != "ok" {
                status = verdict.into();
            }
            (wrong, first) = (count, at);
        }
        if part == Part::Record {
            if status != "ok" {
                return Err(format!("control replay failed ({status}). Discard this run"));
            }
            trace.save(&s.root, n)?;
            std::fs::write(
                s.root.join(format!("replay-{n:03}.record")),
                group::record_bytes(&w, replay),
            )
            .map_err(|e| e.to_string())?;
            self.signatures.insert(signature.clone(), id.clone());
        }
        let aimed = s.pool.coverage(t, self.inside.as_ref());
        if control {
            let known = match part {
                Part::Record => &mut self.control,
                Part::Twin => &mut self.twin,
                _ => &mut self.anchor,
            };
            if status != "ok" || known.as_ref().is_some_and(|old| *old != signature) {
                return Err("control changed after replay".into());
            }
            *known = Some(signature.clone());
            if part == Part::Twin {
                // A candidate with these programs is the control: the whole fill issues its
                // programs in another order, so its signature cannot tell.
                self.signatures.insert(signature.clone(), id.clone());
                self.inside = Some(trace.catalog.keys().cloned().collect());
            }
        } else if status == "ok" {
            if trace.hits.len() != aimed || (t.orders.is_some() && aimed == 0) {
                status = "unused-graph".into();
            } else if t
                .kernels
                .iter()
                .any(|k| !trace.targets.contains_key(&k.file))
            {
                status = "unused-kernel".into();
            } else if trace.stages.iter().any(|x| x.graphs == 0 && x.binds == 0) {
                status = "no-program".into();
            } else if let Some(previous) = self.signatures.get(&signature) {
                status = format!("duplicate-{previous}");
            } else {
                self.signatures.insert(signature.clone(), id.clone());
            }
        }
        let [graphs, nodes, moved, binds] = trace.report(n, id, b);
        if let Some(hash) = &t.orders {
            // An order for no graph of the windows is shown against all it names.
            let total = if aimed == 0 { s.pool.coverage(t, None) } else { aimed };
            println!(
                "RAPID\torder\t{n}\t{id}\t{}\t{total}\t{hash}",
                trace.hits.len()
            );
        }
        for (file, (count, pin)) in &trace.targets {
            println!("RAPID\tkernel\t{n}\t{id}\t{file}\t{count}\t{pin}");
        }
        let digest = |data: &[u8]| hex(&g2cf_proto::crypto::sha384(data));
        let found = (wrong, first);
        for line in group::walk_lines((n, id), replay, &w, self.record.as_ref(), found, digest) {
            println!("RAPID\t{line}");
        }
        println!(
            "RAPID\tarm\t{n}\t{id}\t{status}\t{warm}\t{graphs}\t{nodes}\t{moved}\t{binds}\t{}\t{signature}",
            (w.wide_ns + w.step_ns).max(1)
        );
        if part == Part::Record {
            self.record = Some(w);
        }
        Ok(())
    }
}

/// One replay round. The control replays the whole stream first. Each candidate then replays
/// it, or with windows the blocks around every depth of the ladder, and the control repeats
/// its own after it. With windows the control also replays them once before the first
/// candidate, in a candidate's order.
// TODO(proof #1217): no candidate replays before the control's own replay has shown that all of them fit the lease.
fn stream(s: &mut Session, b: &mut Cluster, n: usize, batch: &Batch) -> Result<bool, String> {
    let begun = Instant::now();
    let Batch {
        control, trials, ..
    } = batch;
    let replay = control.replay.ok_or("not a replay")?;
    let blocks = control.rows / plan::BLOCK_ROWS;
    println!(
        "RAPID\tround\t{n}\tReplay{:?}\t0\t{}\t{}\t{}\t1",
        control.phase,
        control.rows,
        trials.len(),
        batch.plan
    );
    let (own, again) = (replay.windows(blocks), replay.repeats(blocks));
    println!(
        "RAPID\twalk\t{n}\t{blocks}\t{}\t{}\t{}\t{}\t{}",
        plan::BLOCK_ROWS,
        replay.generate,
        replay.window,
        group::stretches(&own),
        group::stretches(&again)
    );
    let mut r = Walks {
        n,
        record: None,
        control: None,
        anchor: None,
        twin: None,
        inside: None,
        signatures: BTreeMap::new(),
    };
    let arm = s.attempt(|s| {
        b.barrier(&format!("round {n} {} -", batch.plan))?;
        b.barrier("save")?;
        let arm = Instant::now();
        r.arm(s, b, control, 0, Part::Record)?;
        let record = r.record.as_ref().ok_or("missing control record")?;
        s.references
            .check(n, control, &record.picks, &group::mark_bits(record))?;
        Ok(arm.elapsed().as_micros())
    })?;
    let left = group::seconds_left(s.deadline, now());
    let each = own.iter().chain(&again).map(|s| s.1 - s.0).sum();
    if let Err((need, left)) = plan::replay_fits(arm, blocks, each, replay.window != 0, trials.len(), left) {
        println!("RAPID\tskipped\t{n}\t{need}\t{left}");
        return Ok(false);
    }
    if replay.window != 0 {
        s.attempt(|s| r.arm(s, b, control, 0, Part::Twin))?;
    }
    for (i, t) in trials.iter().enumerate() {
        s.attempt(|s| {
            r.arm(s, b, t, i + 1, Part::Candidate)?;
            r.arm(s, b, control, 0, Part::Anchor)
        })?;
    }
    println!("RAPID\tcomplete\t{n}\t{}", begun.elapsed().as_micros());
    Ok(true)
}

/// Measure one round. False means its candidates do not fit the lease, so none was measured.
// TODO(proof #1217): no candidate starts before the round's own control has shown that the whole round fits.
pub(super) fn round(
    s: &mut Session,
    b: &mut Cluster,
    n: usize,
    batch: &Batch,
) -> Result<bool, String> {
    if batch.control.replay.is_some() {
        return stream(s, b, n, batch);
    }
    let begun = Instant::now();
    let Batch {
        control, trials, ..
    } = batch;
    println!(
        "RAPID\tround\t{n}\t{:?}\t{}\t{}\t{}\t{}\t{}",
        control.phase,
        control.prefix,
        control.rows,
        trials.len(),
        batch.plan,
        batch.samples
    );
    if let Some(pin) = &batch.baseline {
        println!("RAPID\tcontrol\t{n}\t{pin}");
    }
    let (mut r, arm) = s.attempt(|s| {
        let base = batch.baseline.as_deref().unwrap_or("-");
        b.barrier(&format!("round {n} {} {base}", batch.plan))?;
        for (i, block) in s.tokens[..control.prefix].chunks(MAX_ROWS).enumerate() {
            s.available()?;
            b.tile(i * MAX_ROWS, block)?;
        }
        b.barrier("save")?;
        let mut r = Round {
            n,
            samples: batch.samples,
            expected: None,
            signatures: BTreeMap::new(),
        };
        r.arm(s, b, control, 0)?; // unscored warm-up and capture
        let (tokens, bits) = r.expected.as_ref().ok_or("missing control reference")?;
        s.references.check(n, control, tokens, bits)?;
        let arm = Instant::now();
        r.arm(s, b, control, 0)?;
        Ok((r, arm.elapsed().as_micros()))
    })?;
    let left = group::seconds_left(s.deadline, now());
    if let Err((need, left)) = plan::round_fits(arm, trials.len(), left) {
        println!("RAPID\tskipped\t{n}\t{need}\t{left}");
        return Ok(false);
    }
    for (i, t) in trials.iter().enumerate() {
        s.attempt(|s| {
            r.arm(s, b, t, i + 1)?;
            r.arm(s, b, control, 0)
        })?;
    }
    println!("RAPID\tcomplete\t{n}\t{}", begun.elapsed().as_micros());
    Ok(true)
}
