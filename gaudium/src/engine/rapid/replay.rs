//! Coordinator for the native per-card workers. Selection, snapshots and
//! validation are barriers outside the timed pipeline calls.
use super::*;
use crate::engine::multi_card::worker::{pump_card, read_reply, write_cmd, WorkerCmd, WorkerReply};
use plan::Phase;

pub(super) struct Cluster {
    pub(super) cards: CardCluster,
    vocab: usize,
    pids: Vec<u32>,
    operation: u64,
    seq: u64,
}

struct Output {
    tokens: Vec<i32>,
    compute: Vec<f64>,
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

    // TODO(rusty-bends-overhaul): a joined run can start only after every expected opener confirms a matching rank, slice and allocation.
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

    // TODO(rusty-bends-overhaul): no work follows a missing, stale or partial acknowledgement from any group member.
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
            match read_reply(&mut m.sock).map_err(|e| format!("rank {i} {operation}: {e}"))? {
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

    fn send(&mut self, operation: &str) -> Result<Vec<String>, String> {
        Ok(self
            .exchange(operation)?
            .into_iter()
            .map(|(text, _)| text)
            .collect())
    }

    /// Every score of the replay that just ended, from the last stage.
    fn scores(&mut self) -> Result<Vec<f32>, String> {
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

    fn tile(&mut self, start: usize, tokens: &[i32]) -> Result<Output, String> {
        self.seq += 1;
        let rows = tokens.len() as u32;
        let result = self.cards.run_tile(
            self.seq,
            tokens,
            TileArgs {
                lane: 0,
                start_pos: start as u64,
                active_rows: rows,
                tile_rows: rows,
            },
        )?;
        Ok(Output {
            tokens: result.output_token.into_iter().collect(),
            compute: result.stage_compute_us,
        })
    }

    /// The replay as serving runs it. The scores stay on the card.
    fn replay(&mut self, t: &Trial, s: &Session) -> Result<Output, String> {
        let tokens = &s.tokens[t.prefix..t.prefix + t.rows];
        if t.phase == Phase::Decode {
            self.seq += 1;
            let (r, _) = self.cards.run_step_with_logits(
                self.seq,
                tokens,
                &[LaneStepSlice {
                    lane: 0,
                    row_offset: 0,
                    row_count: t.rows as u32,
                    start_pos: t.prefix as u64,
                }],
                false,
                false,
            )?;
            return Ok(Output {
                tokens: r.output_tokens,
                compute: r.stage_compute_us,
            });
        }
        if t.tile == tokens.len() {
            return self.tile(t.prefix, tokens);
        }
        self.pipeline(s, t, tokens)
    }

    // Use the same per-card command pump as the runtime. A slot returns
    // only once every stage has replied, even with overlapping borders.
    // TODO(rusty-bends-overhaul): a switch or snapshot cannot overtake a tile or its acknowledgement on any worker.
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
        std::thread::scope(|scope| {
            let (done, replies) = mpsc::channel();
            let mut inputs = Vec::with_capacity(size);
            for (rank, member) in cards.members.iter().enumerate() {
                let (tx, rx) = mpsc::channel::<usize>();
                inputs.push(tx);
                let report = done.clone();
                let sock = &member.sock;
                let live = &*cards.live;
                let rings = &cards.rings;
                scope.spawn(move || {
                    pump_card(
                        sock,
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
                        replies.recv().map_err(|_| "missing prefill reply")??;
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
struct Evidence {
    signature: String,
    graphs: usize,
    nodes: usize,
    moved: usize,
    binds: usize,
    times: Vec<u64>,
}

#[derive(Default)]
struct Trace {
    stages: Vec<Evidence>,
    targets: BTreeMap<String, (usize, String)>,
    hits: BTreeSet<String>,
    catalog: BTreeMap<String, (usize, String)>,
    seen: BTreeMap<String, usize>,
}

fn size(raw: &str) -> Result<usize, String> {
    raw.parse().map_err(|_| "malformed stage counter".into())
}

impl Trace {
    fn add(&mut self, lines: &mut std::str::Lines<'_>) -> Result<(), String> {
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

    fn save(&self, dir: &Path, n: usize) -> Result<(), String> {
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

    fn signature(&self) -> String {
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
                    if trace.hits.len() != s.pool.coverage(t) {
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
                s.pool.coverage(t)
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

/// Measure one round. False means its candidates do not fit the lease, so none was measured.
// TODO(rusty-bends-overhaul): no candidate starts before the round's own control has shown that the whole round fits.
pub(super) fn round(
    s: &mut Session,
    b: &mut Cluster,
    n: usize,
    batch: &Batch,
) -> Result<bool, String> {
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
