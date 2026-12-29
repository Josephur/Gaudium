//! A prompt read by four cards at once gives what it gives read tile by tile, also when the cards
//! prepare their programs ahead.
//!
//! Each stage keeps a running hash per lane over every row it reads and hands the hash on. A tile
//! that is lost, doubled, out of order, mixed with another lane or read from the wrong border slot
//! changes every later row on every later card, and with them the tokens.

use super::scheduler::{serve_pipelined_k0, SchedulerConfig};
use crate::engine::direct_close::Teardown;
use crate::engine::multi_card::describe::{LaneStepSlice, TileArgs};
use crate::engine::multi_card::pci::parse_pci_list;
use crate::engine::multi_card::program_cache::ctx_bucket_for;
use crate::engine::multi_card::transport::{
    CardMemoryIo, CardRank, CardSpan, HostMemoryTransport, TransportKind, HBM_BASE, HBM_GUARD_BYTES,
};
use crate::engine::multi_card::worker::{
    build_chain_rings, read_open_spec, serve_card_worker, CardCluster, CardStageBackend, WorkerCmd,
    WorkerHandle, WorkerOpenSpec,
};
use crate::engine::{GenParams, LaneJob, LaneOut};
use std::collections::BTreeSet;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

const CARDS: usize = 4;
const ROW: usize = 64;
const TILE: u32 = 16;
const CTX: u32 = 4_096;
const LANES: usize = 2;

/// A program of the mock: whether it reads a tile, its rows and its context bucket.
type Program = (bool, u32, u32);

/// What all cards of one cluster did.
#[derive(Default)]
struct Seen {
    /// Every tile of every card as it left the card: (card, lane, position, hash of its rows).
    tiles: BTreeSet<(usize, usize, u64, u64)>,
    /// Programs prepared while the card waited, and on first use.
    ahead: BTreeSet<(usize, Program)>,
    on_use: BTreeSet<(usize, Program)>,
}

#[derive(Default)]
struct Shared {
    seen: Mutex<Seen>,
    changed: Condvar,
}

impl Shared {
    /// Blocks until the cards behind the first have prepared `program`. That proves they do it
    /// while the first card still works, without a look at the clock.
    fn wait_for_the_others(&self, program: Program) -> Result<(), String> {
        let missing = |s: &mut Seen| (1..CARDS).any(|c| !s.ahead.contains(&(c, program)));
        let (_seen, late) = self
            .changed
            .wait_timeout_while(self.seen.lock().unwrap(), Duration::from_secs(20), missing)
            .unwrap();
        if late.timed_out() {
            return Err(format!("no other card prepared {program:?} while the first one worked"));
        }
        Ok(())
    }
}

struct Border {
    rx: Arc<Mutex<Vec<u8>>>,
    tx: Arc<Mutex<Vec<u8>>>,
}

impl CardMemoryIo for Border {
    fn read_from_card(&mut self, src: CardSpan, dst: &mut [u8]) -> Result<(), String> {
        let at = src.offset as usize;
        dst.copy_from_slice(&self.tx.lock().unwrap()[at..at + src.bytes as usize]);
        Ok(())
    }
    fn write_to_card(&mut self, dst: CardSpan, src: &[u8]) -> Result<(), String> {
        let at = dst.offset as usize;
        self.rx.lock().unwrap()[at..at + dst.bytes as usize].copy_from_slice(src);
        Ok(())
    }
}

struct HashStage {
    rank: usize,
    border: Border,
    /// The hash of each lane over all rows read so far, and how many those are.
    lanes: [(u64, u64); LANES],
    programs: BTreeSet<Program>,
    prepares: bool,
    /// Programs on whose first use this card waits for the others to have prepared theirs.
    gates: Vec<Program>,
    shared: Arc<Shared>,
}

fn mix(state: u64, word: u64) -> u64 {
    (state ^ word).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ word
}

impl HashStage {
    fn program(tile: bool, start: u64, rows: u32) -> Program {
        (tile, rows, ctx_bucket_for(start + u64::from(rows), CTX).unwrap())
    }

    /// Tiles use the first half of each border, steps the second.
    fn at(tile: bool) -> usize {
        if tile { 0 } else { ROW * TILE as usize }
    }

    fn span(tile: bool, rows: u32, out: u64) -> Result<CardSpan, String> {
        let at = Self::at(tile) as u64;
        let base = HBM_BASE + HBM_GUARD_BYTES + (out << 20) + 4_096;
        CardSpan::checked_hbm(base + at, out as u32, at, u64::from(rows) * ROW as u64)
    }

    fn run(&mut self, tile: bool, lane: usize, start: u64, rows: u32, toks: &[i32]) -> Result<Vec<i32>, String> {
        let program = Self::program(tile, start, rows);
        if self.gates.contains(&program) && !self.programs.contains(&program) {
            self.shared.wait_for_the_others(program)?;
        }
        if self.programs.insert(program) {
            self.shared.seen.lock().unwrap().on_use.insert((self.rank, program));
        }
        let (mut state, pos) = self.lanes[lane];
        if pos != start {
            return Err(format!("card {} lane {lane} is at {pos}, not {start}", self.rank));
        }
        let (mut out, mut whole) = (Vec::new(), 0u64);
        for r in 0..rows as usize {
            let at = Self::at(tile) + r * ROW;
            let word = if self.rank == 0 {
                toks[r] as u64
            } else {
                u64::from_le_bytes(self.border.rx.lock().unwrap()[at..at + 8].try_into().unwrap())
            };
            state = mix(state, word.wrapping_add(self.rank as u64));
            whole = mix(whole, state);
            self.border.tx.lock().unwrap()[at..at + 8].copy_from_slice(&state.to_le_bytes());
            out.push((state >> 7) as i32 & 0x7fff);
        }
        self.lanes[lane] = (state, start + u64::from(rows));
        if tile {
            self.shared.seen.lock().unwrap().tiles.insert((self.rank, lane, start, whole));
        }
        Ok(if self.rank + 1 == CARDS { out } else { Vec::new() })
    }
}

impl CardStageBackend for HashStage {
    fn hbm_used_bytes(&self) -> u64 {
        1 << 30
    }
    fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
        Self::span(true, rows, 0)
    }
    fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
        Self::span(true, rows, 1)
    }
    fn step_rx_span(&self, rows: u32) -> Result<CardSpan, String> {
        Self::span(false, rows, 0)
    }
    fn step_tx_span(&self, rows: u32) -> Result<CardSpan, String> {
        Self::span(false, rows, 1)
    }
    fn exec_step(&mut self, toks: &[i32], slices: &[LaneStepSlice], _: bool) -> Result<Vec<i32>, String> {
        let [s] = slices else { return Err("one lane a step".into()) };
        self.run(false, s.lane, s.start_pos, s.row_count, toks)
    }
    fn exec_tile(&mut self, toks: &[i32], t: TileArgs) -> Result<Option<i32>, String> {
        Ok(self.run(true, t.lane, t.start_pos, t.active_rows, toks)?.last().copied())
    }
    fn prepare_ahead(&mut self, cmd: &WorkerCmd) -> Result<(), String> {
        if !self.prepares {
            return Ok(());
        }
        let (program, lane, start) = match cmd {
            WorkerCmd::RunTile { tile: t, .. } => (Self::program(true, t.start_pos, t.active_rows), t.lane, t.start_pos),
            WorkerCmd::RunStep { slices, .. } => {
                let s = slices[0];
                (Self::program(false, s.start_pos, s.row_count), s.lane, s.start_pos)
            }
            _ => return Ok(()),
        };
        assert_eq!(self.lanes[lane].1, start, "an earlier command of the lane is still open");
        if self.programs.insert(program) {
            self.shared.seen.lock().unwrap().ahead.insert((self.rank, program));
            self.shared.changed.notify_all();
        }
        Ok(())
    }
    fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
        self.lanes[lane] = (0, 0);
        Ok(())
    }
    fn rollback_lane(&mut self, _: usize, _: u64) -> Result<(), String> {
        Err("nothing here is taken back".into())
    }
    fn drain_and_close(&mut self) -> Result<(), String> {
        Ok(())
    }
}

/// Runs `prompts`, each with a reply of twelve tokens, on four cards with `in_flight` tiles at a
/// time. Returns the replies and what the cards did.
fn run(prompts: &[Vec<i32>], in_flight: usize, prepares: bool, gates: &[Program]) -> (Vec<Vec<i32>>, Seen) {
    let shared = Arc::new(Shared::default());
    let slot = ROW * TILE as usize;
    let (mut rings, tiles) = build_chain_rings(CARDS, 2, slot).unwrap();
    let (step_rings, steps) = build_chain_rings(CARDS, 2, slot).unwrap();
    rings.extend(step_rings);
    let pcis = parse_pci_list("43:00.0,44:00.0,19:00.0,1a:00.0").unwrap();
    let mut launched = Vec::new();
    for (rank, (((tx, rx), (step_tx, step_rx)), pci)) in tiles.into_iter().zip(steps).zip(pcis).enumerate() {
        let (parent, mut child) = UnixStream::pair().unwrap();
        let spec = WorkerOpenSpec {
            rank,
            world_size: CARDS,
            pci,
            accel_index: rank as u32,
            module_id: None,
            block_start: rank,
            block_end: rank + 1,
            has_embedding: rank == 0,
            has_vision: false,
            has_final_head: rank + 1 == CARDS,
            has_drafter: false,
            max_ctx: u64::from(CTX),
            lanes: LANES,
            max_step_rows: 4,
            tile_rows: TILE,
            border_token_bytes: ROW as u64,
            planned_hbm_bytes: 1 << 30,
            transport_kind: TransportKind::HostMemory,
            allow_network_firmware: false,
            ring_slots: 2,
            max_slot_bytes: slot,
            kv_format_tag: 0,
            indexer_format_tag: 0,
            vision_max_patches: 0,
            model_dir: PathBuf::from("/model"),
            kernels_dir: PathBuf::from("/kernels"),
        };
        let shared = Arc::clone(&shared);
        let gates = if rank == 0 { gates.to_vec() } else { Vec::new() };
        let worker = std::thread::spawn(move || {
            let open = read_open_spec(&mut child).map_err(|e| e.to_string())?;
            let new = || Arc::new(Mutex::new(vec![0u8; 2 * slot]));
            let (rx_buf, tx_buf) = (new(), new());
            let io = Border { rx: Arc::clone(&rx_buf), tx: Arc::clone(&tx_buf) };
            let stage = HashStage {
                rank,
                border: Border { rx: rx_buf, tx: tx_buf },
                lanes: [(0, 0); LANES],
                programs: BTreeSet::new(),
                prepares,
                gates,
                shared,
            };
            let hops = HostMemoryTransport::new(CardRank(rank), CARDS, Duration::from_secs(30), io, tx, rx)
                .with_step_rings(step_tx, step_rx);
            serve_card_worker(&mut child, &open, "hash", stage, hops)
        });
        launched.push((spec, parent, WorkerHandle::Thread(Some(worker))));
    }
    let mut cluster =
        CardCluster::start_with(launched, rings, Teardown::default(), Duration::from_secs(30)).unwrap();

    let mut cfg = SchedulerConfig::for_cluster(LANES, u64::from(CTX), TILE, CARDS);
    cfg.max_in_flight = in_flight;
    let replies: Vec<_> = prompts.iter().map(|_| Arc::new(Mutex::new(Vec::new()))).collect();
    let jobs = prompts
        .iter()
        .zip(&replies)
        .zip(0u64..)
        .map(|((prompt, reply), id)| {
            let reply = Arc::clone(reply);
            LaneJob {
                id,
                prompt: prompt.clone(),
                params: GenParams { max_new: 12, stop_on_eos: false, ..GenParams::default() },
                images: None,
                audio: None,
                cancel: Arc::new(AtomicBool::new(false)),
                out: Box::new(move |ev| match ev {
                    LaneOut::Token(t) => reply.lock().unwrap().push(t),
                    LaneOut::Done(d) => d.report.map(drop).unwrap_or_else(|e| panic!("request {id}: {e}")),
                    _ => {}
                }),
            }
        })
        .collect();
    let stats = serve_pipelined_k0(&mut cluster, cfg, jobs).unwrap();
    assert!(in_flight > 1 || prompts.len() > 1 || stats.peak_pipeline_depth == 1);
    cluster.close_all().unwrap();
    let replies = replies.iter().map(|r| r.lock().unwrap().clone()).collect();
    let seen = std::mem::take(&mut *shared.seen.lock().unwrap());
    (replies, seen)
}

/// 37 tiles and a rest, across the bucket of 512 tokens.
fn long_prompt() -> Vec<i32> {
    (0..599).map(|i| (i * 7919 + 13) % 30_011).collect()
}

#[test]
fn pipelined_tiles_equal_serial_tiles_on_every_card() {
    let prompt = [long_prompt()];
    let (serial, one) = run(&prompt, 1, false, &[]);
    assert_eq!(serial[0].len(), 12);
    assert_eq!(one.tiles.len(), CARDS * 38);
    for (in_flight, prepares) in [(4, false), (1, true), (4, true)] {
        let (replies, seen) = run(&prompt, in_flight, prepares, &[]);
        assert_eq!(replies, serial, "{in_flight} tiles at a time, prepares={prepares}");
        assert_eq!(seen.tiles, one.tiles, "{in_flight} tiles at a time, prepares={prepares}");
        assert!(prepares || seen.ahead.is_empty());
        // the same programs in the end, whoever prepared them
        let all = |s: &Seen| s.ahead.union(&s.on_use).copied().collect::<BTreeSet<_>>();
        assert_eq!(all(&seen), all(&one));
        assert!(seen.ahead.is_disjoint(&seen.on_use), "nothing is prepared twice");
    }
}

/// The first card stands still at the first tile and the first step beyond 512 tokens until every
/// other card has the program. Prepared on first use, they would wait for each other forever.
#[test]
fn later_cards_prepare_a_longer_bucket_while_the_first_one_works() {
    let prompt = [long_prompt()];
    let tile = HashStage::program(true, 512, TILE);
    let step = HashStage::program(false, 599, 1);
    assert_eq!((tile, step), ((true, 16, 2_048), (false, 1, 2_048)));
    let (serial, one) = run(&prompt, 1, false, &[]);
    let (replies, seen) = run(&prompt, CARDS, true, &[tile, step]);
    assert_eq!(replies, serial);
    assert_eq!(seen.tiles, one.tiles);
    for program in [tile, step] {
        for card in 1..CARDS {
            assert!(!seen.on_use.contains(&(card, program)), "card {card} prepared {program:?} late");
        }
    }
}

#[test]
fn a_reply_beside_a_long_prompt_stays_exact_with_programs_prepared_ahead() {
    let short: Vec<i32> = vec![10, 20, 30, 40, 50];
    let alone = [run(&[long_prompt()], 1, false, &[]).0, run(&[short.clone()], 1, false, &[]).0].concat();
    for prepares in [false, true] {
        let (replies, _) = run(&[long_prompt(), short.clone()], CARDS, prepares, &[]);
        assert_eq!(replies, alone, "prepares={prepares}");
    }
}
