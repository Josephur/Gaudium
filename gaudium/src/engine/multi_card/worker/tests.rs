//! Tests of the cluster and its workers over real sockets, without a card.

use super::*;
use super::super::lane_spread::LaneSpread;
use super::super::pci::parse_pci_list;
use super::super::telemetry::CardLog;
use super::super::transport::{
    CardRank, CardSpan, HostMemoryTransport, ShmRingMapping, SingleCardTransport, HBM_BASE,
    HBM_GUARD_BYTES,
};
use crate::card_meter::Counted;
use crate::engine::direct_close::Teardown;
use std::collections::VecDeque;
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[cfg(target_os = "linux")]
fn limit_mock_send_buffer(socket: &UnixStream) {
    use std::os::fd::AsRawFd;

    unsafe extern "C" {
        fn setsockopt(fd: i32, level: i32, opt: i32, value: *const std::ffi::c_void, len: u32) -> i32;
    }
    const SOL_SOCKET: i32 = 1;
    const SO_SNDBUF: i32 = 7;
    // Room for the 4,134-byte frame, but not a socket allocation per token,
    // even on hosts with a large default send buffer.
    let bytes = 16 * 1024_i32;
    // SAFETY: the socket and the integer of the specified size outlive setsockopt.
    let rc = unsafe {
        setsockopt(socket.as_raw_fd(), SOL_SOCKET, SO_SNDBUF, (&raw const bytes).cast(), size_of::<i32>() as u32)
    };
    assert_eq!(rc, 0, "set mock SO_SNDBUF: {}", std::io::Error::last_os_error());
}

#[test]
fn mock_pump_can_send_a_full_prompt_tile_before_the_worker_reads() {
    use std::sync::mpsc;

    let (parent, mut worker) = UnixStream::pair().unwrap();
    #[cfg(target_os = "linux")]
    limit_mock_send_buffer(&parent);
    let limit = Duration::from_secs(10);
    for socket in [&parent, &worker] {
        socket.set_read_timeout(Some(limit)).unwrap();
        socket.set_write_timeout(Some(limit)).unwrap();
    }
    // A single-stage tile also carries the next token for online draft priming.
    let tile = WorkerCmd::RunTile {
        step_seq: 1,
        input_tokens: (0..=1024).collect(),
        tile: TileArgs { lane: 0, start_pos: 0, active_rows: 1024, tile_rows: 1024 },
        want_logits: false,
    };
    let (tx, rx) = mpsc::channel();
    tx.send(tile.clone()).unwrap();
    tx.send(WorkerCmd::Close).unwrap();
    let (sent, ready) = mpsc::channel();
    let (tile_done, allow_close) = mpsc::channel();
    let (closed, finish) = mpsc::channel();
    let peer = std::thread::spawn(move || {
        // The pump takes Close only after write_cmd returns for the tile.
        ready.recv_timeout(limit).expect("tile send depended on a concurrent reader");
        assert_eq!(read_cmd(&mut worker).unwrap(), tile);
        write_reply(&mut worker, &WorkerReply::TileDone {
            step_seq: 1, output_token: None, logits_f32: Vec::new(), compute_us: 0.,
            rx_hop: None, tx_hop: None, counts: None,
        }).unwrap();
        assert_eq!(read_cmd(&mut worker).unwrap(), WorkerCmd::Close);
        write_reply(&mut worker, &WorkerReply::Closed).unwrap();
        // Dropping the sender would let the writer exit and flush on drop.
        finish.recv_timeout(limit).expect("pump did not deliver Closed");
        drop(tx);
    });
    let live = super::super::telemetry::cluster_reporter(1);
    pump_card(
        &parent, (&live, 0), rx,
        move |cmd| {
            if *cmd == WorkerCmd::Close {
                sent.send(()).unwrap();
                // The tile must reach the peer without another command to flush it.
                allow_close.recv_timeout(limit).expect("pump did not deliver TileDone");
            }
            cmd.clone()
        },
        |reply, cmd| {
            match (reply, cmd) {
                (WorkerReply::TileDone { step_seq: 1, .. }, WorkerCmd::RunTile { step_seq: 1, .. }) => {
                    tile_done.send(()).unwrap();
                }
                (WorkerReply::Closed, WorkerCmd::Close) => closed.send(()).unwrap(),
                (reply, cmd) => panic!("unexpected {reply:?} for {cmd:?}"),
            }
            true
        },
        |err| panic!("{err}"),
    );
    peer.join().unwrap();
}

#[test]
fn a_tile_never_overtakes_an_earlier_command_on_its_lane() {
    let (_tx, rx) = std::sync::mpsc::channel();
    let mut inbox = Inbox {
        rx,
        spread: LaneSpread::Off,
        steps_in_a_row: 0,
        steps: VecDeque::new(),
        tiles: VecDeque::new(),
        running_tile: None,
        gone: None,
        last_step: None,
        log: CardLog::default(),
        trace: None,
        prefix_frames: Default::default(),
    };
    let tile = |lane| WorkerCmd::RunTile {
        step_seq: lane as u64,
        input_tokens: Vec::new(),
        tile: TileArgs { lane, start_pos: 0, active_rows: 1, tile_rows: 1 },
        want_logits: false,
    };
    inbox.file(Ok(WorkerCmd::ResetLane { lane: 1 }));
    inbox.file(Ok(tile(1)));
    assert!(inbox.next_tile().is_none(), "the reset of lane 1 comes first");
    // Behind the tile of its lane, and with it every later answer without a number.
    inbox.file(Ok(WorkerCmd::RollbackLane { lane: 1, accepted_pos: 0 }));
    inbox.file(Ok(WorkerCmd::ResetLane { lane: 2 }));
    assert_eq!((inbox.steps.len(), inbox.tiles.len()), (1, 3));
    inbox.steps.clear();
    assert!(matches!(inbox.next_tile(), Some(WorkerCmd::RunTile { .. })));

    inbox.tiles.clear();
    inbox.file(Ok(WorkerCmd::ResetLane { lane: 1 }));
    inbox.file(Ok(tile(3)));
    assert!(inbox.next_tile().is_some(), "other lanes do not hold a tile back");
    inbox.file(Ok(WorkerCmd::Close));
    inbox.tiles.pop_front();
    assert!(inbox.next_tile().is_none(), "Close waits for everything");

    // A step behind a tile must precede the next step even on a different lane.
    // The next rank may already have finished the tile and expect both steps in order.
    inbox.tiles.clear();
    inbox.steps.clear();
    inbox.spread = LaneSpread::On;
    inbox.file(Ok(tile(0)));
    for lane in 0..2 {
        inbox.file(Ok(WorkerCmd::RunStep {
            step_seq: 12 + lane as u64,
            input_tokens: Vec::new(),
            slices: vec![LaneStepSlice { lane, row_offset: 0, row_count: 1, start_pos: 1 }],
            snapshot_for_rollback: false,
            scores: Scores::None,
        }));
    }
    assert!(inbox.steps.is_empty());
    assert_eq!(inbox.tiles.iter().map(WorkerCmd::step_seq).collect::<Vec<_>>(), [Some(0), Some(12), Some(13)]);
}

struct TestBackend {
    rank: usize,
    world_size: usize,
    row_bytes: usize,
    fail_on_step: Option<u64>,
    closed_counter: Arc<AtomicUsize>,
    close_error: Option<&'static str>,
    drained: bool,
    rx_buf: Arc<std::sync::Mutex<Vec<u8>>>,
    tx_buf: Arc<std::sync::Mutex<Vec<u8>>>,
}

struct SharedBufIo {
    rx_buf: Arc<std::sync::Mutex<Vec<u8>>>,
    tx_buf: Arc<std::sync::Mutex<Vec<u8>>>,
}

impl super::super::transport::CardMemoryIo for SharedBufIo {
    fn read_from_card(&mut self, src: CardSpan, dst_host: &mut [u8]) -> Result<(), String> {
        let b = self.tx_buf.lock().unwrap();
        dst_host.copy_from_slice(&b[src.offset as usize..src.offset as usize + src.bytes as usize]);
        Ok(())
    }
    fn write_to_card(&mut self, dst: CardSpan, src_host: &[u8]) -> Result<(), String> {
        let mut b = self.rx_buf.lock().unwrap();
        b[dst.offset as usize..dst.offset as usize + dst.bytes as usize].copy_from_slice(src_host);
        Ok(())
    }
}

impl CardStageBackend for TestBackend {
    fn hbm_used_bytes(&self) -> u64 {
        64 << 30
    }
    fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
        CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, (rows as usize * self.row_bytes) as u64)
    }
    fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
        CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + (64 << 20), 1, 0, (rows as usize * self.row_bytes) as u64)
    }
    fn exec_step(
        &mut self,
        input_tokens: &[i32],
        slices: &[LaneStepSlice],
        _snapshot: bool,
    ) -> Result<Vec<i32>, String> {
        let rows: usize = slices.iter().map(|s| s.row_count as usize).sum();
        let bytes = rows * self.row_bytes;
        if let Some(fail_step) = self.fail_on_step {
            if slices[0].start_pos == fail_step {
                return Err(format!("injected fault on rank {} at pos {fail_step}", self.rank));
            }
        }
        if self.rank == 0 {
            // Encode input tokens into tx_buf.
            let mut tx = self.tx_buf.lock().unwrap();
            tx[..bytes].fill(0);
            for (r, &tok) in input_tokens.iter().enumerate() {
                let off = r * self.row_bytes;
                tx[off..off + 4].copy_from_slice(&tok.to_le_bytes());
            }
        } else {
            // Transform rx_buf -> tx_buf by adding (rank + 1) to each row's leading i32.
            let rx = self.rx_buf.lock().unwrap();
            let mut tx = self.tx_buf.lock().unwrap();
            for r in 0..rows {
                let off = r * self.row_bytes;
                let v = i32::from_le_bytes(rx[off..off + 4].try_into().unwrap());
                let next = v + (self.rank as i32 + 1);
                tx[off..off + 4].copy_from_slice(&next.to_le_bytes());
            }
        }
        if self.rank + 1 == self.world_size {
            let tx = self.tx_buf.lock().unwrap();
            let mut out = Vec::with_capacity(rows);
            for r in 0..rows {
                let off = r * self.row_bytes;
                let v = i32::from_le_bytes(tx[off..off + 4].try_into().unwrap());
                out.push(if self.world_size == 1 { v + 1 } else { v });
            }
            Ok(out)
        } else {
            Ok(Vec::new())
        }
    }
    fn exec_tile(&mut self, input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
        let rows = tile.active_rows as usize;
        let bytes = rows * self.row_bytes;
        if self.rank == 0 {
            let mut tx = self.tx_buf.lock().unwrap();
            tx[..bytes].fill(0);
            for (r, &tok) in input_tokens.iter().enumerate() {
                let off = r * self.row_bytes;
                tx[off..off + 4].copy_from_slice(&tok.to_le_bytes());
            }
        } else {
            let rx = self.rx_buf.lock().unwrap();
            let mut tx = self.tx_buf.lock().unwrap();
            for r in 0..rows {
                let off = r * self.row_bytes;
                let v = i32::from_le_bytes(rx[off..off + 4].try_into().unwrap());
                tx[off..off + 4].copy_from_slice(&(v + 10).to_le_bytes());
            }
        }
        if self.rank + 1 == self.world_size {
            let tx = self.tx_buf.lock().unwrap();
            let last_off = (rows - 1) * self.row_bytes;
            let v = i32::from_le_bytes(tx[last_off..last_off + 4].try_into().unwrap());
            Ok(Some(v))
        } else {
            Ok(None)
        }
    }
    fn reset_lane(&mut self, _lane: usize) -> Result<(), String> {
        Ok(())
    }
    fn rollback_lane(&mut self, _lane: usize, _accepted_pos: u64) -> Result<(), String> {
        Ok(())
    }
    fn drain_and_close(&mut self) -> Result<(), String> {
        if !self.drained {
            self.drained = true;
            self.closed_counter.fetch_add(1, Ordering::AcqRel);
        }
        self.close_error.map_or(Ok(()), |e| Err(e.into()))
    }
}

/// A worker that cannot tell its parent that it is ready closes its card once, and tells a close that failed too.
#[test]
fn a_worker_that_cannot_start_tells_how_its_card_closed() {
    for close_error in [None, Some("DagSession close: D2H did not drain")] {
        let (parent, mut child) = UnixStream::pair().unwrap();
        drop(parent);
        let pci = parse_pci_list("43:00.0").unwrap().remove(0);
        let open = test_spec(0, 1, pci, 4096, 4096);
        let closed_counter = Arc::new(AtomicUsize::new(0));
        let backend = TestBackend {
            rank: 0,
            world_size: 1,
            row_bytes: 4096,
            fail_on_step: None,
            closed_counter: Arc::clone(&closed_counter),
            close_error,
            drained: false,
            rx_buf: Default::default(),
            tx_buf: Default::default(),
        };
        let told = serve_card_worker(&mut child, &open, "test", backend, SingleCardTransport::new()).unwrap_err();
        assert!(told.contains("send Ready failed"), "{told}");
        assert_eq!(close_error.is_some_and(|e| told.ends_with(&format!("(close: {e})"))), close_error.is_some(), "{told}");
        assert_eq!(closed_counter.load(Ordering::Acquire), 1);
    }
}

fn test_spec(rank: usize, n: usize, pci: PciAddr, row_bytes: usize, max_slot: usize) -> WorkerOpenSpec {
    WorkerOpenSpec {
        rank,
        world_size: n,
        pci,
        accel_index: rank as u32,
        module_id: Some(rank as u8),
        block_start: rank * 23,
        block_end: (rank + 1) * 23,
        has_embedding: rank == 0,
        has_vision: false,
        has_final_head: rank + 1 == n,
        has_drafter: false,
        max_ctx: 8192,
        lanes: 2,
        max_step_rows: 4,
        tile_rows: 16,
        border_token_bytes: row_bytes as u64,
        planned_hbm_bytes: 64 << 30,
        transport_kind: if n == 1 { TransportKind::SingleCard } else { TransportKind::HostMemory },
        allow_network_firmware: false,
        ring_slots: 2,
        max_slot_bytes: max_slot,
        kv_format_tag: CACHE_FMT_DEFAULT,
        indexer_format_tag: CACHE_FMT_DEFAULT,
        vision_max_patches: 0,
        model_dir: PathBuf::from("/model"),
        kernels_dir: PathBuf::from("/kernels"),
    }
}

/// What the last of two cards answers, in order, when a step of lane 1 came in before the
/// drafts of `draft_lane` (and, with `rollback`, a rollback of that lane before them), and the
/// card before sends the step's input only later, at `"|"`.
fn answers_of_a_last_card_whose_step_waits(spread: LaneSpread, draft_lane: usize, rollback: bool) -> Vec<&'static str> {
    let addrs = parse_pci_list("43:00.0,44:00.0").unwrap();
    let (row_bytes, max_slot) = (64usize, 64 * 16);
    let (_rings, per_rank) = build_chain_rings(2, 2, max_slot).unwrap();
    let mut socks = Vec::new();
    let mut cards = Vec::new();
    for (rank, ((tx_map, rx_map), pci)) in per_rank.into_iter().zip(addrs).enumerate() {
        let (parent, mut child) = UnixStream::pair().unwrap();
        let spec = test_spec(rank, 2, pci, row_bytes, max_slot);
        cards.push(std::thread::spawn(move || {
            let rx_buf = Arc::new(std::sync::Mutex::new(vec![0u8; max_slot]));
            let tx_buf = Arc::new(std::sync::Mutex::new(vec![0u8; max_slot]));
            let io = SharedBufIo { rx_buf: Arc::clone(&rx_buf), tx_buf: Arc::clone(&tx_buf) };
            let backend = TestBackend {
                rank,
                world_size: 2,
                row_bytes,
                fail_on_step: None,
                closed_counter: Arc::new(AtomicUsize::new(0)),
                close_error: None,
                drained: false,
                rx_buf,
                tx_buf,
            };
            let t = HostMemoryTransport::new(CardRank(rank), 2, Duration::from_secs(5), io, tx_map, rx_map);
            serve_card_worker_with(&mut child, &spec, "spread", backend, t, spread)
        }));
        socks.push(parent);
    }
    for sock in &mut socks {
        assert!(matches!(read_reply(sock).unwrap(), WorkerReply::Ready { .. }));
    }
    let step = |input_tokens: Vec<i32>| WorkerCmd::RunStep {
        step_seq: 7,
        input_tokens,
        slices: vec![LaneStepSlice { lane: 1, row_offset: 0, row_count: 1, start_pos: 0 }],
        snapshot_for_rollback: false,
        scores: Scores::None,
    };
    let draft = WorkerCmd::MtpDraft {
        step_seq: 8,
        request: DraftRequest {
            lane: draft_lane,
            prime_tokens: Vec::new(),
            anchor_pos: 1,
            anchor_token: 5,
            depth: 2,
            eos_tokens: Vec::new(),
            sample: None,
        },
    };
    // The last card has both commands, the first card nothing yet.
    write_cmd(&mut socks[1], &step(Vec::new())).unwrap();
    if rollback {
        write_cmd(&mut socks[1], &WorkerCmd::RollbackLane { lane: draft_lane, accepted_pos: 0 }).unwrap();
    }
    write_cmd(&mut socks[1], &draft).unwrap();
    let answers = if rollback { 3 } else { 2 };
    let name = |rep: WorkerReply| match rep {
        WorkerReply::Ack => "rollback",
        WorkerReply::StepDone { step_seq: 7, output_tokens, .. } => {
            assert_eq!(output_tokens, vec![102], "the step read its own input");
            "step"
        }
        WorkerReply::DraftDone { step_seq: 8, .. } => "drafts",
        other => panic!("unexpected answer {other:?}"),
    };
    let mut seen = Vec::new();
    socks[1].set_read_timeout(Some(Duration::from_millis(300))).unwrap();
    loop {
        match read_reply(&mut socks[1]) {
            Ok(rep) => seen.push(name(rep)),
            Err(e) => {
                assert!(matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut), "{e}");
                break;
            }
        }
    }
    seen.push("|");
    socks[1].set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    write_cmd(&mut socks[0], &step(vec![100])).unwrap();
    assert!(matches!(read_reply(&mut socks[0]).unwrap(), WorkerReply::StepDone { step_seq: 7, .. }));
    while seen.len() < answers + 1 {
        seen.push(name(read_reply(&mut socks[1]).unwrap()));
    }
    for sock in &mut socks {
        write_cmd(sock, &WorkerCmd::Close).unwrap();
        assert!(matches!(read_reply(sock).unwrap(), WorkerReply::Closed));
    }
    for card in cards {
        card.join().unwrap().unwrap();
    }
    seen
}

#[test]
fn drafts_of_another_lane_run_while_a_step_waits_for_the_card_before_only_with_the_switch() {
    use LaneSpread::{Off, On};
    // Without the switch the card stands idle until the step's input is there.
    assert_eq!(answers_of_a_last_card_whose_step_waits(Off, 0, false), ["|", "step", "drafts"]);
    assert_eq!(answers_of_a_last_card_whose_step_waits(Off, 0, true), ["|", "step", "rollback", "drafts"]);
    assert_eq!(answers_of_a_last_card_whose_step_waits(On, 0, false), ["drafts", "|", "step"]);
    // Also behind the rollback of a step that kept only some of its drafts.
    assert_eq!(answers_of_a_last_card_whose_step_waits(On, 0, true), ["rollback", "drafts", "|", "step"]);
    // Nothing of the step's own lane ever runs before it.
    assert_eq!(answers_of_a_last_card_whose_step_waits(On, 1, false), ["|", "step", "drafts"]);
    assert_eq!(answers_of_a_last_card_whose_step_waits(On, 1, true), ["|", "step", "rollback", "drafts"]);
}

#[test]
fn a_service_stop_flag_does_not_abort_card_workers_before_close() {
    // Runs in a subprocess so setting the process-global stop flag cannot disturb
    // parallel tests in the same test binary.
    const PEER: &str = "WORKER_STOP_FLAG_TEST";
    if std::env::var_os(PEER).is_none() {
        let name = "engine::multi_card::worker::tests::a_service_stop_flag_does_not_abort_card_workers_before_close";
        let peer = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env(PEER, "1")
            .output()
            .unwrap();
        assert!(
            peer.status.success() && String::from_utf8_lossy(&peer.stdout).contains("1 passed"),
            "{peer:?}"
        );
        return;
    }
    crate::signals::term_flag().store(true, Ordering::SeqCst);
    assert_eq!(
        answers_of_a_last_card_whose_step_waits(LaneSpread::On, 0, false),
        ["drafts", "|", "step"]
    );
    assert_eq!(
        answers_of_a_last_card_whose_step_waits(LaneSpread::Off, 0, true),
        ["|", "step", "rollback", "drafts"]
    );
}

fn spawn_test_cluster(
    pcis: &str,
    fail_rank_step: Option<(usize, u64)>,
    fail_rank_load: Option<usize>,
) -> (Result<CardCluster, String>, Arc<AtomicUsize>) {
    let addrs = parse_pci_list(pcis).unwrap();
    let n = addrs.len();
    let row_bytes = 33_792usize;
    let max_slot = row_bytes * 16;
    let (rings, per_rank) = build_chain_rings(n, 2, max_slot).unwrap();
    let closed_counter = Arc::new(AtomicUsize::new(0));
    let mut launched = Vec::with_capacity(n);

    for (rank, ((tx_map, rx_map), pci)) in per_rank.into_iter().zip(addrs).enumerate() {
        let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
        let spec = test_spec(rank, n, pci.clone(), row_bytes, max_slot);
        let cc = Arc::clone(&closed_counter);
        let fail_step = fail_rank_step.and_then(|(r, p)| (r == rank).then_some(p));
        let fail_load = fail_rank_load == Some(rank);
        let handle = std::thread::spawn(move || {
            let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
            if fail_load {
                let _ = write_reply(&mut child_sock, &WorkerReply::Error("simulated load failure".into()));
                cc.fetch_add(1, Ordering::AcqRel);
                return Ok(());
            }
            let rx_buf = Arc::new(std::sync::Mutex::new(vec![0u8; max_slot]));
            let tx_buf = Arc::new(std::sync::Mutex::new(vec![0u8; max_slot]));
            let io = SharedBufIo { rx_buf: Arc::clone(&rx_buf), tx_buf: Arc::clone(&tx_buf) };
            let backend = TestBackend {
                rank,
                world_size: n,
                row_bytes,
                fail_on_step: fail_step,
                closed_counter: cc,
                close_error: None,
                drained: false,
                rx_buf,
                tx_buf,
            };
            let tag = open.live_tag("test");
            if n == 1 {
                serve_card_worker(&mut child_sock, &open, &tag, backend, SingleCardTransport::new())
            } else {
                let t = HostMemoryTransport::new(CardRank(rank), n, Duration::from_secs(2), io, tx_map, rx_map);
                serve_card_worker(&mut child_sock, &open, &tag, backend, t)
            }
        });
        launched.push((spec, parent_sock, WorkerHandle::Thread(Some(handle))));
    }

    let res = CardCluster::start_with(launched, rings, Teardown::default(), Duration::from_secs(5));
    (res, closed_counter)
}

#[test]
fn one_card_and_four_card_clusters_run_steps_tiles_and_close_cleanly() {
    // N = 1 (Nano case)
    let (res1, closed1) = spawn_test_cluster("43:00.0", None, None);
    let mut c1 = res1.unwrap();
    assert_eq!(c1.world_size(), 1);
    assert_eq!(c1.members[0].live_tag, "test-s0-0000_43_00.0");
    let s1 = c1
        .run_step(1, &[100], &[LaneStepSlice { lane: 0, row_offset: 0, row_count: 1, start_pos: 0 }], false)
        .unwrap();
    assert_eq!(s1.output_tokens, vec![101]);
    assert!(s1.hop_timings.is_empty());
    c1.close_all().unwrap();
    assert_eq!(closed1.load(Ordering::Acquire), 1);

    // N = 4 (Flash case across 4 PCI cards)
    let (res4, closed4) = spawn_test_cluster("43:00.0,44:00.0,19:00.0,1a:00.0", None, None);
    let mut c4 = res4.unwrap();
    assert_eq!(c4.world_size(), 4);
    assert_eq!(c4.members[2].live_tag, "test-s2-0000_19_00.0");
    let s4 = c4
        .run_step(
            1,
            &[100, 200],
            &[
                LaneStepSlice { lane: 0, row_offset: 0, row_count: 1, start_pos: 0 },
                LaneStepSlice { lane: 1, row_offset: 1, row_count: 1, start_pos: 0 },
            ],
            false,
        )
        .unwrap();
    // Stage 1 adds 2, stage 2 adds 3, stage 3 adds 4 -> +9 total!
    assert_eq!(s4.output_tokens, vec![109, 209]);
    assert_eq!(s4.hop_timings.len(), 6); // 3 TX + 3 RX across 3 borders

    let t4 = c4
        .run_tile(2, &[5, 6, 7, 8], TileArgs { lane: 0, start_pos: 0, active_rows: 4, tile_rows: 16 })
        .unwrap();
    // Last token 8 + 3*10 = 38.
    assert_eq!(t4.output_token, Some(38));
    c4.reset_lane(0).unwrap();
    c4.rollback_lane(1, 0).unwrap();
    c4.stage_soft_embeddings(0, &[2, 3], &[0x3c00, 0x4000, 0x4200, 0x4400]).unwrap();
    c4.save_lane_checkpoint(0, 16).unwrap();
    c4.restore_lane_checkpoint(0, 16).unwrap();
    c4.close_all().unwrap();
    assert_eq!(closed4.load(Ordering::Acquire), 4);
}

#[test]
fn lane_notes_and_card_counts_cross_the_socket() {
    let notes = [
        LaneNote::Begin { prompt: 3_114, cached: 2_048 },
        LaneNote::End(Outcome::Done),
        LaneNote::End(Outcome::Cancelled),
        LaneNote::End(Outcome::Error),
        LaneNote::ExportStart,
        LaneNote::ExportEnd,
    ];
    for note in notes {
        let (mut buf, cmd) = (Vec::new(), WorkerCmd::LaneNote { lane: 3, note });
        write_cmd(&mut buf, &cmd).unwrap();
        assert_eq!(read_cmd(&mut buf.as_slice()).unwrap(), cmd);
    }
    let window = Counted { secs: 0.5, read: 1e9, written: 2e8, steps: 7, tiles: 0 };
    let all = [
        None,
        Some(CardCounts { of: [None, Some(window)], refused: None }),
        Some(CardCounts { of: [Some(window), Some(window)], refused: Some(None) }),
        Some(CardCounts { of: [None, None], refused: Some(Some("the card was closed".into())) }),
    ];
    for counts in all {
        for rep in [
            WorkerReply::StepDone { step_seq: 1, output_tokens: vec![5], logits_f32: vec![], lists: vec![1, 2], compute_us: 2.0, rx_hop: None, tx_hop: None, counts: counts.clone() },
            WorkerReply::TileDone { step_seq: 2, output_token: Some(4), logits_f32: vec![], compute_us: 2.0, rx_hop: None, tx_hop: None, counts: counts.clone() },
            WorkerReply::DraftDone { step_seq: 3, draft_tokens: vec![1, 2], compute_us: 2.0, counts: counts.clone() },
            WorkerReply::LaneNoted { lane: 2, counts },
        ] {
            let mut buf = Vec::new();
            write_reply(&mut buf, &rep).unwrap();
            assert_eq!(read_reply(&mut buf.as_slice()).unwrap(), rep);
        }
    }
    // a window without length would make a rate that is no number
    for secs in [0.0, f64::NAN, -1.0] {
        let mut buf = Vec::new();
        put_counts(&mut buf, &Some(CardCounts { of: [Some(Counted { secs, ..window }), None], refused: None })).unwrap();
        assert!(get_counts(&mut buf.as_slice()).is_err());
    }
}

#[test]
fn worker_open_spec_roundtrips_cache_format_tags() {
    let mut buf = Vec::new();
    let spec = WorkerOpenSpec {
        rank: 0,
        world_size: 2,
        pci: PciAddr::parse("43:00.0").unwrap(),
        accel_index: 4,
        module_id: Some(0),
        block_start: 0,
        block_end: 20,
        has_embedding: true,
        has_vision: true,
        has_final_head: false,
        has_drafter: false,
        max_ctx: 131_072,
        lanes: 4,
        max_step_rows: 8,
        tile_rows: 1024,
        border_token_bytes: 33_792,
        planned_hbm_bytes: 60 << 30,
        transport_kind: TransportKind::HostMemory,
        allow_network_firmware: false,
        ring_slots: 4,
        max_slot_bytes: 32 << 20,
        kv_format_tag: CACHE_FMT_BF16,
        indexer_format_tag: CACHE_FMT_FP8,
        vision_max_patches: 12_100,
        model_dir: PathBuf::from("/model"),
        kernels_dir: PathBuf::from("/kernels"),
    };
    write_open_spec(&mut buf, &spec).unwrap();
    let got = read_open_spec(&mut buf.as_slice()).unwrap();
    assert_eq!(got, spec);
}

#[test]
fn failure_on_one_card_during_load_or_step_drains_and_closes_all_four_workers() {
    // Load failure on card 2 -> all 4 workers must drain and close cleanly!
    let (res_load, closed_load) = spawn_test_cluster("43:00.0,44:00.0,19:00.0,1a:00.0", None, Some(2));
    let err = res_load.err().expect("expected startup error");
    assert!(err.contains("simulated load failure"), "{err}");
    assert_eq!(closed_load.load(Ordering::Acquire), 4);

    // Runtime fault on card 1 mid-step -> card 2 & 3 blocked on recv wake via ring abort and ALL 4 drain!
    let (res_step, closed_step) = spawn_test_cluster("43:00.0,44:00.0,19:00.0,1a:00.0", Some((1, 5)), None);
    let mut c = res_step.unwrap();
    let err = c
        .run_step(1, &[42], &[LaneStepSlice { lane: 0, row_offset: 0, row_count: 1, start_pos: 5 }], false)
        .unwrap_err();
    assert!(err.contains("injected fault on rank 1"), "{err}");
    assert!(!c.is_healthy());
    assert_eq!(closed_step.load(Ordering::Acquire), 4);
}

#[cfg(target_os = "linux")]
#[test]
fn scm_rights_passes_memfd_across_unix_stream() {
    use std::os::fd::AsRawFd;
    let (a, b) = UnixStream::pair().unwrap();
    let (ring_a, fd) = ShmRingMapping::create_memfd("nc_pass", 2, 4096).unwrap();
    fd_pass::send_fd(&a, fd.as_raw_fd()).unwrap();
    let fd_b = fd_pass::recv_fd(&b).unwrap();
    let ring_b = ShmRingMapping::attach_memfd(fd_b.as_raw_fd(), 2, 4096).unwrap();
    ring_a.abort();
    assert!(ring_b.is_aborted());
}

#[test]
fn four_card_cluster_encodes_images_in_parallel_without_cross_card_exchange() {
    struct VisionTestBackend {
        rank: usize,
        row_bytes: usize,
        seen_ranks: Arc<std::sync::Mutex<Vec<(usize, u16)>>>,
    }
    impl CardStageBackend for VisionTestBackend {
        fn hbm_used_bytes(&self) -> u64 {
            8 << 30
        }
        fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
            CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, (rows as usize * self.row_bytes) as u64)
        }
        fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
            CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + (64 << 20), 1, 0, (rows as usize * self.row_bytes) as u64)
        }
        fn exec_step(&mut self, _: &[i32], _: &[LaneStepSlice], _: bool) -> Result<Vec<i32>, String> {
            Ok(Vec::new())
        }
        fn exec_tile(&mut self, _: &[i32], _: TileArgs) -> Result<Option<i32>, String> {
            Ok(None)
        }
        fn encode_images(&mut self, images: &[crate::vision::PreparedImage]) -> Result<Vec<Vec<u16>>, String> {
            let mut out = Vec::with_capacity(images.len());
            for im in images {
                let tag = im.pixels[0];
                self.seen_ranks.lock().unwrap().push((self.rank, tag));
                // Return deterministic embedding encoding (tag * 10 + rank_independent_val)
                out.push(vec![tag.wrapping_add(100); im.n_tokens() * 4]);
            }
            Ok(out)
        }
        fn reset_lane(&mut self, _: usize) -> Result<(), String> {
            Ok(())
        }
        fn rollback_lane(&mut self, _: usize, _: u64) -> Result<(), String> {
            Ok(())
        }
        fn drain_and_close(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    let addrs = parse_pci_list("43:00.0,44:00.0,19:00.0,1a:00.0").unwrap();
    let n = addrs.len();
    let row_bytes = 256usize;
    let max_slot = row_bytes * 16;
    let (rings, per_rank) = build_chain_rings(n, 2, max_slot).unwrap();
    let seen_ranks = Arc::new(std::sync::Mutex::new(Vec::<(usize, u16)>::new()));
    let mut launched = Vec::with_capacity(n);
    for (rank, ((tx_map, rx_map), pci)) in per_rank.into_iter().zip(addrs).enumerate() {
        let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
        let spec = WorkerOpenSpec {
            rank,
            world_size: n,
            pci: pci.clone(),
            accel_index: rank as u32,
            module_id: Some(rank as u8),
            block_start: rank * 10,
            block_end: (rank + 1) * 10,
            has_embedding: rank == 0,
            has_vision: true,
            has_final_head: rank + 1 == n,
            has_drafter: false,
            max_ctx: 4096,
            lanes: 1,
            max_step_rows: 4,
            tile_rows: 16,
            border_token_bytes: row_bytes as u64,
            planned_hbm_bytes: 16 << 30,
            transport_kind: TransportKind::HostMemory,
            allow_network_firmware: false,
            ring_slots: 2,
            max_slot_bytes: max_slot,
            kv_format_tag: CACHE_FMT_DEFAULT,
            indexer_format_tag: CACHE_FMT_DEFAULT,
            vision_max_patches: 4096,
            model_dir: PathBuf::from("/model"),
            kernels_dir: PathBuf::from("/kernels"),
        };
        let sr = Arc::clone(&seen_ranks);
        let handle = std::thread::spawn(move || {
            let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
            let rx_buf = Arc::new(std::sync::Mutex::new(vec![0u8; max_slot]));
            let tx_buf = Arc::new(std::sync::Mutex::new(vec![0u8; max_slot]));
            let io = SharedBufIo { rx_buf, tx_buf };
            let backend = VisionTestBackend { rank, row_bytes, seen_ranks: sr };
            let t = HostMemoryTransport::new(CardRank(rank), n, Duration::from_secs(2), io, tx_map, rx_map);
            serve_card_worker(&mut child_sock, &open, "vis-par", backend, t)
        });
        launched.push((spec, parent_sock, WorkerHandle::Thread(Some(handle))));
    }
    let mut c4 = CardCluster::start_with(launched, rings, Teardown::default(), Duration::from_secs(5)).unwrap();

    let mk_img = |tag: u16| crate::vision::PreparedImage {
        src_width: 28,
        src_height: 28,
        width: 28,
        height: 28,
        grid_h: 2,
        grid_w: 2,
        row_len: 4,
        merge: 2,
        pixels: vec![tag; 16],
    };

    // 1. Single image runs ONLY on rank 0 (zero cross-card gather).
    let (out1, _) = c4.encode_images(&[mk_img(7)]).unwrap();
    assert_eq!(out1, vec![vec![107; 4]]);
    assert_eq!(*seen_ranks.lock().unwrap(), vec![(0, 7)]);

    // 2. Four images dispatch 1 whole image per card across ranks 0..4 in parallel and
    //    reassemble in exact prompt order.
    seen_ranks.lock().unwrap().clear();
    let (out4, _) = c4.encode_images(&[mk_img(10), mk_img(20), mk_img(30), mk_img(40)]).unwrap();
    assert_eq!(out4, vec![vec![110; 4], vec![120; 4], vec![130; 4], vec![140; 4]]);
    let mut seen = seen_ranks.lock().unwrap().clone();
    seen.sort_by_key(|&(r, _)| r);
    assert_eq!(seen, vec![(0, 10), (1, 20), (2, 30), (3, 40)]);
    c4.close_all().unwrap();
}

#[test]
fn four_stage_async_double_buffered_host_and_roce_match_sync_bit_exact() {
    use super::super::transport::{
        validate_scale_up_roce_admission, BorderBank, CardMemoryIo, MockScaleUpFabric,
        RoceDispatchPolicy, RoceWayStats, ScaleUpFirmwareAuth, ScaleUpRoceTransport,
        NIC_WTD_AUTH_MAGIC, NIC_WTD_MIN_ABI_VERSION, NIC_WTD_REQUIRED_CAPS,
    };

    // Exact Flash-422B border token width: 4 streams * 4,096 dim * 2 B = 32,768 B/row.
    // Tile of 130 rows = 4,259,840 B (> 4 MiB -> selects NicWtd!);
    // Decode step of 1..2 rows = 32..64 KiB (<= 4 MiB -> selects NicRawDb!).
    const ROW_BYTES: usize = 32_768;
    const TILE_ROWS: u32 = 130;
    const STEP_ROWS: u32 = 2;
    const TILE_BUF_BYTES: usize = ROW_BYTES * TILE_ROWS as usize;
    const STEP_BUF_BYTES: usize = ROW_BYTES * STEP_ROWS as usize;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        SyncHost,
        AsyncHost,
        AsyncRoce,
    }

    // 2-bank HBM layout backed by MockScaleUpFabric (for AsyncRoce) or local Mutex buffers (for Host).
    struct BankStorage {
        fabric: Option<(MockScaleUpFabric, usize)>,
        local_bufs: Arc<std::sync::Mutex<std::collections::BTreeMap<u32, Vec<u8>>>>,
    }

    impl BankStorage {
        fn read(&self, buf_id: u32, off: usize, len: usize) -> Vec<u8> {
            if let Some((fab, rank)) = &self.fabric {
                fab.read_hbm(*rank, buf_id, off, len)
            } else {
                self.local_bufs.lock().unwrap()[&buf_id][off..off + len].to_vec()
            }
        }
        fn write(&self, buf_id: u32, off: usize, data: &[u8]) {
            if let Some((fab, rank)) = &self.fabric {
                fab.write_hbm(*rank, buf_id, off, data);
            } else {
                let mut g = self.local_bufs.lock().unwrap();
                let b = g.get_mut(&buf_id).unwrap();
                b[off..off + data.len()].copy_from_slice(data);
            }
        }
    }

    struct LocalCardIo(Arc<std::sync::Mutex<std::collections::BTreeMap<u32, Vec<u8>>>>);
    impl CardMemoryIo for LocalCardIo {
        fn read_from_card(&mut self, src: CardSpan, dst_host: &mut [u8]) -> Result<(), String> {
            let g = self.0.lock().unwrap();
            let b = g.get(&src.buffer_id).ok_or("missing buf")?;
            dst_host.copy_from_slice(&b[src.offset as usize..src.offset as usize + src.bytes as usize]);
            Ok(())
        }
        fn write_to_card(&mut self, dst: CardSpan, src_host: &[u8]) -> Result<(), String> {
            let mut g = self.0.lock().unwrap();
            let b = g.get_mut(&dst.buffer_id).ok_or("missing buf")?;
            b[dst.offset as usize..dst.offset as usize + dst.bytes as usize].copy_from_slice(src_host);
            Ok(())
        }
    }

    struct DoubleBufferedStageBackend {
        rank: usize,
        world_size: usize,
        border_banks: usize,
        storage: BankStorage,
        bank_stage_rx_hits: Arc<std::sync::Mutex<[u64; 2]>>,
        bank_stage_tx_hits: Arc<std::sync::Mutex<[u64; 2]>>,
        closed_counter: Arc<AtomicUsize>,
        drained: bool,
    }

    // Offsets inside buffer_id=0 (compute borders) and buffer_id=1 (transport banks 0/1).
    const COMP_TILE_RX: u64 = 0;
    const COMP_TILE_TX: u64 = TILE_BUF_BYTES as u64;
    const COMP_STEP_RX: u64 = (2 * TILE_BUF_BYTES) as u64;
    const COMP_STEP_TX: u64 = (2 * TILE_BUF_BYTES + STEP_BUF_BYTES) as u64;
    const COMP_TOTAL: usize = 2 * TILE_BUF_BYTES + 2 * STEP_BUF_BYTES;

    const BANK_TILE_RX0: u64 = 0;
    const BANK_TILE_RX1: u64 = TILE_BUF_BYTES as u64;
    const BANK_TILE_TX0: u64 = (2 * TILE_BUF_BYTES) as u64;
    const BANK_TILE_TX1: u64 = (3 * TILE_BUF_BYTES) as u64;
    const BANK_STEP_RX0: u64 = (4 * TILE_BUF_BYTES) as u64;
    const BANK_STEP_RX1: u64 = (4 * TILE_BUF_BYTES + STEP_BUF_BYTES) as u64;
    const BANK_STEP_TX0: u64 = (4 * TILE_BUF_BYTES + 2 * STEP_BUF_BYTES) as u64;
    const BANK_STEP_TX1: u64 = (4 * TILE_BUF_BYTES + 3 * STEP_BUF_BYTES) as u64;
    const BANK_TOTAL: usize = 4 * TILE_BUF_BYTES + 4 * STEP_BUF_BYTES;

    const BASE_COMP: u64 = HBM_BASE + HBM_GUARD_BYTES + (16 << 20);
    const BASE_BANK: u64 = HBM_BASE + HBM_GUARD_BYTES + (64 << 20);

    impl DoubleBufferedStageBackend {
        fn bank_offset(bank: BorderBank, outgoing: bool, is_step: bool) -> u64 {
            match (is_step, outgoing, bank.index()) {
                (false, false, 0) => BANK_TILE_RX0,
                (false, false, _) => BANK_TILE_RX1,
                (false, true, 0) => BANK_TILE_TX0,
                (false, true, _) => BANK_TILE_TX1,
                (true, false, 0) => BANK_STEP_RX0,
                (true, false, _) => BANK_STEP_RX1,
                (true, true, 0) => BANK_STEP_TX0,
                (true, true, _) => BANK_STEP_TX1,
            }
        }

        // Deterministic bit-exact stage transform exercising BOTH BF16 and FP8-like byte patterns.
        fn transform_rows(&self, is_step: bool, rows: usize, input_tokens: &[i32]) -> (Vec<i32>, Vec<f32>) {
            let bytes = rows * ROW_BYTES;
            let (rx_off, tx_off) = if is_step {
                (COMP_STEP_RX as usize, COMP_STEP_TX as usize)
            } else {
                (COMP_TILE_RX as usize, COMP_TILE_TX as usize)
            };
            let mut out_bytes = vec![0u8; bytes];
            if self.rank == 0 {
                for (r, &tok) in input_tokens.iter().take(rows).enumerate() {
                    let base = r * ROW_BYTES;
                    // Mix deterministic BF16 (first half) + FP8-scale byte pattern (tail) across row.
                    out_bytes[base..base + 4].copy_from_slice(&tok.to_le_bytes());
                    let seed = (tok as u32).wrapping_mul(0x9e37_79b1) ^ (r as u32);
                    out_bytes[base + 4..base + 8].copy_from_slice(&seed.to_le_bytes());
                    let tail = base + ROW_BYTES - 8;
                    out_bytes[tail..tail + 4].copy_from_slice(&seed.rotate_left(13).to_le_bytes());
                    out_bytes[tail + 4..tail + 8].copy_from_slice(&(!seed).to_le_bytes());
                }
            } else {
                let rx = self.storage.read(0, rx_off, bytes);
                for r in 0..rows {
                    let base = r * ROW_BYTES;
                    let v = i32::from_le_bytes(rx[base..base + 4].try_into().unwrap());
                    let s = u32::from_le_bytes(rx[base + 4..base + 8].try_into().unwrap());
                    let tail = base + ROW_BYTES - 8;
                    let t1 = u32::from_le_bytes(rx[tail..tail + 4].try_into().unwrap());
                    let t2 = u32::from_le_bytes(rx[tail + 4..tail + 8].try_into().unwrap());
                    let add = (self.rank as i32 + 1) * if is_step { 3 } else { 7 };
                    let next_v = v.wrapping_add(add);
                    let next_s = s.wrapping_add(t1 ^ t2 ^ (self.rank as u32 * 0x10001));
                    out_bytes[base..base + 4].copy_from_slice(&next_v.to_le_bytes());
                    out_bytes[base + 4..base + 8].copy_from_slice(&next_s.to_le_bytes());
                    out_bytes[tail..tail + 4].copy_from_slice(&t1.rotate_left(1).to_le_bytes());
                    out_bytes[tail + 4..tail + 8].copy_from_slice(&t2.rotate_right(1).to_le_bytes());
                }
            }
            self.storage.write(0, tx_off, &out_bytes);
            if self.rank + 1 == self.world_size {
                let mut toks = Vec::with_capacity(rows);
                let mut logits = Vec::with_capacity(rows * 2);
                for r in 0..rows {
                    let base = r * ROW_BYTES;
                    let v = i32::from_le_bytes(out_bytes[base..base + 4].try_into().unwrap());
                    let s = u32::from_le_bytes(out_bytes[base + 4..base + 8].try_into().unwrap());
                    toks.push(v);
                    logits.push((v as f32) * 0.25);
                    logits.push(((s & 0xffff) as f32) * 0.001);
                }
                (toks, logits)
            } else {
                (Vec::new(), Vec::new())
            }
        }
    }

    impl CardStageBackend for DoubleBufferedStageBackend {
        fn hbm_used_bytes(&self) -> u64 {
            (COMP_TOTAL + BANK_TOTAL) as u64
        }
        fn border_buffers(&self) -> usize {
            self.border_banks
        }
        fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
            CardSpan::checked_hbm(BASE_COMP + COMP_TILE_RX, 0, COMP_TILE_RX, rows as u64 * ROW_BYTES as u64)
        }
        fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
            CardSpan::checked_hbm(BASE_COMP + COMP_TILE_TX, 0, COMP_TILE_TX, rows as u64 * ROW_BYTES as u64)
        }
        fn step_rx_span(&self, rows: u32) -> Result<CardSpan, String> {
            CardSpan::checked_hbm(BASE_COMP + COMP_STEP_RX, 0, COMP_STEP_RX, rows as u64 * ROW_BYTES as u64)
        }
        fn step_tx_span(&self, rows: u32) -> Result<CardSpan, String> {
            CardSpan::checked_hbm(BASE_COMP + COMP_STEP_TX, 0, COMP_STEP_TX, rows as u64 * ROW_BYTES as u64)
        }
        fn rx_span_bank(&self, bank: BorderBank, rows: u32) -> Result<CardSpan, String> {
            let off = Self::bank_offset(bank, false, false);
            CardSpan::checked_hbm(BASE_BANK + off, 1, off, rows as u64 * ROW_BYTES as u64)
        }
        fn tx_span_bank(&self, bank: BorderBank, rows: u32) -> Result<CardSpan, String> {
            let off = Self::bank_offset(bank, true, false);
            CardSpan::checked_hbm(BASE_BANK + off, 1, off, rows as u64 * ROW_BYTES as u64)
        }
        fn step_rx_span_bank(&self, bank: BorderBank, rows: u32) -> Result<CardSpan, String> {
            let off = Self::bank_offset(bank, false, true);
            CardSpan::checked_hbm(BASE_BANK + off, 1, off, rows as u64 * ROW_BYTES as u64)
        }
        fn step_tx_span_bank(&self, bank: BorderBank, rows: u32) -> Result<CardSpan, String> {
            let off = Self::bank_offset(bank, true, true);
            CardSpan::checked_hbm(BASE_BANK + off, 1, off, rows as u64 * ROW_BYTES as u64)
        }
        fn stage_rx_from_bank(&mut self, bank: BorderBank, rows: u32, is_step: bool) -> Result<(), String> {
            let bytes = rows as usize * ROW_BYTES;
            let src_off = Self::bank_offset(bank, false, is_step) as usize;
            let dst_off = if is_step { COMP_STEP_RX } else { COMP_TILE_RX } as usize;
            let raw = self.storage.read(1, src_off, bytes);
            self.storage.write(0, dst_off, &raw);
            self.bank_stage_rx_hits.lock().unwrap()[bank.index()] += 1;
            Ok(())
        }
        fn stage_tx_to_bank(&mut self, bank: BorderBank, rows: u32, is_step: bool) -> Result<(), String> {
            let bytes = rows as usize * ROW_BYTES;
            let src_off = if is_step { COMP_STEP_TX } else { COMP_TILE_TX } as usize;
            let dst_off = Self::bank_offset(bank, true, is_step) as usize;
            let raw = self.storage.read(0, src_off, bytes);
            self.storage.write(1, dst_off, &raw);
            self.bank_stage_tx_hits.lock().unwrap()[bank.index()] += 1;
            Ok(())
        }
        fn exec_step(&mut self, input_tokens: &[i32], slices: &[LaneStepSlice], _: bool) -> Result<Vec<i32>, String> {
            let rows: usize = slices.iter().map(|s| s.row_count as usize).sum();
            Ok(self.transform_rows(true, rows, input_tokens).0)
        }
        fn exec_step_with_logits(&mut self, input_tokens: &[i32], slices: &[LaneStepSlice], _: bool, want_logits: bool) -> Result<(Vec<i32>, Vec<f32>), String> {
            let rows: usize = slices.iter().map(|s| s.row_count as usize).sum();
            let (t, l) = self.transform_rows(true, rows, input_tokens);
            Ok((t, if want_logits { l } else { Vec::new() }))
        }
        fn exec_tile(&mut self, input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
            let (t, _) = self.transform_rows(false, tile.active_rows as usize, input_tokens);
            Ok(t.last().copied())
        }
        fn exec_tile_with_breaks(
            &mut self,
            input_tokens: &[i32],
            tile: TileArgs,
            want_logits: bool,
            between: &mut dyn TileBreak<Self>,
        ) -> Result<(Option<i32>, Vec<f32>), String> {
            // Simulate compute time so double-buffered TX/RX genuinely overlaps and lets writing steps in!
            std::thread::sleep(Duration::from_millis(1));
            between.run_waiting(self)?;
            let (t, l) = self.transform_rows(false, tile.active_rows as usize, input_tokens);
            Ok((t.last().copied(), if want_logits { l } else { Vec::new() }))
        }
        fn reset_lane(&mut self, _: usize) -> Result<(), String> {
            Ok(())
        }
        fn rollback_lane(&mut self, _: usize, _: u64) -> Result<(), String> {
            Ok(())
        }
        fn drain_and_close(&mut self) -> Result<(), String> {
            if !self.drained {
                self.drained = true;
                self.closed_counter.fetch_add(1, Ordering::AcqRel);
            }
            Ok(())
        }
    }

    #[derive(Debug, PartialEq)]
    struct WorkloadResult {
        tile_outputs: Vec<(u64, Option<i32>, Vec<u32>)>,
        step_outputs: Vec<(u64, Vec<i32>, Vec<u32>)>,
        rx_hits: Vec<[u64; 2]>,
        tx_hits: Vec<[u64; 2]>,
        roce_stats: Vec<RoceWayStats>,
    }

    let run_mode = |mode: Mode| -> WorkloadResult {
        let addrs = parse_pci_list("43:00.0,44:00.0,19:00.0,1a:00.0").unwrap();
        let mods = [Some(0u8), Some(2), Some(1), Some(3)]; // crossed 0<->2 hop!
        let n = 4usize;
        let (tile_rings, tile_per) = build_chain_rings(n, 2, TILE_BUF_BYTES).unwrap();
        let (step_rings, step_per) = build_chain_rings(n, 2, STEP_BUF_BYTES).unwrap();
        let all_rings: Vec<_> = tile_rings.into_iter().chain(step_rings).collect();

        let valid_auth = ScaleUpFirmwareAuth {
            magic: NIC_WTD_AUTH_MAGIC,
            abi_version: NIC_WTD_MIN_ABI_VERSION,
            capability_bits: NIC_WTD_REQUIRED_CAPS,
            readback_sha384: [0x3C; 48],
            readback_matched: true,
        };
        let roce_report = validate_scale_up_roce_admission(
            TransportKind::NicWtd,
            true,
            RoceDispatchPolicy::AutoByPayload,
            &mods,
            8,
            Some(&valid_auth),
        )
        .unwrap();
        let fabric = MockScaleUpFabric::new(Duration::from_micros(300));
        if mode == Mode::AsyncRoce {
            for rank in 0..n {
                fabric.register_hbm(rank, 0, COMP_TOTAL);
                fabric.register_hbm(rank, 1, BANK_TOTAL);
                for bank in [BorderBank::ZERO, BorderBank::ONE] {
                    let t_off = DoubleBufferedStageBackend::bank_offset(bank, false, false);
                    let s_off = DoubleBufferedStageBackend::bank_offset(bank, false, true);
                    fabric.register_rx_anchor(rank, bank, false, BASE_BANK + t_off, 1, t_off);
                    fabric.register_rx_anchor(rank, bank, true, BASE_BANK + s_off, 1, s_off);
                }
            }
        }

        let closed_counter = Arc::new(AtomicUsize::new(0));
        let rx_hits: Vec<_> = (0..n).map(|_| Arc::new(std::sync::Mutex::new([0u64; 2]))).collect();
        let tx_hits: Vec<_> = (0..n).map(|_| Arc::new(std::sync::Mutex::new([0u64; 2]))).collect();
        let roce_stats_out: Vec<_> = (0..n)
            .map(|_| Arc::new(std::sync::Mutex::new(RoceWayStats::default())))
            .collect();

        let mut launched = Vec::with_capacity(n);
        for (rank, (((ttx, trx), (stx, srx)), pci)) in
            tile_per.into_iter().zip(step_per).zip(addrs).enumerate()
        {
            let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
            let spec = WorkerOpenSpec {
                rank,
                world_size: n,
                pci: pci.clone(),
                accel_index: rank as u32,
                module_id: mods[rank],
                block_start: rank * 23,
                block_end: (rank + 1) * 23,
                has_embedding: rank == 0,
                has_vision: false,
                has_final_head: rank + 1 == n,
                has_drafter: false,
                max_ctx: 8192,
                lanes: 2,
                max_step_rows: STEP_ROWS,
                tile_rows: TILE_ROWS,
                border_token_bytes: ROW_BYTES as u64,
                planned_hbm_bytes: 64 << 30,
                transport_kind: if mode == Mode::AsyncRoce {
                    TransportKind::NicWtd
                } else {
                    TransportKind::HostMemory
                },
                allow_network_firmware: mode == Mode::AsyncRoce,
                ring_slots: 2,
                max_slot_bytes: TILE_BUF_BYTES,
                kv_format_tag: CACHE_FMT_DEFAULT,
                indexer_format_tag: CACHE_FMT_DEFAULT,
                vision_max_patches: 0,
                model_dir: PathBuf::from("/model"),
                kernels_dir: PathBuf::from("/kernels"),
            };
            let cc = Arc::clone(&closed_counter);
            let rh = Arc::clone(&rx_hits[rank]);
            let th = Arc::clone(&tx_hits[rank]);
            let rs_out = Arc::clone(&roce_stats_out[rank]);
            let fab = fabric.clone();
            let rep = roce_report.clone();
            let handle = std::thread::spawn(move || {
                let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
                let local_bufs = Arc::new(std::sync::Mutex::new(std::collections::BTreeMap::from([
                    (0u32, vec![0u8; COMP_TOTAL]),
                    (1u32, vec![0u8; BANK_TOTAL]),
                ])));
                let storage = BankStorage {
                    fabric: (mode == Mode::AsyncRoce).then_some((fab.clone(), rank)),
                    local_bufs: Arc::clone(&local_bufs),
                };
                let backend = DoubleBufferedStageBackend {
                    rank,
                    world_size: n,
                    border_banks: if mode == Mode::SyncHost { 1 } else { 2 },
                    storage,
                    bank_stage_rx_hits: rh,
                    bank_stage_tx_hits: th,
                    closed_counter: cc,
                    drained: false,
                };
                match mode {
                    Mode::SyncHost | Mode::AsyncHost => {
                        let t = HostMemoryTransport::new(
                            CardRank(rank),
                            n,
                            Duration::from_secs(10),
                            LocalCardIo(local_bufs),
                            ttx,
                            trx,
                        )
                        .with_step_rings(stx, srx)
                        .with_integrity_check(true);
                        serve_card_worker(&mut child_sock, &open, "parity-host", backend, t)
                    }
                    Mode::AsyncRoce => {
                        struct RecordingRoce {
                            inner: ScaleUpRoceTransport<super::super::transport::MockScaleUpRdmaOps>,
                            stats_out: Arc<std::sync::Mutex<RoceWayStats>>,
                            inflight_at_close: Arc<AtomicUsize>,
                        }
                        impl super::super::transport::CardTransport for RecordingRoce {
                            fn kind(&self) -> TransportKind { self.inner.kind() }
                            fn rank(&self) -> CardRank { self.inner.rank() }
                            fn world_size(&self) -> usize { self.inner.world_size() }
                            fn send(&mut self, d: CardRank, s: CardSpan, t: super::super::transport::TransferTag) -> Result<HopTiming, String> {
                                self.inner.send(d, s, t)
                            }
                            fn recv(&mut self, s: CardRank, d: CardSpan, t: super::super::transport::TransferTag) -> Result<HopTiming, String> {
                                self.inner.recv(s, d, t)
                            }
                            fn ready(&self, s: CardRank, t: super::super::transport::TransferTag) -> Result<bool, String> {
                                self.inner.ready(s, t)
                            }
                            fn supports_async_borders(&self) -> bool { self.inner.supports_async_borders() }
                            fn supports_tile_rx_prefetch(&self) -> bool { self.inner.supports_tile_rx_prefetch() }
                            fn select_send_way(&self, bytes: u64) -> Result<TransportKind, String> {
                                self.inner.select_send_way(bytes)
                            }
                            fn inflight_count(&self) -> usize { self.inner.inflight_count() }
                            fn begin_send(&mut self, d: CardRank, s: CardSpan, t: super::super::transport::TransferTag, b: BorderBank) -> Result<super::super::transport::AsyncTransferToken, String> {
                                self.inner.begin_send(d, s, t, b)
                            }
                            fn finish_send(&mut self, tok: super::super::transport::AsyncTransferToken) -> Result<HopTiming, String> {
                                self.inner.finish_send(tok)
                            }
                            fn begin_recv(&mut self, s: CardRank, d: CardSpan, t: super::super::transport::TransferTag, b: BorderBank) -> Result<super::super::transport::AsyncTransferToken, String> {
                                self.inner.begin_recv(s, d, t, b)
                            }
                            fn finish_recv(&mut self, tok: super::super::transport::AsyncTransferToken) -> Result<HopTiming, String> {
                                self.inner.finish_recv(tok)
                            }
                            fn poll_transfer(&mut self, tok: super::super::transport::AsyncTransferToken) -> Result<bool, String> {
                                self.inner.poll_transfer(tok)
                            }
                            fn abort(&self) { self.inner.abort() }
                            fn close(&mut self) -> Result<(), String> {
                                let res = self.inner.close();
                                *self.stats_out.lock().unwrap() = self.inner.stats();
                                self.inflight_at_close.store(self.inner.inflight_count(), Ordering::Release);
                                res
                            }
                        }
                        let inner = ScaleUpRoceTransport::new(
                            CardRank(rank),
                            &rep,
                            true,
                            true,
                            Duration::from_secs(10),
                            fab.endpoint(rank),
                        )?;
                        let t = RecordingRoce {
                            inner,
                            stats_out: rs_out,
                            inflight_at_close: Arc::new(AtomicUsize::new(999)),
                        };
                        serve_card_worker(&mut child_sock, &open, "parity-roce", backend, t)
                    }
                }
            });
            launched.push((spec, parent_sock, WorkerHandle::Thread(Some(handle))));
        }

        let mut cluster =
            CardCluster::start_with(launched, all_rings, Teardown::default(), Duration::from_secs(10))
                .unwrap();

        // Pipeline 6 wide >4 MiB tiles (lane 0) concurrently across all 4 cards via `pump_card`,
        // interleaved with 4 small <=4 MiB decode steps (lane 1) that overtake via `TileBreak`,
        // followed by rollback/checkpoint/reset barriers and 2 more synchronous steps.
        let (mut tile_outputs, mut step_outputs): (
            Vec<(u64, Option<i32>, Vec<u32>)>,
            Vec<(u64, Vec<i32>, Vec<u32>)>,
        ) = {
            let mut tx_channels = Vec::with_capacity(n);
            let mut rx_channels = Vec::with_capacity(n);
            for _ in 0..n {
                let (tx, rx) = std::sync::mpsc::channel::<WorkerCmd>();
                tx_channels.push(tx);
                rx_channels.push(rx);
            }
            // Enqueue 6 back-to-back wide tiles (130 rows = 4.06 MiB -> NicWtd!) + 4 decode steps
            // (2 rows = 64 KiB -> NicRawDb!) on lane 1 so double-buffered TX/RX overlap runs hot!
            let mut seq = 1u64;
            for t_idx in 0..6usize {
                let tile_seq = seq;
                seq += 1;
                let toks: Vec<i32> = (0..TILE_ROWS as usize)
                    .map(|i| (t_idx as i32) * 1000 + (i as i32) * 3 + 11)
                    .collect();
                for rank in 0..n {
                    tx_channels[rank]
                        .send(WorkerCmd::RunTile {
                            step_seq: tile_seq,
                            input_tokens: if rank == 0 { toks.clone() } else { Vec::new() },
                            tile: TileArgs {
                                lane: 0,
                                start_pos: (t_idx as u64) * u64::from(TILE_ROWS),
                                active_rows: TILE_ROWS,
                                tile_rows: TILE_ROWS,
                            },
                            want_logits: rank + 1 == n,
                        })
                        .unwrap();
                }
                if t_idx < 4 {
                    let step_seq = seq;
                    seq += 1;
                    let stoks = vec![500 + t_idx as i32 * 17, 700 + t_idx as i32 * 23];
                    for rank in 0..n {
                        tx_channels[rank]
                            .send(WorkerCmd::RunStep {
                                step_seq,
                                input_tokens: if rank == 0 { stoks.clone() } else { Vec::new() },
                                slices: vec![LaneStepSlice {
                                    lane: 1,
                                    row_offset: 0,
                                    row_count: STEP_ROWS,
                                    start_pos: (t_idx as u64) * u64::from(STEP_ROWS),
                                }],
                                snapshot_for_rollback: t_idx % 2 == 1,
                                scores: if rank + 1 == n { Scores::Rows } else { Scores::None },
                            })
                            .unwrap();
                    }
                }
            }
            drop(tx_channels);

            let collected_tiles = Arc::new(std::sync::Mutex::new(Vec::new()));
            let collected_steps = Arc::new(std::sync::Mutex::new(Vec::new()));
            let pump_err = Arc::new(std::sync::Mutex::new(None::<String>));
            let live_ref = Arc::clone(&cluster.live);

            std::thread::scope(|sc| {
                for (m, rx) in cluster.members.iter().zip(rx_channels) {
                    let rank = m.spec.rank;
                    let sock = &m.sock;
                    let live = &*live_ref;
                    let ct = Arc::clone(&collected_tiles);
                    let cs = Arc::clone(&collected_steps);
                    let pe = Arc::clone(&pump_err);
                    sc.spawn(move || {
                        pump_card(
                            sock,
                            (live, rank),
                            rx,
                            |cmd| cmd.clone(),
                            |rep, _| {
                                if rank + 1 == n {
                                    match rep {
                                        WorkerReply::TileDone {
                                            step_seq,
                                            output_token,
                                            logits_f32,
                                            ..
                                        } => {
                                            let bits: Vec<u32> =
                                                logits_f32.iter().map(|v| v.to_bits()).collect();
                                            ct.lock().unwrap().push((step_seq, output_token, bits));
                                        }
                                        WorkerReply::StepDone {
                                            step_seq,
                                            output_tokens,
                                            logits_f32,
                                            ..
                                        } => {
                                            let bits: Vec<u32> =
                                                logits_f32.iter().map(|v| v.to_bits()).collect();
                                            cs.lock().unwrap().push((step_seq, output_tokens, bits));
                                        }
                                        _ => {}
                                    }
                                }
                                true
                            },
                            |e| {
                                pe.lock().unwrap().get_or_insert(e);
                            },
                        );
                    });
                }
            });
            if let Some(e) = pump_err.lock().unwrap().take() {
                panic!("pump_card failed in parity test: {e}");
            }
            let tiles = collected_tiles.lock().unwrap().clone();
            let steps = collected_steps.lock().unwrap().clone();
            (tiles, steps)
        };
        tile_outputs.sort_by_key(|(seq, _, _)| *seq);
        step_outputs.sort_by_key(|(seq, _, _)| *seq);

        // Exercise barrier commands (checkpoint, rollback, reset) followed by one final sync step.
        cluster.save_lane_checkpoint(0, 0).unwrap();
        cluster.rollback_lane(1, 4).unwrap();
        cluster.restore_lane_checkpoint(0, 0).unwrap();
        cluster.reset_lane(0).unwrap();
        let (final_step, final_logits) = cluster
            .run_step_with_logits(
                900,
                &[42_001],
                &[LaneStepSlice { lane: 0, row_offset: 0, row_count: 1, start_pos: 0 }],
                false,
                true,
            )
            .unwrap();
        step_outputs.push((
            final_step.step_seq,
            final_step.output_tokens,
            final_logits.iter().map(|v| v.to_bits()).collect(),
        ));

        cluster.close_all().unwrap();
        assert_eq!(closed_counter.load(Ordering::Acquire), n);

        WorkloadResult {
            tile_outputs,
            step_outputs,
            rx_hits: rx_hits.iter().map(|m| *m.lock().unwrap()).collect(),
            tx_hits: tx_hits.iter().map(|m| *m.lock().unwrap()).collect(),
            roce_stats: roce_stats_out.iter().map(|m| *m.lock().unwrap()).collect(),
        }
    };

    let sync_res = run_mode(Mode::SyncHost);
    let async_host_res = run_mode(Mode::AsyncHost);
    let async_roce_res = run_mode(Mode::AsyncRoce);

    // 1. Strict 0-bit difference across all tiles, interleaved steps, and post-barrier steps!
    assert_eq!(sync_res.tile_outputs.len(), 6);
    assert_eq!(sync_res.step_outputs.len(), 5);
    assert_eq!(async_host_res.tile_outputs, sync_res.tile_outputs, "AsyncHost tiles diverged from SyncHost");
    assert_eq!(async_host_res.step_outputs, sync_res.step_outputs, "AsyncHost steps diverged from SyncHost");
    assert_eq!(async_roce_res.tile_outputs, sync_res.tile_outputs, "AsyncRoce tiles diverged from SyncHost");
    assert_eq!(async_roce_res.step_outputs, sync_res.step_outputs, "AsyncRoce steps diverged from SyncHost");

    // 2. Both Bank 0 and Bank 1 were genuinely exercised on every active RX/TX rank!
    for (label, res) in [("AsyncHost", &async_host_res), ("AsyncRoce", &async_roce_res)] {
        for rank in 0..4 {
            if rank > 0 {
                assert!(
                    res.rx_hits[rank][0] > 0 && res.rx_hits[rank][1] > 0,
                    "{label} rank {rank} did not exercise both RX banks: {:?}",
                    res.rx_hits[rank]
                );
            }
            if rank < 3 {
                assert!(
                    res.tx_hits[rank][0] > 0 && res.tx_hits[rank][1] > 0,
                    "{label} rank {rank} did not exercise both TX banks: {:?}",
                    res.tx_hits[rank]
                );
            }
        }
    }

    // 3. ScaleUpRoceTransport dispatched BOTH NicWtd (6 >4 MiB tiles) AND NicRawDb (5 <=4 MiB steps)!
    for rank in 0..4 {
        let st = async_roce_res.roce_stats[rank];
        if rank < 3 {
            assert_eq!(st.wtd_sends, 6, "rank {rank} expected 6 NicWtd tile sends, got {st:?}");
            assert_eq!(st.rawdb_sends, 5, "rank {rank} expected 5 NicRawDb step sends, got {st:?}");
        }
        if rank > 0 {
            assert_eq!(st.wtd_recvs, 6, "rank {rank} expected 6 NicWtd tile recvs, got {st:?}");
            assert_eq!(st.rawdb_recvs, 5, "rank {rank} expected 5 NicRawDb step recvs, got {st:?}");
        }
    }
}

#[test]
fn four_stage_async_roce_bitflip_fails_closed_and_drains_all_four_workers() {
    use super::super::transport::{
        validate_scale_up_roce_admission, BorderBank, MockScaleUpFabric, RoceDispatchPolicy,
        ScaleUpFirmwareAuth, ScaleUpRoceTransport, NIC_WTD_AUTH_MAGIC, NIC_WTD_MIN_ABI_VERSION,
        NIC_WTD_REQUIRED_CAPS,
    };

    const ROW_BYTES: usize = 4096;
    const BASE_BANK: u64 = HBM_BASE + HBM_GUARD_BYTES + (64 << 20);
    let mods = [Some(0u8), Some(1), Some(2), Some(3)];
    let addrs = parse_pci_list("43:00.0,44:00.0,19:00.0,1a:00.0").unwrap();
    let valid_auth = ScaleUpFirmwareAuth {
        magic: NIC_WTD_AUTH_MAGIC,
        abi_version: NIC_WTD_MIN_ABI_VERSION,
        capability_bits: NIC_WTD_REQUIRED_CAPS,
        readback_sha384: [0x77; 48],
        readback_matched: true,
    };
    let rep = validate_scale_up_roce_admission(
        TransportKind::NicRawDb,
        true,
        RoceDispatchPolicy::AutoByPayload,
        &mods,
        8,
        Some(&valid_auth),
    )
    .unwrap();
    let fabric = MockScaleUpFabric::new(Duration::from_micros(50));
    for rank in 0..4 {
        fabric.register_hbm(rank, 1, ROW_BYTES * 8);
        for bank in [BorderBank::ZERO, BorderBank::ONE] {
            let t_off = (bank.index() * ROW_BYTES) as u64;
            let s_off = ((2 + bank.index()) * ROW_BYTES) as u64;
            fabric.register_rx_anchor(rank, bank, false, BASE_BANK + t_off, 1, t_off);
            fabric.register_rx_anchor(rank, bank, true, BASE_BANK + s_off, 1, s_off);
        }
    }
    // Inject a 1-bit wire corruption on hop 1 -> 2 for step_seq 77!
    fabric.inject_bit_flip_once(1, 77);

    struct MiniRoceBackend {
        rank: usize,
        fabric: MockScaleUpFabric,
        closed_counter: Arc<AtomicUsize>,
        drained: bool,
    }
    impl CardStageBackend for MiniRoceBackend {
        fn hbm_used_bytes(&self) -> u64 { 1 << 20 }
        fn border_buffers(&self) -> usize { 2 }
        fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
            CardSpan::checked_hbm(BASE_BANK, 1, 0, rows as u64 * ROW_BYTES as u64)
        }
        fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
            CardSpan::checked_hbm(BASE_BANK + (4 * ROW_BYTES) as u64, 1, (4 * ROW_BYTES) as u64, rows as u64 * ROW_BYTES as u64)
        }
        fn step_rx_span_bank(&self, bank: BorderBank, rows: u32) -> Result<CardSpan, String> {
            let off = ((2 + bank.index()) * ROW_BYTES) as u64;
            CardSpan::checked_hbm(BASE_BANK + off, 1, off, rows as u64 * ROW_BYTES as u64)
        }
        fn step_tx_span_bank(&self, bank: BorderBank, rows: u32) -> Result<CardSpan, String> {
            let off = ((6 + bank.index()) * ROW_BYTES) as u64;
            CardSpan::checked_hbm(BASE_BANK + off, 1, off, rows as u64 * ROW_BYTES as u64)
        }
        fn exec_step(&mut self, _: &[i32], _: &[LaneStepSlice], _: bool) -> Result<Vec<i32>, String> {
            self.fabric.write_hbm(self.rank, 1, 6 * ROW_BYTES, &[0x55u8; ROW_BYTES]);
            Ok(if self.rank == 3 { vec![1] } else { Vec::new() })
        }
        fn exec_tile(&mut self, _: &[i32], _: TileArgs) -> Result<Option<i32>, String> { Ok(None) }
        fn reset_lane(&mut self, _: usize) -> Result<(), String> { Ok(()) }
        fn rollback_lane(&mut self, _: usize, _: u64) -> Result<(), String> { Ok(()) }
        fn drain_and_close(&mut self) -> Result<(), String> {
            if !self.drained {
                self.drained = true;
                self.closed_counter.fetch_add(1, Ordering::AcqRel);
            }
            Ok(())
        }
    }

    let closed = Arc::new(AtomicUsize::new(0));
    let mut launched = Vec::with_capacity(4);
    for (rank, pci) in addrs.into_iter().enumerate() {
        let (ps, mut cs) = UnixStream::pair().unwrap();
        let spec = WorkerOpenSpec {
            rank,
            world_size: 4,
            pci,
            accel_index: rank as u32,
            module_id: mods[rank],
            block_start: rank * 10,
            block_end: (rank + 1) * 10,
            has_embedding: rank == 0,
            has_vision: false,
            has_final_head: rank == 3,
            has_drafter: false,
            max_ctx: 4096,
            lanes: 1,
            max_step_rows: 1,
            tile_rows: 1,
            border_token_bytes: ROW_BYTES as u64,
            planned_hbm_bytes: 1 << 20,
            transport_kind: TransportKind::NicRawDb,
            allow_network_firmware: true,
            ring_slots: 2,
            max_slot_bytes: ROW_BYTES,
            kv_format_tag: CACHE_FMT_DEFAULT,
            indexer_format_tag: CACHE_FMT_DEFAULT,
            vision_max_patches: 0,
            model_dir: PathBuf::from("/model"),
            kernels_dir: PathBuf::from("/kernels"),
        };
        let fab = fabric.clone();
        let r = rep.clone();
        let cc = Arc::clone(&closed);
        let h = std::thread::spawn(move || {
            let open = read_open_spec(&mut cs).map_err(|e| e.to_string())?;
            let t = ScaleUpRoceTransport::new(
                CardRank(rank),
                &r,
                true,
                true,
                Duration::from_secs(2),
                fab.endpoint(rank),
            )?;
            let b = MiniRoceBackend { rank, fabric: fab, closed_counter: cc, drained: false };
            serve_card_worker(&mut cs, &open, "roce-fault", b, t)
        });
        launched.push((spec, ps, WorkerHandle::Thread(Some(h))));
    }

    let mut cluster =
        CardCluster::start_with(launched, Vec::new(), Teardown::default(), Duration::from_secs(5))
            .unwrap();
    let err = cluster
        .run_step(77, &[1], &[LaneStepSlice { lane: 0, row_offset: 0, row_count: 1, start_pos: 0 }], false)
        .unwrap_err();
    assert!(
        err.contains("integrity checksum mismatch") || err.contains("aborted"),
        "expected fail-closed integrity refusal, got: {err}"
    );
    assert!(!cluster.is_healthy());
    assert_eq!(closed.load(Ordering::Acquire), 4, "all 4 workers must drain and close on bit-flip fault");
}

/// A send that needs a few looks before it is done, beside a tile whose input is still on the card
/// before: the reply of the sent tile goes out before the wait is used to prepare the next one. A preparation that left something on the
/// card ends the worker: the tile never runs, and the card closes once.
#[test]
fn a_reply_waiting_for_its_send_goes_before_a_preparation() {
    use super::super::transport::{
        AsyncTransferToken, BorderBank, CardTransport, HopTiming, TransferTag, TransportKind,
    };
    use std::sync::Mutex;

    type Log = Arc<Mutex<Vec<String>>>;
    const SENT_AFTER_LOOKS: usize = 3;

    const LEFT: &str = "program 3 busy";
    struct Backend(Log, bool);
    impl CardStageBackend for Backend {
        fn hbm_used_bytes(&self) -> u64 {
            0
        }
        fn border_buffers(&self) -> usize {
            2
        }
        fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
            CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES, 0, 0, u64::from(rows) * 128)
        }
        fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
            self.rx_span(rows)
        }
        fn exec_step(&mut self, _: &[i32], _: &[LaneStepSlice], _: bool) -> Result<Vec<i32>, String> {
            Err("no steps here".into())
        }
        fn exec_tile(&mut self, _: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
            self.0.lock().unwrap().push(format!("run {}", tile.start_pos));
            // Long enough for the next tile to reach the inbox, which is what defers the reply.
            std::thread::sleep(Duration::from_millis(50));
            Ok(None)
        }
        fn prepare_ahead(&mut self, cmd: &WorkerCmd) -> Result<(), String> {
            self.0.lock().unwrap().push(format!("prepare {}", cmd.step_seq().unwrap()));
            if self.1 { Err(LEFT.into()) } else { Ok(()) }
        }
        fn reset_lane(&mut self, _: usize) -> Result<(), String> {
            Ok(())
        }
        fn rollback_lane(&mut self, _: usize, _: u64) -> Result<(), String> {
            Ok(())
        }
        fn drain_and_close(&mut self) -> Result<(), String> {
            self.0.lock().unwrap().push("close".into());
            Ok(())
        }
    }

    struct SlowSend {
        log: Log,
        looks: usize,
    }
    impl SlowSend {
        fn token(peer: CardRank, span: CardSpan, tag: TransferTag, bank: BorderBank, is_send: bool) -> AsyncTransferToken {
            AsyncTransferToken { id: tag.step_seq, peer, tag, bank, bytes: span.bytes, is_send, way: TransportKind::HostMemory }
        }
    }
    impl CardTransport for SlowSend {
        fn kind(&self) -> TransportKind {
            TransportKind::HostMemory
        }
        fn rank(&self) -> CardRank {
            CardRank(1)
        }
        fn world_size(&self) -> usize {
            3
        }
        fn send(&mut self, _: CardRank, _: CardSpan, _: TransferTag) -> Result<HopTiming, String> {
            Err("sends begin and finish here".into())
        }
        fn recv(&mut self, _: CardRank, _: CardSpan, _: TransferTag) -> Result<HopTiming, String> {
            Err("receives begin and finish here".into())
        }
        /// The second tile arrives once it was prepared.
        fn ready(&self, _: CardRank, tag: TransferTag) -> Result<bool, String> {
            Ok(tag.step_seq == 1 || self.log.lock().unwrap().iter().any(|e| e == "prepare 2"))
        }
        fn supports_async_borders(&self) -> bool {
            true
        }
        fn supports_tile_rx_prefetch(&self) -> bool {
            false
        }
        fn begin_send(&mut self, to: CardRank, src: CardSpan, tag: TransferTag, bank: BorderBank) -> Result<AsyncTransferToken, String> {
            self.looks = 0;
            Ok(Self::token(to, src, tag, bank, true))
        }
        fn finish_send(&mut self, token: AsyncTransferToken) -> Result<HopTiming, String> {
            self.log.lock().unwrap().push(format!("sent {}", token.tag.step_seq));
            Ok(HopTiming::default())
        }
        fn begin_recv(&mut self, from: CardRank, dst: CardSpan, tag: TransferTag, bank: BorderBank) -> Result<AsyncTransferToken, String> {
            Ok(Self::token(from, dst, tag, bank, false))
        }
        fn finish_recv(&mut self, _: AsyncTransferToken) -> Result<HopTiming, String> {
            Ok(HopTiming::default())
        }
        fn poll_transfer(&mut self, _: AsyncTransferToken) -> Result<bool, String> {
            self.looks += 1;
            Ok(self.looks >= SENT_AFTER_LOOKS)
        }
        fn abort(&self) {}
        fn close(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    let spec = WorkerOpenSpec {
        rank: 1,
        world_size: 3,
        pci: parse_pci_list("43:00.0").unwrap().remove(0),
        accel_index: 0,
        module_id: None,
        block_start: 0,
        block_end: 1,
        has_embedding: false,
        has_vision: false,
        has_final_head: false,
        has_drafter: false,
        max_ctx: 8192,
        lanes: 1,
        max_step_rows: 4,
        tile_rows: 4,
        border_token_bytes: 128,
        planned_hbm_bytes: 0,
        transport_kind: TransportKind::HostMemory,
        allow_network_firmware: false,
        ring_slots: 2,
        max_slot_bytes: 4096,
        kv_format_tag: CACHE_FMT_DEFAULT,
        indexer_format_tag: CACHE_FMT_DEFAULT,
        vision_max_patches: 0,
        model_dir: PathBuf::from("/model"),
        kernels_dir: PathBuf::from("/kernels"),
    };
    for fails in [false, true] {
        let (mut parent, mut child) = UnixStream::pair().unwrap();
        parent.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        for seq in [1u64, 2] {
            let tile = TileArgs { lane: 0, start_pos: (seq - 1) * 4, active_rows: 4, tile_rows: 4 };
            write_cmd(&mut parent, &WorkerCmd::RunTile { step_seq: seq, input_tokens: Vec::new(), tile, want_logits: false }).unwrap();
        }
        if !fails {
            write_cmd(&mut parent, &WorkerCmd::Close).unwrap();
        }
        let log = Log::default();
        let (backend, hops) = (Backend(Arc::clone(&log), fails), SlowSend { log: Arc::clone(&log), looks: 0 });
        let spec = spec.clone();
        let worker = std::thread::spawn(move || serve_card_worker(&mut child, &spec, "pending-send", backend, hops));
        let (mut done, mut told) = (Vec::new(), None);
        loop {
            match read_reply(&mut parent).unwrap() {
                WorkerReply::TileDone { step_seq, .. } => done.push(step_seq),
                WorkerReply::Closed => break,
                WorkerReply::Error(e) => {
                    told = Some(e);
                    break;
                }
                _ => {}
            }
        }
        let ended = worker.join().unwrap();
        let log = log.lock().unwrap();
        if fails {
            // (its card closed whole, so the worker itself ends well; the coordinator has the error)
            assert!(told.unwrap().contains(LEFT));
            assert_eq!(ended, Ok(()));
            assert_eq!(done, [1]);
            assert_eq!(log[..], ["run 0", "sent 1", "prepare 2", "close"], "{log:?}");
        } else {
            assert_eq!((told, ended), (None, Ok(())));
            assert_eq!(done, [1, 2]);
            assert_eq!(log[..4], ["run 0", "sent 1", "prepare 2", "run 4"], "{log:?}");
        }
    }
}

#[test]
fn draft_batches_preserve_lane_inputs_and_short_eos_outputs() {
    let requests: Vec<_> = (0..MAX_DRAFT_BATCH).map(|lane| DraftRequest {
        lane,
        prime_tokens: vec![lane as i32; lane % 4],
        anchor_pos: if lane % 2 == 0 { 8_192 } else { 262_144 },
        anchor_token: 42 + lane as i32,
        depth: 3,
        eos_tokens: vec![1, 2 + lane as i32],
        sample: DraftSampleSpec::from_gen_params(&crate::engine::GenParams {
            temperature: if lane % 2 == 0 { 0.0 } else { 0.8 },
            seed: 12 + lane as u64,
            ..Default::default()
        }),
    }).collect();
    for width in [0, 1, 2, 4, 5, 8, 16, 32, MAX_DRAFT_BATCH, MAX_DRAFT_BATCH + 1] {
        let cmd = WorkerCmd::MtpDraftBatch {
            step_seq: 51,
            requests: requests.iter().cloned().cycle().take(width).collect(),
        };
        let mut wire = Vec::new();
        if !(2..=MAX_DRAFT_BATCH).contains(&width) {
            assert!(write_cmd(&mut wire, &cmd).is_err());
            wire.extend_from_slice(&(width as u32).to_le_bytes());
            assert_eq!(read_cmd(&mut wire.as_slice()).unwrap_err().kind(), std::io::ErrorKind::InvalidData);
        } else {
            write_cmd(&mut wire, &cmd).unwrap();
            assert_eq!(read_cmd(&mut wire.as_slice()).unwrap(), cmd);
        }
    }
    let reply = WorkerReply::DraftBatchDone {
        step_seq: 51, drafts: vec![vec![21, 16, 9], vec![1], vec![]], compute_us: 3.5, counts: None,
    };
    let mut wire = Vec::new();
    write_reply(&mut wire, &reply).unwrap();
    assert_eq!(read_reply(&mut wire.as_slice()).unwrap(), reply);
}

#[test]
fn prefix_frames_are_bounded_in_both_directions_and_keep_stage_order() {
    for op in [PrefixOp::Layout, PrefixOp::Measure, PrefixOp::Read { offset: 0 },
        PrefixOp::Delta { base: 16, shifted: 15, offset: None },
        PrefixOp::Delta { base: 16, shifted: 15, offset: Some(0) },
        PrefixOp::Write { offset: 0, total: 4, bytes: vec![1, 2, 3, 4].into() }] {
        let cmd = WorkerCmd::Prefix {
            step_seq: 13, epoch: u64::MAX, part: PrefixPart { lane: 3, pos: 32768, valid: 32767, op },
        };
        let mut raw = Vec::new();
        write_cmd(&mut raw, &cmd).unwrap();
        assert_eq!(read_cmd(&mut raw.as_slice()).unwrap(), cmd);
        assert_eq!(cmd.step_seq(), Some(13));
        assert!(cmd.shares_lane(&WorkerCmd::ResetLane { lane: 3 }));
        assert!(!cmd.shares_lane(&WorkerCmd::ResetLane { lane: 1 }));
        if matches!(cmd, WorkerCmd::Prefix { part: PrefixPart { op: PrefixOp::Write { .. }, .. }, .. }) {
            let at = raw.len() - 8;
            raw[at..at+4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert_eq!(read_cmd(&mut raw.as_slice()).unwrap_err().kind(), std::io::ErrorKind::InvalidData);
        }
    }
    let rep = WorkerReply::Prefix {
        step_seq: 14, epoch: u64::MAX, rank: 3, data: PrefixData { total: 4, rows_bytes: 0, bytes: vec![1,2,3,4] },
    };
    let mut raw = Vec::new();
    write_reply(&mut raw, &rep).unwrap();
    assert_eq!(read_reply(&mut raw.as_slice()).unwrap(), rep);
    let at = raw.len() - 8;
    raw[at..at+4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(read_reply(&mut raw.as_slice()).unwrap_err().kind(), std::io::ErrorKind::InvalidData);
}
