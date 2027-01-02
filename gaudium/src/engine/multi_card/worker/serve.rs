//! The loop of one card worker, and what a family must provide for its stage ([`CardStageBackend`]).

mod async_borders;

use super::{PrefixPart, PrefixData, PrefixOp, PREFIX_CHUNK};
use super::super::ahead::Ahead;
use super::super::lane_spread::LaneSpread;
use super::super::describe::{LaneStepSlice, TileArgs};
use super::super::telemetry::CardLog;
use super::super::transport::{
    AsyncTransferToken, BorderBank, CardRank, CardSpan, CardTransport, TransferKind, TransferTag,
};
use super::wire_cmd::{read_cmd, write_reply};
use super::{DraftRequest, DraftSampleSpec, Scores, StepOutput, WorkerCmd, WorkerOpenSpec, WorkerReply};
use async_borders::{AsyncBorders, PendingAsyncTx};
use crate::engine::{direct_close::both, direct_owner::load_failed};
use crate::live_report::LiveReporter;
use std::collections::VecDeque;
use std::io;
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Per-card stage execution backend trait + worker event loop.
// ---------------------------------------------------------------------------

/// Hardware/runtime operations executed inside one card worker.
///
/// Implemented by the Direct-SCAL stage runtime on real cards and by deterministic mocks in
/// host tests. Every exit path calls `drain_and_close()` before the worker exits.
pub trait CardStageBackend {
    /// One operation of the Rapid runner: its answer and the scores it asked for.
    #[cfg(feature = "rapid-stage")]
    fn rapid(&mut self, _: &str) -> Result<(String, Vec<f32>), String> {
        Err("not a Rapid worker".into())
    }

    fn observe(&mut self, _lane: usize, _request: u64, _event: super::Observation) -> Result<Vec<u8>, String> {
        Err("stage does not support committed observations".into())
    }

    /// Entries resident immediately after startup, before the first request.
    fn prewarm_compiled_entries(&self) -> u64 { 0 }

    fn prefix_part(&mut self, _part: PrefixPart) -> Result<PrefixData, String> {
        Err("stage does not support host prefix copies".into())
    }

    /// Bytes of HBM resident on this card after load.
    fn hbm_used_bytes(&self) -> u64;

    /// Stream input/output spans on this card for `rows` tokens.
    fn rx_span(&self, rows: u32) -> Result<CardSpan, String>;
    fn tx_span(&self, rows: u32) -> Result<CardSpan, String>;

    /// The same for writing steps. A card that lets steps in between the programs of a tile keeps
    /// these two apart from [`Self::rx_span`] and [`Self::tx_span`].
    fn step_rx_span(&self, rows: u32) -> Result<CardSpan, String> {
        self.rx_span(rows)
    }
    fn step_tx_span(&self, rows: u32) -> Result<CardSpan, String> {
        self.tx_span(rows)
    }

    /// Number of ping-pong border banks per direction (`1` = synchronous single border,
    /// `2` = double-buffered async `begin_send`/`begin_recv` overlap across banks `0` and `1`).
    fn border_buffers(&self) -> usize {
        1
    }

    /// Tile RX span for border bank `bank` (`0` or `1`). Defaults to [`Self::rx_span`].
    fn rx_span_bank(&self, _bank: BorderBank, rows: u32) -> Result<CardSpan, String> {
        self.rx_span(rows)
    }

    /// Tile TX span for border bank `bank` (`0` or `1`). Defaults to [`Self::tx_span`].
    fn tx_span_bank(&self, _bank: BorderBank, rows: u32) -> Result<CardSpan, String> {
        self.tx_span(rows)
    }

    /// Writing-step RX span for border bank `bank` (`0` or `1`). Defaults to [`Self::step_rx_span`].
    fn step_rx_span_bank(&self, _bank: BorderBank, rows: u32) -> Result<CardSpan, String> {
        self.step_rx_span(rows)
    }

    /// Writing-step TX span for border bank `bank` (`0` or `1`). Defaults to [`Self::step_tx_span`].
    fn step_tx_span_bank(&self, _bank: BorderBank, rows: u32) -> Result<CardSpan, String> {
        self.step_tx_span(rows)
    }

    /// Stages received bytes from transport border `bank` into the stage compute RX border before
    /// execution (on-card eDMA on `DirectStageBackend`; no-op when compute reads the bank directly).
    fn stage_rx_from_bank(
        &mut self,
        _bank: BorderBank,
        _rows: u32,
        _is_step: bool,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Stages computed output bytes from the stage compute TX border into transport border `bank`
    /// before `begin_send` (on-card eDMA on `DirectStageBackend`; no-op when compute writes the bank directly).
    fn stage_tx_to_bank(
        &mut self,
        _bank: BorderBank,
        _rows: u32,
        _is_step: bool,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Executes this card's contiguous block range (`block_start..block_end`, plus embedding on
    /// rank 0 and head/sampling on rank N-1) for one decode/verify step.
    /// Returns sampled tokens on the last stage (empty on earlier stages).
    fn exec_step(
        &mut self,
        input_tokens: &[i32],
        slices: &[LaneStepSlice],
        snapshot_for_rollback: bool,
    ) -> Result<Vec<i32>, String>;

    /// Like [`Self::exec_step`], optionally returning full FP32 logits `[rows * vocab]` on rank
    /// `N - 1` when `want_logits` is true (default delegates to `exec_step` with empty logits).
    fn exec_step_with_logits(
        &mut self,
        input_tokens: &[i32],
        slices: &[LaneStepSlice],
        snapshot_for_rollback: bool,
        _want_logits: bool,
    ) -> Result<(Vec<i32>, Vec<f32>), String> {
        Ok((self.exec_step(input_tokens, slices, snapshot_for_rollback)?, Vec::new()))
    }

    /// Like [`Self::exec_step`], with what `scores` asks of the last stage.
    fn exec_step_scored(
        &mut self,
        input_tokens: &[i32],
        slices: &[LaneStepSlice],
        snapshot_for_rollback: bool,
        scores: Scores,
    ) -> Result<StepOutput, String> {
        let (tokens, logits_f32) = self.exec_step_with_logits(
            input_tokens, slices, snapshot_for_rollback, scores != Scores::None,
        )?;
        Ok(StepOutput { tokens, logits_f32, lists: Vec::new() })
    }

    /// The BF16 scores of rows of the last step of `lane`, whose lists it returned.
    fn read_scores(&mut self, lane: usize, _first: u32, _rows: u32) -> Result<Vec<u16>, String> {
        Err(format!("no scores of lane {lane} are kept here"))
    }

    /// Executes this card's contiguous block range for one wide prefill tile.
    /// Returns an optional first-token prediction on the last stage when this tile ends a prompt.
    fn exec_tile(
        &mut self,
        input_tokens: &[i32],
        tile: TileArgs,
    ) -> Result<Option<i32>, String>;

    /// Like [`Self::exec_tile`], optionally returning last-row FP32 logits `[vocab]` on rank
    /// `N - 1` when `want_logits` is true.
    fn exec_tile_with_logits(
        &mut self,
        input_tokens: &[i32],
        tile: TileArgs,
        _want_logits: bool,
    ) -> Result<(Option<i32>, Vec<f32>), String> {
        Ok((self.exec_tile(input_tokens, tile)?, Vec::new()))
    }

    /// Like [`Self::exec_tile_with_logits`], and calls `between` where a writing step may run.
    /// The default never does, which keeps a tile whole.
    fn exec_tile_with_breaks(
        &mut self,
        input_tokens: &[i32],
        tile: TileArgs,
        want_logits: bool,
        _between: &mut dyn TileBreak<Self>,
    ) -> Result<(Option<i32>, Vec<f32>), String>
    where
        Self: Sized,
    {
        self.exec_tile_with_logits(input_tokens, tile, want_logits)
    }

    /// Prepares the programs `cmd` will run, while its input is still on the card before this one.
    ///
    /// The worker calls it at most once for each command, with nothing running on the card and every
    /// earlier command of that lane done. It must leave no trace a result depends on: running `cmd`
    /// without it gives the same output. A backend whose preparation fails here drops the error,
    /// since running `cmd` meets it again and reports it. An error it returns ends the worker: something
    /// could not be released, which no later command would meet.
    fn prepare_ahead(&mut self, _cmd: &WorkerCmd) -> Result<(), String> {
        Ok(())
    }

    /// Primes newly committed tokens into the built-in MTP block on rank `N - 1` and proposes up
    /// to `depth` draft tokens locally on that card (no-op on earlier stages / mocks).
    fn mtp_draft(
        &mut self,
        _lane: usize,
        _prime_tokens: &[i32],
        _anchor_pos: u64,
        _anchor_token: i32,
        _depth: usize,
        _eos_tokens: &[i32],
        _sample: Option<DraftSampleSpec>,
    ) -> Result<Vec<i32>, String> {
        Ok(Vec::new())
    }

    /// One result per request, in order. Backends without a shared program run each lane.
    fn mtp_draft_batch(&mut self, requests: &[DraftRequest]) -> Result<Vec<Vec<i32>>, String> {
        requests.iter().map(|r| self.mtp_draft(
            r.lane, &r.prime_tokens, r.anchor_pos, r.anchor_token, r.depth, &r.eos_tokens, r.sample,
        )).collect()
    }

    /// Clears a lane's KV cache and recurrent state.
    fn reset_lane(&mut self, lane: usize) -> Result<(), String>;

    /// Rewinds a lane after partial speculative acceptance.
    fn rollback_lane(&mut self, lane: usize, accepted_pos: u64) -> Result<(), String>;

    /// Enables or disables reusable prepared-program decode caching (default no-op on mocks).
    fn set_decode_cache(&mut self, _enabled: bool) {}

    /// Stages precomputed BF16 soft-token embeddings (e.g. encoded vision tokens) for `positions`
    /// on stage 0 so prefill overrides `tok_embeddings[tok]` at those exact prompt indices.
    fn stage_soft_embeddings(
        &mut self,
        _lane: usize,
        _positions: &[u64],
        _hidden_bf16: &[u16],
    ) -> Result<(), String> {
        Ok(())
    }

    /// Saves a lane's recurrent/conv state at `pos` into host RAM (0 extra HBM) for prefix reuse.
    fn save_lane_checkpoint(&mut self, _lane: usize, _pos: u64) -> Result<(), String> {
        Ok(())
    }

    /// Restores a lane's recurrent/conv state previously saved at `pos` and rewinds cursor to `pos`.
    fn restore_lane_checkpoint(&mut self, _lane: usize, _pos: u64) -> Result<(), String> {
        Ok(())
    }

    /// Encodes one or more prepared images on this card's local vision tower into row-major BF16
    /// decoder embeddings (`[im.n_tokens() * dim]` per image).
    fn encode_images(
        &mut self,
        _images: &[crate::vision::PreparedImage],
    ) -> Result<Vec<Vec<u16>>, String> {
        Err("this card stage was loaded without a vision tower".into())
    }

    /// The reporter of this card, which the worker tells of the requests (a mock has none).
    fn live(&self) -> Option<&LiveReporter> {
        None
    }

    /// Drains all compute, H2D, and D2H queues and closes the card handle cleanly.
    /// Must be idempotent and safe to call even after a step error.
    fn drain_and_close(&mut self) -> Result<(), String>;
}

/// Work the running prompt tile lets in between two of its programs.
///
/// Whoever runs a tile calls [`Self::run_waiting`] wherever nothing of the tile lives outside its
/// own work memory and the lane's state. Both sides then stay exact: a writing step has work memory
/// and borders of its own (`step_rx_span`, `step_tx_span`) and never the lane of the tile.
pub trait TileBreak<B> {
    /// Whether somebody writes beside this tile right now. The tile is then worth cutting finer
    /// than its natural pieces; a reader alone keeps its long launches.
    fn wanted(&mut self) -> bool;
    /// Runs every writing step whose input is here.
    fn run_waiting(&mut self, backend: &mut B) -> Result<(), String>;
}

/// A tile that nothing may interrupt.
pub struct NoBreak;

impl<B> TileBreak<B> for NoBreak {
    fn wanted(&mut self) -> bool {
        false
    }
    fn run_waiting(&mut self, _backend: &mut B) -> Result<(), String> {
        Ok(())
    }
}

/// How long after the last writing step a tile is still cut finely.
const WRITER_PRESENT: Duration = Duration::from_millis(1_000);
/// How long a card waits for a neighbour's residual stream before it gives up.
const PEER_WAIT: Duration = Duration::from_secs(120);

impl WorkerCmd {
    fn is_on_lane(&self, lane: usize) -> bool {
        match self {
            Self::RunStep { slices, .. } => slices.iter().any(|s| s.lane == lane),
            Self::RunTile { tile, .. } => tile.lane == lane,
            Self::MtpDraftBatch { requests, .. } => requests.iter().any(|r| r.lane == lane),
            Self::MtpDraft { request: DraftRequest { lane: l, .. }, .. }
            | Self::Prefix { part: PrefixPart { lane: l, .. }, .. }
            | Self::ReadScores { lane: l, .. }
            | Self::ResetLane { lane: l }
            | Self::RollbackLane { lane: l, .. }
            | Self::StageSoftEmbeddings { lane: l, .. }
            | Self::SaveLaneCheckpoint { lane: l, .. }
            | Self::Observe { lane: l, .. }
            | Self::LaneNote { lane: l, .. }
            | Self::RestoreLaneCheckpoint { lane: l, .. } => *l == lane,
            // (a Rapid operation uses the whole card)
            #[cfg(feature = "rapid-stage")]
            Self::Rapid(_) => true,
            // (the vision tower's work memory was never checked against a half-read tile)
            Self::EncodeImages { .. } | Self::SetDecodeCache { .. } | Self::Close => true,
        }
    }

    pub(super) fn shares_lane(&self, other: &Self) -> bool {
        match self {
            Self::RunStep { slices, .. } => slices.iter().any(|s| other.is_on_lane(s.lane)),
            Self::MtpDraftBatch { requests, .. } => requests.iter().any(|r| other.is_on_lane(r.lane)),
            Self::RunTile { tile: TileArgs { lane, .. }, .. }
            | Self::MtpDraft { request: DraftRequest { lane, .. }, .. }
            | Self::Prefix { part: PrefixPart { lane, .. }, .. }
            | Self::ReadScores { lane, .. }
            | Self::ResetLane { lane }
            | Self::RollbackLane { lane, .. }
            | Self::StageSoftEmbeddings { lane, .. }
            | Self::SaveLaneCheckpoint { lane, .. }
            | Self::Observe { lane, .. }
            | Self::LaneNote { lane, .. }
            | Self::RestoreLaneCheckpoint { lane, .. } => other.is_on_lane(*lane),
            // (a Rapid operation uses the whole card)
            #[cfg(feature = "rapid-stage")]
            Self::Rapid(_) => true,
            // (the vision tower's work memory was never checked against a half-read tile)
            Self::EncodeImages { .. } | Self::SetDecodeCache { .. } | Self::Close => true,
        }
    }

    /// Sequence number of a command that is answered by number; the others are answered by `Ack`
    /// in the order they were sent.
    pub fn step_seq(&self) -> Option<u64> {
        match self {
            Self::RunStep { step_seq, .. }
            | Self::RunTile { step_seq, .. }
            | Self::Observe { step_seq, .. }
            | Self::Prefix { step_seq, .. }
            | Self::ReadScores { step_seq, .. }
            | Self::MtpDraftBatch { step_seq, .. }
            | Self::MtpDraft { step_seq, .. } => Some(*step_seq),
            _ => None,
        }
    }
}

impl WorkerReply {
    pub fn step_seq(&self) -> Option<u64> {
        match self {
            Self::StepDone { step_seq, .. }
            | Self::TileDone { step_seq, .. }
            | Self::Observed { step_seq, .. }
            | Self::Prefix { step_seq, .. }
            | Self::ScoresRead { step_seq, .. }
            | Self::DraftBatchDone { step_seq, .. }
            | Self::DraftDone { step_seq, .. } => Some(*step_seq),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct PrefixCursor {
    epoch: u64,
    pos: u64,
    valid: u64,
    upload: bool,
    parent: Option<(u64, u64)>,
    offset: u64,
}

impl PrefixCursor {
    // TODO(proof #1217): a continuation belongs to this lane's preceding frame and advances exactly one worker chunk.
    pub(super) fn check(previous: Option<Self>, epoch: u64, part: &PrefixPart) -> Result<Option<Self>, String> {
        let mut parent = None;
        let (upload, offset) = match &part.op {
            PrefixOp::Delta { base, shifted, offset } => {
                if *base >= part.pos || *shifted >= *base || *shifted > part.valid {
                    return Err("invalid prefix delta parent".into());
                }
                parent = Some((*base, *shifted));
                let Some(offset) = offset else { return Ok(None) };
                (false, *offset)
            }
            PrefixOp::Layout | PrefixOp::Measure => return Ok(None),
            PrefixOp::Read { offset } => (false, *offset),
            PrefixOp::Write { offset, bytes, total } => {
                if *offset >= *total || bytes.len() as u64 != (total - offset).min(PREFIX_CHUNK as u64) {
                    return Err("invalid stage prefix frame length".into());
                }
                (true, *offset)
            }
        };
        let cursor = Self { epoch, pos: part.pos, valid: part.valid, upload, parent, offset };
        if offset != 0 && previous != Some(cursor) {
            return Err("out-of-order stage prefix frame".into());
        }
        Ok(Some(cursor))
    }
}

/// Commands that reached a card and did not run yet: prompt tiles, and everything that may
/// overtake them.
// TODO(proof #1217): two commands on one lane, and two commands answered by `Ack`, leave
// the inbox in the order they came in.
pub(super) struct Inbox {
    pub(super) rx: std::sync::mpsc::Receiver<io::Result<WorkerCmd>>,
    pub(super) spread: LaneSpread,
    pub(super) steps_in_a_row: u32,
    pub(super) steps: VecDeque<WorkerCmd>,
    pub(super) tiles: VecDeque<WorkerCmd>,
    pub(super) running_tile: Option<usize>,
    pub(super) gone: Option<String>,
    pub(super) last_step: Option<Instant>,
    pub(super) log: CardLog,
    pub(super) trace: Option<crate::engine::multi_card::step_trace::Trace>,
    pub(super) prefix_frames: std::collections::BTreeMap<usize, PrefixCursor>,
}

impl Inbox {
    /// Reads `sock` on a thread of its own, so a card sees new work while a tile runs.
    fn listen(sock: &UnixStream, spread: LaneSpread) -> Result<Self, String> {
        let mut sock = sock.try_clone().map_err(|e| format!("clone control socket: {e}"))?;
        // An idle server sends nothing for hours. The end of the coordinator closes the socket.
        sock.set_read_timeout(None).map_err(|e| format!("control socket timeout: {e}"))?;
        let (tx, rx) = std::sync::mpsc::channel();
        crate::threads::spawn_os(
            std::thread::Builder::new().name("card-inbox".into()),
            move || loop {
                let cmd = read_cmd(&mut sock);
                let last = matches!(cmd, Err(_) | Ok(WorkerCmd::Close));
                if tx.send(cmd).is_err() || last {
                    return;
                }
            },
        )
        .map_err(|e| format!("start card inbox: {e}"))?;
        Ok(Self {
            rx,
            spread,
            steps_in_a_row: 0,
            steps: VecDeque::new(),
            tiles: VecDeque::new(),
            running_tile: None,
            gone: None,
            last_step: None,
            log: CardLog::default(),
            trace: None,
            prefix_frames: Default::default(),
        })
    }

    pub(super) fn file(&mut self, cmd: io::Result<WorkerCmd>) {
        let cmd = match cmd {
            Ok(c) => c,
            Err(e) => {
                self.gone = Some(format!("control socket closed: {e}"));
                return;
            }
        };
        if let Some(t) = &mut self.trace {
            match &cmd {
                WorkerCmd::RunStep { step_seq, slices, .. } => {
                    if let [s] = slices.as_slice() {
                        t.note("queue", *step_seq, s.start_pos, u64::from(s.row_count));
                    }
                }
                WorkerCmd::LaneNote { note: super::LaneNote::Begin { prompt, cached }, .. } => {
                    t.note("begin", 0, *prompt, *cached);
                }
                _ => {}
            }
        }
        let waits = matches!(
            cmd,
            WorkerCmd::RunTile { .. }
                | WorkerCmd::EncodeImages { .. }
                | WorkerCmd::SetDecodeCache { .. }
                | WorkerCmd::Close
        ) || self.running_tile.is_some_and(|lane| cmd.is_on_lane(lane))
            || self.tiles.iter().any(|t| {
                // TODO(proof #1217): residual sends stay FIFO across ranks. A
                // step behind a tile on one rank can already be a writer on another.
                cmd.shares_lane(t)
                    || matches!((&cmd, t), (WorkerCmd::RunStep { .. }, WorkerCmd::RunStep { .. }))
                    || (cmd.step_seq().is_none() && t.step_seq().is_none())
            });
        #[cfg(feature = "rapid-stage")]
        let waits = waits || matches!(cmd, WorkerCmd::Rapid(_));
        if waits {
            self.tiles.push_back(cmd);
        } else {
            self.steps.push_back(cmd);
        }
    }

    fn poll(&mut self) {
        while let Ok(cmd) = self.rx.try_recv() {
            self.file(cmd);
        }
    }

    /// Wait until a command arrives, the reader ends, or a native panic stops it.
    fn wait(&mut self) {
        match crate::threads::recv(&self.rx) {
            Ok(cmd) => self.file(cmd),
            Err(_) => self.gone = Some("control socket reader ended".into()),
        }
    }

    /// The next tile, unless an earlier command on its lane still waits among the steps.
    pub(super) fn next_tile(&self) -> Option<&WorkerCmd> {
        self.tiles.front().filter(|t| !self.steps.iter().any(|s| s.shares_lane(t)))
    }

    fn writer_present(&self) -> bool {
        !self.steps.is_empty() || self.last_step.is_some_and(|t| t.elapsed() < WRITER_PRESENT)
    }

    /// A step ran: one more in a row if a tile waits.
    fn step_ran(&mut self) {
        self.last_step = Some(Instant::now());
        self.steps_in_a_row = if self.tiles.is_empty() { 0 } else { self.steps_in_a_row.saturating_add(1) };
    }

    /// The place among the steps of the one that runs now: the first if its input is here, else
    /// what [`LaneSpread::runs_next`] lets past it. None while a tile is due.
    fn next_step<T: CardTransport>(&self, spec: &WorkerOpenSpec, transport: &T) -> Result<Option<usize>, String> {
        let front_ready = match self.steps.front() {
            Some(cmd) => input_is_here(spec, transport, cmd)?,
            None => return Ok(None),
        };
        let free = |cmd: &WorkerCmd| awaited(spec, cmd).is_none();
        let numbered = |cmd: &WorkerCmd| cmd.step_seq().is_some();
        Ok(self.spread.runs_next(&self.steps, front_ready, free, numbered, WorkerCmd::shares_lane))
    }
}

fn forward_tag(rank: usize, step_seq: u64, lane_mask: u64, kind: TransferKind) -> TransferTag {
    TransferTag { step_seq, lane_mask, stage_hop: rank as u16, kind }
}

fn lane_bit(lane: usize) -> u64 {
    if lane < 64 { 1u64 << lane } else { 0 }
}

/// What the previous card sends for `cmd`, if anything.
fn awaited(spec: &WorkerOpenSpec, cmd: &WorkerCmd) -> Option<TransferTag> {
    let from = spec.rank.checked_sub(1)?;
    match cmd {
        WorkerCmd::RunStep { step_seq, slices, .. } => {
            let mask = slices.iter().fold(0, |m, s| m | lane_bit(s.lane));
            Some(forward_tag(from, *step_seq, mask, TransferKind::ForwardResidual))
        }
        WorkerCmd::RunTile { step_seq, tile, .. } => {
            Some(forward_tag(from, *step_seq, lane_bit(tile.lane), TransferKind::ForwardTile))
        }
        _ => None,
    }
}

fn input_is_here<T: CardTransport>(
    spec: &WorkerOpenSpec,
    transport: &T,
    cmd: &WorkerCmd,
) -> Result<bool, String> {
    match awaited(spec, cmd) {
        Some(tag) => transport.ready(CardRank(spec.rank - 1), tag),
        None => Ok(true),
    }
}

/// What a card's record calls the work of its part of the model.
fn method(spec: &WorkerOpenSpec) -> String {
    format!("Direct, card {} of {}", spec.rank + 1, spec.world_size)
}

/// [`run_step_cmd`], reported to the record of the card. Returns `Ok(None)` iff a `StepDone`
/// reply was deferred into `async_b.pending_step_tx` to overlap with a queued back-to-back step.
#[allow(clippy::too_many_arguments)]
fn run_logged<B: CardStageBackend, T: CardTransport>(
    spec: &WorkerOpenSpec,
    inbox: &mut Inbox,
    backend: &mut B,
    transport: &mut T,
    async_b: &mut AsyncBorders,
    sock: &mut UnixStream,
    cmd: WorkerCmd,
) -> Result<Option<WorkerReply>, String> {
    let did = inbox.log.before(backend.live(), || method(spec), &cmd);
    let (mut rep, defer_tx) = run_step_cmd(spec, backend, transport, async_b, sock, inbox, cmd)?;
    inbox.log.after(backend.live(), did, &mut rep);
    if let Some(tx_tok) = defer_tx {
        async_b.pending_step_tx = Some(PendingAsyncTx {
            token: tx_tok,
            reply: rep,
        });
        return Ok(None);
    }
    Ok(Some(rep))
}

/// Runs any command except a tile and `Close`, returning its reply plus an optional deferred
/// async TX token when `border_buffers >= 2` overlaps a writing step's send with the next step.
#[allow(clippy::too_many_arguments)]
fn run_step_cmd<B: CardStageBackend, T: CardTransport>(
    spec: &WorkerOpenSpec,
    backend: &mut B,
    transport: &mut T,
    async_b: &mut AsyncBorders,
    sock: &mut UnixStream,
    inbox: &mut Inbox,
    cmd: WorkerCmd,
) -> Result<(WorkerReply, Option<AsyncTransferToken>), String> {
    let rx_tag = awaited(spec, &cmd);
    match cmd {
        WorkerCmd::ResetLane { lane } => {
            async_b.flush_all_tx(transport, sock)?;
            backend.reset_lane(lane)?;
            inbox.prefix_frames.remove(&lane);
        }
        WorkerCmd::RollbackLane { lane, accepted_pos } => {
            async_b.flush_all_tx(transport, sock)?;
            backend.rollback_lane(lane, accepted_pos)?;
        }
        #[cfg(feature = "rapid-stage")]
        WorkerCmd::Rapid(cmd) => {
            async_b.flush_all_tx(transport, sock)?;
            let (msg, scores) = backend.rapid(&cmd)?;
            return Ok((WorkerReply::Rapid(msg, scores), None));
        }
        WorkerCmd::SetDecodeCache { enabled } => {
            async_b.flush_all_tx(transport, sock)?;
            backend.set_decode_cache(enabled);
        }
        WorkerCmd::StageSoftEmbeddings { lane, positions, hidden_bf16 } => {
            backend.stage_soft_embeddings(lane, &positions, &hidden_bf16)?;
        }
        WorkerCmd::SaveLaneCheckpoint { lane, pos } => {
            async_b.flush_all_tx(transport, sock)?;
            backend.save_lane_checkpoint(lane, pos)?;
        }
        WorkerCmd::Observe { step_seq, lane, request, event } => {
            if lane >= spec.lanes { return Err("invalid observation lane".into()); }
            async_b.flush_all_tx(transport, sock)?;
            let bytes = backend.observe(lane, request, event)?;
            return Ok((WorkerReply::Observed { step_seq, lane, request, bytes }, None));
        }
        WorkerCmd::LaneNote { lane, .. } => {
            return Ok((WorkerReply::LaneNoted { lane, counts: None }, None));
        }
        WorkerCmd::EncodeImages { images } => {
            async_b.flush_all_tx(transport, sock)?;
            let t0 = Instant::now();
            let embeddings_bf16 = backend.encode_images(&images)?;
            let compute_us = t0.elapsed().as_secs_f64() * 1e6;
            return Ok((WorkerReply::ImagesEncoded { embeddings_bf16, compute_us }, None));
        }
        WorkerCmd::RestoreLaneCheckpoint { lane, pos } => {
            async_b.flush_all_tx(transport, sock)?;
            backend.restore_lane_checkpoint(lane, pos)?;
        }
        WorkerCmd::ReadScores { step_seq, lane, first, rows } => {
            let rows_bf16 = backend.read_scores(lane, first, rows)?;
            return Ok((WorkerReply::ScoresRead { step_seq, rows_bf16 }, None));
        }
        WorkerCmd::RunStep { step_seq, input_tokens, slices, snapshot_for_rollback, scores } => {
            let total_rows: u32 = slices.iter().map(|s| s.row_count).sum();
            if total_rows == 0 {
                return Err("RunStep with zero active rows".into());
            }
            if async_b.enabled {
                return async_b.run_async_step(
                    spec,
                    backend,
                    transport,
                    sock,
                    inbox,
                    rx_tag,
                    step_seq,
                    &input_tokens,
                    &slices,
                    total_rows,
                    snapshot_for_rollback,
                    scores,
                );
            }

            let trace = &mut inbox.trace;
            if let Some(t) = trace {
                t.note("receive", step_seq, 0, 0);
            }
            let rx_hop = match rx_tag {
                Some(tag) => {
                    let dst = backend.step_rx_span(total_rows)?;
                    Some(transport.recv(CardRank(spec.rank - 1), dst, tag)?)
                }
                None => None,
            };
            if let Some(t) = trace {
                let hop = rx_hop.unwrap_or_default();
                t.note("compute", step_seq, hop.bytes, (hop.dma_us * 1000.0) as u64);
            }
            let t0 = Instant::now();
            let StepOutput { tokens: output_tokens, logits_f32, lists } =
                backend.exec_step_scored(&input_tokens, &slices, snapshot_for_rollback, scores)?;
            let compute_us = t0.elapsed().as_secs_f64() * 1e6;
            if let Some(t) = trace {
                t.note("send", step_seq, 0, 0);
            }
            let tx_hop = if spec.rank + 1 < spec.world_size {
                let src = backend.step_tx_span(total_rows)?;
                let mask = slices.iter().fold(0, |m, s| m | lane_bit(s.lane));
                let tag = forward_tag(spec.rank, step_seq, mask, TransferKind::ForwardResidual);
                Some(transport.send(CardRank(spec.rank + 1), src, tag)?)
            } else {
                None
            };
            if let Some(t) = trace {
                let hop = tx_hop.unwrap_or_default();
                t.note("sent", step_seq, hop.bytes, (hop.dma_us * 1000.0) as u64);
            }
            return Ok((
                WorkerReply::StepDone {
                    step_seq,
                    output_tokens,
                    logits_f32,
                    lists,
                    compute_us,
                    rx_hop,
                    tx_hop,
                    counts: None,
                },
                None,
            ));
        }
        WorkerCmd::Prefix { step_seq, epoch, part } => {
            if epoch == 0 || part.lane >= spec.lanes || part.pos >= spec.max_ctx || part.valid >= part.pos {
                return Err("invalid host prefix lane, length or shifted slots".into());
            }
            async_b.flush_all_tx(transport, sock)?;
            let lane = part.lane;
            let cursor = PrefixCursor::check(inbox.prefix_frames.get(&lane).copied(), epoch, &part)?;
            let data = backend.prefix_part(part)?;
            if let Some(mut frame) = cursor {
                frame.offset = frame.offset.saturating_add(PREFIX_CHUNK as u64);
                if frame.offset < data.total {
                    inbox.prefix_frames.insert(lane, frame);
                } else {
                    inbox.prefix_frames.remove(&lane);
                }
            }
            return Ok((WorkerReply::Prefix { step_seq, epoch, rank: spec.rank, data }, None));
        }
        WorkerCmd::MtpDraftBatch { step_seq, requests } => {
            // TODO(proof #1217): each lane is owned once, with one bounded reply.
            if spec.rank + 1 != spec.world_size || !spec.has_drafter || requests.len() < 2
                || requests.iter().enumerate().any(|(i, r)| {
                    r.lane >= spec.lanes || r.depth == 0 || r.depth > spec.max_step_rows as usize
                        || r.depth != requests[0].depth
                        || requests[..i].iter().any(|other| other.lane == r.lane)
                })
            {
                return Err("invalid final-stage MTP batch".into());
            }
            let t0 = Instant::now();
            let drafts = backend.mtp_draft_batch(&requests)?;
            if drafts.len() != requests.len() || drafts.iter().any(|d| d.len() > requests[0].depth) {
                return Err("MTP batch output does not match requests".into());
            }
            return Ok((WorkerReply::DraftBatchDone {
                step_seq, drafts, compute_us: t0.elapsed().as_secs_f64() * 1e6, counts: None,
            }, None));
        }
        WorkerCmd::MtpDraft { step_seq, request } => {
            let DraftRequest { lane, prime_tokens, anchor_pos, anchor_token, depth, eos_tokens, sample } = request;
            let t0 = Instant::now();
            let draft_tokens = backend.mtp_draft(
                lane,
                &prime_tokens,
                anchor_pos,
                anchor_token,
                depth,
                &eos_tokens,
                sample,
            )?;
            return Ok((
                WorkerReply::DraftDone {
                    step_seq,
                    draft_tokens,
                    compute_us: t0.elapsed().as_secs_f64() * 1e6,
                    counts: None,
                },
                None,
            ));
        }
        WorkerCmd::RunTile { .. } | WorkerCmd::Close => {
            return Err("a tile or Close reached the step path".into());
        }
    }
    Ok((WorkerReply::Ack, None))
}

/// Lets writing steps in between the programs of a tile.
pub(self) struct StepsBetween<'a, T> {
    spec: &'a WorkerOpenSpec,
    inbox: &'a mut Inbox,
    transport: &'a mut T,
    async_b: &'a mut AsyncBorders,
    sock: &'a mut UnixStream,
    used: Duration,
}

impl<B: CardStageBackend, T: CardTransport> TileBreak<B> for StepsBetween<'_, T> {
    fn wanted(&mut self) -> bool {
        self.inbox.poll();
        self.inbox.writer_present()
    }

    fn run_waiting(&mut self, backend: &mut B) -> Result<(), String> {
        self.inbox.steps_in_a_row = 0;
        loop {
            self.inbox.poll();
            if let Some(why) = &self.inbox.gone {
                return Err(why.clone());
            }
            if self.inbox.spread.tile_goes_first(self.inbox.steps_in_a_row) {
                self.async_b.flush_step_tx(self.transport, self.sock)?;
                return Ok(());
            };
            let Some(at) = self.inbox.next_step(self.spec, self.transport)? else {
                self.async_b.flush_step_tx(self.transport, self.sock)?;
                return Ok(());
            };
            let t0 = Instant::now();
            let cmd = self.inbox.steps.remove(at).expect("front was there");
            if let Some(rep) = run_logged(
                self.spec,
                self.inbox,
                backend,
                self.transport,
                self.async_b,
                self.sock,
                cmd,
            )? {
                write_reply(self.sock, &rep).map_err(|e| format!("write reply: {e}"))?;
            }
            self.inbox.last_step = Some(Instant::now());
            self.inbox.steps_in_a_row = self.inbox.steps_in_a_row.saturating_add(1);
            self.used += t0.elapsed();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_tile_cmd<B: CardStageBackend, T: CardTransport>(
    spec: &WorkerOpenSpec,
    backend: &mut B,
    transport: &mut T,
    async_b: &mut AsyncBorders,
    inbox: &mut Inbox,
    sock: &mut UnixStream,
    cmd: WorkerCmd,
) -> Result<Option<WorkerReply>, String> {
    let rx_tag = awaited(spec, &cmd);
    let did = inbox.log.before(backend.live(), || method(spec), &cmd);
    let WorkerCmd::RunTile { step_seq, input_tokens, tile, want_logits } = cmd else {
        return Err("run_tile_cmd takes tiles only".into());
    };
    if tile.active_rows == 0 || tile.active_rows > tile.tile_rows {
        return Err(format!("invalid RunTile rows active={} tile={}", tile.active_rows, tile.tile_rows));
    }

    if async_b.enabled {
        return async_b.run_async_tile(
            spec,
            backend,
            transport,
            inbox,
            sock,
            rx_tag,
            did,
            step_seq,
            &input_tokens,
            tile,
            want_logits,
        );
    }

    let rx_hop = match rx_tag {
        Some(tag) => {
            let dst = backend.rx_span(tile.active_rows)?;
            Some(transport.recv(CardRank(spec.rank - 1), dst, tag)?)
        }
        None => None,
    };
    let t0 = Instant::now();
    inbox.running_tile = Some(tile.lane);
    let mut between = StepsBetween { spec, inbox, transport, async_b, sock, used: Duration::ZERO };
    let done = backend.exec_tile_with_breaks(&input_tokens, tile, want_logits, &mut between);
    let used = between.used;
    inbox.running_tile = None;
    let (output_token, logits_f32) = done?;
    let compute_us = t0.elapsed().saturating_sub(used).as_secs_f64() * 1e6;
    let tx_hop = if spec.rank + 1 < spec.world_size {
        let src = backend.tx_span(tile.active_rows)?;
        let tag = forward_tag(spec.rank, step_seq, lane_bit(tile.lane), TransferKind::ForwardTile);
        Some(transport.send(CardRank(spec.rank + 1), src, tag)?)
    } else {
        None
    };
    let mut rep = WorkerReply::TileDone {
        step_seq,
        output_token,
        logits_f32,
        compute_us,
        rx_hop,
        tx_hop,
        counts: None,
    };
    inbox.log.after(backend.live(), did, &mut rep);
    Ok(Some(rep))
}

/// Runs the per-card worker loop on a connected control socket `sock`, owning one
/// [`CardStageBackend`] and one [`CardTransport`].
///
/// Writing steps go before prompt tiles, also in the middle of a tile ([`TileBreak`]).
///
/// Teardown invariant (card safety §6):
/// On ANY exit — normal `WorkerCmd::Close`, step/transport error, socket EOF, or worker panic —
/// this function ALWAYS aborts transport waits, drains and closes the card backend, and closes
/// the transport BEFORE returning.
// TODO(proof #1217): every exit from `serve_card_worker` calls `backend.drain_and_close()`
// and `transport.close()` before returning, leaving zero queues in flight and zero open cards.
pub fn serve_card_worker<B: CardStageBackend, T: CardTransport>(
    sock: &mut UnixStream,
    spec: &WorkerOpenSpec,
    live_tag: &str,
    mut backend: B,
    mut transport: T,
) -> Result<(), String> {
    match LaneSpread::from_env() {
        Ok(spread) => serve_card_worker_with(sock, spec, live_tag, backend, transport, spread),
        Err(e) => {
            let e = format!("card {} {e}", spec.pci);
            let _ = write_reply(sock, &WorkerReply::Error(e.clone()));
            transport.abort();
            Err(load_failed(e, both(backend.drain_and_close(), transport.close())))
        }
    }
}

/// [`serve_card_worker`] with the order of waiting commands given instead of read from the
/// environment.
pub fn serve_card_worker_with<B: CardStageBackend, T: CardTransport>(
    sock: &mut UnixStream,
    spec: &WorkerOpenSpec,
    live_tag: &str,
    mut backend: B,
    mut transport: T,
    spread: LaneSpread,
) -> Result<(), String> {
    let ready = WorkerReply::Ready {
        rank: spec.rank,
        pci: spec.pci.canonical(),
        hbm_used_bytes: backend.hbm_used_bytes(),
        prewarm_compiled_entries: backend.prewarm_compiled_entries(),
        live_tag: live_tag.to_owned(),
    };
    let started = write_reply(sock, &ready)
        .map_err(|e| format!("send Ready failed: {e}"))
        .and_then(|()| Inbox::listen(sock, spread));
    let mut inbox = match started {
        Ok(i) => i,
        Err(e) => {
            transport.abort();
            let closed = both(backend.drain_and_close(), transport.close());
            return Err(load_failed(format!("card {} {e}", spec.pci), closed));
        }
    };

    let mut async_b = AsyncBorders::new(&backend, &transport);
    inbox.trace = crate::engine::multi_card::step_trace::Trace::open(
        "worker", spec.rank, spec.lanes == 1 && !async_b.enabled,
    );
    let mut idle_since: Option<Instant> = None;
    let mut spins = 0u32;
    let mut ahead = Ahead::default();
    let run_res: Result<(), String> = (|| loop {
        inbox.poll();
        // Parent disconnected or crashed: exit cleanly after draining!
        if let Some(why) = inbox.gone.take() {
            return Err(format!("card {} {why}", spec.pci));
        }
        // Behind a panic inside this worker, stop taking new work immediately so
        // the card drains and closes cleanly even if the parent socket stays open.
        // Do NOT stop on an ordinary SIGTERM service stop: the parent finishes
        // in-flight replies and sends `WorkerCmd::Close`.
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if crate::panic_guard::hit().is_some() {
            return Err(format!("card {} panic guard triggered", spec.pci));
        }
        // A prefetched tile owns its receive token already. Poll it instead of
        // asking the transport about a transfer that may have left the queue.
        let tile_ready = |transport: &mut T| match inbox.next_tile() {
            Some(cmd) => match async_b.matches_prefetched_tile(cmd) {
                Some(tok) => transport.poll_transfer(tok),
                None => input_is_here(spec, transport, cmd),
            },
            None => Ok(false),
        };
        let due = inbox.spread.tile_goes_first(inbox.steps_in_a_row)
            && matches!(inbox.next_tile(), Some(WorkerCmd::RunTile { .. }))
            && tile_ready(&mut transport)?;
        if let Some(at) = if due { None } else { inbox.next_step(spec, &transport)? } {
            let cmd = inbox.steps.remove(at).expect("the place is inside");
            if let Some(rep) =
                run_logged(spec, &mut inbox, &mut backend, &mut transport, &mut async_b, sock, cmd)?
            {
                write_reply(sock, &rep).map_err(|e| format!("card {} write reply: {e}", spec.pci))?;
            }
            inbox.step_ran();
            idle_since = None;
            continue;
        }
        if due || tile_ready(&mut transport)? {
            inbox.steps_in_a_row = 0;
            let cmd = inbox.tiles.pop_front().expect("front was there");
            let rep = match cmd {
                WorkerCmd::Close => {
                    async_b.flush_all_tx(&mut transport, sock)?;
                    return Ok(());
                }
                WorkerCmd::RunTile { .. } => {
                    run_tile_cmd(
                        spec,
                        &mut backend,
                        &mut transport,
                        &mut async_b,
                        &mut inbox,
                        sock,
                        cmd,
                    )?
                }
                other => {
                    async_b.flush_all_tx(&mut transport, sock)?;
                    run_logged(
                        spec,
                        &mut inbox,
                        &mut backend,
                        &mut transport,
                        &mut async_b,
                        sock,
                        other,
                    )?
                }
            };
            if let Some(rep) = rep {
                write_reply(sock, &rep).map_err(|e| format!("card {} write reply: {e}", spec.pci))?;
            }
            idle_since = None;
            continue;
        }
        // Opportunistically flush completed async TX before waiting so coordinator gets replies early.
        async_b.poll_flush_ready_tx(&mut transport, sock)?;
        if inbox.steps.is_empty() && inbox.tiles.is_empty() {
            async_b.flush_all_tx(&mut transport, sock)?;
            inbox.wait();
            idle_since = None;
            continue;
        }
        // Work is here, its input is still on the card before this one.
        let since = *idle_since.get_or_insert_with(|| {
            spins = 0;
            Instant::now()
        });
        if since.elapsed() > PEER_WAIT {
            return Err(format!(
                "card {} waited {PEER_WAIT:?} for the residual stream of card {}",
                spec.pci,
                spec.rank.saturating_sub(1)
            ));
        }
        // The wait is long enough to prepare a program, so its preparation costs one card's time
        // and not that of every card in turn. A reply that waits for its send goes first: a
        // preparation can take a second, and the coordinator would wait for that reply as long.
        if !async_b.has_pending_tx() {
            if let Some(cmd) = ahead.pick(inbox.steps.front(), inbox.next_tile()) {
                backend.prepare_ahead(cmd)?;
                continue;
            }
        }
        spins += 1;
        if spins < 2_000 {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(Duration::from_micros(20));
        }
    })();
    let run_err = run_res.err();
    if let Some(e) = &run_err {
        transport.abort();
        let _ = write_reply(sock, &WorkerReply::Error(e.clone()));
    }

    // Guaranteed drain and close on EVERY exit path.
    transport.abort();
    async_b.reset_after_abort();
    let drain_res = backend.drain_and_close();
    let close_t = transport.close();

    if drain_res.is_ok() && close_t.is_ok() {
        if let Some(e) = run_err {
            // Card and transport both drained and closed cleanly; the coordinator already received
            // `WorkerReply::Error` (or aborted sibling rings on shutdown). Return Ok so the worker
            // process exits 0 and `direct_left` confirms clean device release.
            eprintln!("multi-card worker {} [{}] drained after error: {e}", spec.rank, spec.pci);
        } else {
            let _ = write_reply(sock, &WorkerReply::Closed);
        }
        Ok(())
    } else {
        let mut errs = Vec::new();
        if let Some(e) = run_err {
            errs.push(e);
        }
        if let Err(e) = drain_res {
            errs.push(format!("drain/close card {}: {e}", spec.pci));
        }
        if let Err(e) = close_t {
            errs.push(format!("close transport card {}: {e}", spec.pci));
        }
        Err(errs.join("; "))
    }
}

#[cfg(test)]
mod prefix_tests {
    use super::*;

    #[test]
    fn continuation_requires_the_same_epoch_operation_and_position() {
        let next = PREFIX_CHUNK as u64;
        let previous = Some(PrefixCursor { epoch: 9, pos: 1024, valid: 1023, upload: false, parent: None, offset: next });
        let mut part = PrefixPart { lane: 1, pos: 1024, valid: 1023, op: PrefixOp::Read { offset: next } };
        assert!(PrefixCursor::check(previous, 9, &part).is_ok());
        assert!(PrefixCursor::check(None, 9, &part).is_err());
        assert!(PrefixCursor::check(previous, 10, &part).is_err());
        part.op = PrefixOp::Delta { base: 512, shifted: 511, offset: Some(next) };
        assert!(PrefixCursor::check(previous, 9, &part).is_err());
        let delta = Some(PrefixCursor { parent: Some((512, 511)), ..previous.unwrap() });
        assert!(PrefixCursor::check(delta, 9, &part).is_ok());
        part.op = PrefixOp::Delta { base: 513, shifted: 511, offset: Some(next) };
        assert!(PrefixCursor::check(delta, 9, &part).is_err());
        part.op = PrefixOp::Read { offset: next };
        part.pos += 1;
        assert!(PrefixCursor::check(previous, 9, &part).is_err());
        part.pos -= 1;
        part.op = PrefixOp::Write { offset: next, total: next + 1, bytes: vec![0].into() };
        assert!(PrefixCursor::check(previous, 9, &part).is_err());
        part.op = PrefixOp::Write { offset: 0, total: 2, bytes: vec![0].into() };
        assert!(PrefixCursor::check(None, 9, &part).is_err());
    }
}
