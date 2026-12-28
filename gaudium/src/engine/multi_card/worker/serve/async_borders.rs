//! Asynchronous double-buffered (`border_buffers = 2`) border overlap state machine for
//! [`super::serve_card_worker`].

use super::super::super::describe::{LaneStepSlice, TileArgs};
use super::super::super::telemetry::Did;
use super::super::super::transport::{
    AsyncTransferToken, BorderBank, BorderBankState, BorderBankTracker, CardRank, CardTransport,
    HopTiming, TransferKind, TransferTag,
};
use super::super::wire_cmd::write_reply;
use super::super::{Scores, StepOutput, WorkerCmd, WorkerOpenSpec, WorkerReply};
use super::{forward_tag, lane_bit, CardStageBackend, Inbox, StepsBetween};
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

struct PrefetchedTileRx {
    step_seq: u64,
    rows: u32,
    bank: BorderBank,
    token: AsyncTransferToken,
}

pub(super) struct PendingAsyncTx {
    pub(super) token: AsyncTransferToken,
    pub(super) reply: WorkerReply,
}

/// Manages `border_buffers = 2` double-buffered async `send`/`recv` overlap inside
/// [`super::serve_card_worker`], enforcing strict [`BorderBankTracker`] ring conservation across
/// tile borders and writing-step borders.
// TODO(rusty-bends-overhaul): every in-flight tile/step TX and prefetched tile RX is flushed or
// aborted before any barrier command, idle wait, or worker teardown, conserving 2 RX + 2 TX banks.
pub(super) struct AsyncBorders {
    pub(super) enabled: bool,
    tile_rx_prefetch_ok: bool,
    tile_rx_ord: u64,
    tile_tx_ord: u64,
    step_rx_ord: u64,
    step_tx_ord: u64,
    prefetched_tile_rx: Option<PrefetchedTileRx>,
    pending_tile_tx: Option<PendingAsyncTx>,
    pub(super) pending_step_tx: Option<PendingAsyncTx>,
    tile_banks: BorderBankTracker,
    step_banks: BorderBankTracker,
}

impl AsyncBorders {
    pub(super) fn new<B: CardStageBackend, T: CardTransport>(backend: &B, transport: &T) -> Self {
        let enabled = backend.border_buffers() >= 2 && transport.supports_async_borders();
        Self {
            enabled,
            tile_rx_prefetch_ok: enabled && transport.supports_tile_rx_prefetch(),
            tile_rx_ord: 0,
            tile_tx_ord: 0,
            step_rx_ord: 0,
            step_tx_ord: 0,
            prefetched_tile_rx: None,
            pending_tile_tx: None,
            pending_step_tx: None,
            tile_banks: BorderBankTracker::new(),
            step_banks: BorderBankTracker::new(),
        }
    }

    fn set_reply_tx_hop(reply: &mut WorkerReply, hop: HopTiming) {
        match reply {
            WorkerReply::TileDone { tx_hop, .. } | WorkerReply::StepDone { tx_hop, .. } => {
                *tx_hop = Some(hop);
            }
            _ => {}
        }
    }

    pub(super) fn flush_tile_tx<T: CardTransport>(
        &mut self,
        transport: &mut T,
        sock: &mut UnixStream,
    ) -> Result<(), String> {
        if let Some(mut pend) = self.pending_tile_tx.take() {
            let hop = match transport.finish_send(pend.token) {
                Ok(h) => h,
                Err(e) => {
                    self.tile_banks.cancel_tx(pend.token.bank);
                    return Err(e);
                }
            };
            self.tile_banks
                .finish_send(pend.token.bank, pend.token.tag.step_seq)?;
            self.tile_banks.assert_conserved()?;
            Self::set_reply_tx_hop(&mut pend.reply, hop);
            write_reply(sock, &pend.reply).map_err(|e| format!("write deferred TileDone: {e}"))?;
        }
        Ok(())
    }

    pub(super) fn flush_step_tx<T: CardTransport>(
        &mut self,
        transport: &mut T,
        sock: &mut UnixStream,
    ) -> Result<(), String> {
        if let Some(mut pend) = self.pending_step_tx.take() {
            let hop = match transport.finish_send(pend.token) {
                Ok(h) => h,
                Err(e) => {
                    self.step_banks.cancel_tx(pend.token.bank);
                    return Err(e);
                }
            };
            self.step_banks
                .finish_send(pend.token.bank, pend.token.tag.step_seq)?;
            self.step_banks.assert_conserved()?;
            Self::set_reply_tx_hop(&mut pend.reply, hop);
            write_reply(sock, &pend.reply).map_err(|e| format!("write deferred StepDone: {e}"))?;
        }
        Ok(())
    }

    pub(super) fn flush_all_tx<T: CardTransport>(
        &mut self,
        transport: &mut T,
        sock: &mut UnixStream,
    ) -> Result<(), String> {
        self.flush_step_tx(transport, sock)?;
        self.flush_tile_tx(transport, sock)
    }

    pub(super) fn poll_flush_ready_tx<T: CardTransport>(
        &mut self,
        transport: &mut T,
        sock: &mut UnixStream,
    ) -> Result<(), String> {
        if let Some(pend) = self.pending_step_tx.as_ref() {
            if transport.poll_transfer(pend.token)? {
                self.flush_step_tx(transport, sock)?;
            }
        }
        if let Some(pend) = self.pending_tile_tx.as_ref() {
            if transport.poll_transfer(pend.token)? {
                self.flush_tile_tx(transport, sock)?;
            }
        }
        Ok(())
    }

    /// Whether a reply still waits for its send to finish.
    pub(super) fn has_pending_tx(&self) -> bool {
        self.pending_tile_tx.is_some() || self.pending_step_tx.is_some()
    }

    pub(super) fn matches_prefetched_tile(&self, cmd: &WorkerCmd) -> Option<AsyncTransferToken> {
        let pf = self.prefetched_tile_rx.as_ref()?;
        match cmd {
            WorkerCmd::RunTile { step_seq, tile, .. }
                if *step_seq == pf.step_seq && tile.active_rows == pf.rows =>
            {
                Some(pf.token)
            }
            _ => None,
        }
    }

    fn maybe_prefetch_next_tile<B: CardStageBackend, T: CardTransport>(
        &mut self,
        spec: &WorkerOpenSpec,
        backend: &B,
        transport: &mut T,
        inbox: &mut Inbox,
    ) -> Result<(), String> {
        if !self.tile_rx_prefetch_ok || spec.rank == 0 || self.prefetched_tile_rx.is_some() {
            return Ok(());
        }
        inbox.poll();
        let Some(WorkerCmd::RunTile { step_seq, tile, .. }) = inbox.next_tile() else {
            return Ok(());
        };
        if tile.active_rows == 0 || tile.active_rows > tile.tile_rows {
            return Ok(());
        }
        let next_seq = *step_seq;
        let next_rows = tile.active_rows;
        let next_lane = tile.lane;
        let next_bank = BorderBank::from_seq(self.tile_rx_ord);
        if self.tile_banks.rx_state(next_bank) != BorderBankState::Free {
            return Ok(());
        }
        let dst = backend.rx_span_bank(next_bank, next_rows)?;
        let tag = forward_tag(
            spec.rank - 1,
            next_seq,
            lane_bit(next_lane),
            TransferKind::ForwardTile,
        );
        self.tile_banks.begin_recv(next_bank, next_seq)?;
        let token = match transport.begin_recv(CardRank(spec.rank - 1), dst, tag, next_bank) {
            Ok(t) => t,
            Err(e) => {
                self.tile_banks.cancel_rx(next_bank);
                return Err(e);
            }
        };
        self.tile_banks.assert_conserved()?;
        self.tile_rx_ord = self.tile_rx_ord.wrapping_add(1);
        self.prefetched_tile_rx = Some(PrefetchedTileRx {
            step_seq: next_seq,
            rows: next_rows,
            bank: next_bank,
            token,
        });
        Ok(())
    }

    pub(super) fn reset_after_abort(&mut self) {
        self.prefetched_tile_rx = None;
        self.pending_tile_tx = None;
        self.pending_step_tx = None;
        self.tile_banks.reset_after_drain();
        self.step_banks.reset_after_drain();
    }

    /// Executes one double-buffered writing step (`RunStep`), overlapping back-to-back step TXs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_async_step<B: CardStageBackend, T: CardTransport>(
        &mut self,
        spec: &WorkerOpenSpec,
        backend: &mut B,
        transport: &mut T,
        sock: &mut UnixStream,
        inbox: &mut Inbox,
        rx_tag: Option<TransferTag>,
        step_seq: u64,
        input_tokens: &[i32],
        slices: &[LaneStepSlice],
        total_rows: u32,
        snapshot_for_rollback: bool,
        scores: Scores,
    ) -> Result<(WorkerReply, Option<AsyncTransferToken>), String> {
        let (rx_hop, rx_bank) = match rx_tag {
            Some(tag) => {
                let rb = BorderBank::from_seq(self.step_rx_ord);
                let dst = backend.step_rx_span_bank(rb, total_rows)?;
                self.step_banks.begin_recv(rb, step_seq)?;
                let tok = match transport.begin_recv(CardRank(spec.rank - 1), dst, tag, rb) {
                    Ok(t) => t,
                    Err(e) => {
                        self.step_banks.cancel_rx(rb);
                        return Err(e);
                    }
                };
                self.step_rx_ord = self.step_rx_ord.wrapping_add(1);
                let hop = match transport.finish_recv(tok) {
                    Ok(h) => h,
                    Err(e) => {
                        self.step_banks.cancel_rx(rb);
                        return Err(e);
                    }
                };
                self.step_banks.finish_recv(rb, step_seq)?;
                self.step_banks.begin_compute_rx(rb, step_seq)?;
                if let Err(e) = backend.stage_rx_from_bank(rb, total_rows, true) {
                    self.step_banks.cancel_rx(rb);
                    return Err(e);
                }
                (Some(hop), Some(rb))
            }
            None => (None, None),
        };
        let tx_bank = if spec.rank + 1 < spec.world_size {
            let tb = BorderBank::from_seq(self.step_tx_ord);
            if self.step_banks.tx_state(tb) != BorderBankState::Free {
                self.flush_step_tx(transport, sock)?;
            }
            self.step_banks.begin_compute_tx(tb, step_seq)?;
            Some(tb)
        } else {
            None
        };

        let t0 = Instant::now();
        let exec_res = backend.exec_step_scored(input_tokens, slices, snapshot_for_rollback, scores);
        let compute_us = t0.elapsed().as_secs_f64() * 1e6;
        let StepOutput { tokens: output_tokens, logits_f32, lists } = match exec_res {
            Ok(v) => v,
            Err(e) => {
                if let Some(rb) = rx_bank {
                    self.step_banks.cancel_rx(rb);
                }
                if let Some(tb) = tx_bank {
                    self.step_banks.cancel_tx(tb);
                }
                return Err(e);
            }
        };
        if let Some(rb) = rx_bank {
            self.step_banks.finish_compute_rx(rb, step_seq)?;
        }

        let mut tx_hop = None;
        let mut defer_tx = None;
        if let Some(tb) = tx_bank {
            if let Err(e) = backend.stage_tx_to_bank(tb, total_rows, true) {
                self.step_banks.cancel_tx(tb);
                return Err(e);
            }
            self.step_banks.finish_compute_tx(tb, step_seq)?;
            let src = backend.step_tx_span_bank(tb, total_rows)?;
            let mask = slices.iter().fold(0, |m, s| m | lane_bit(s.lane));
            let tag = forward_tag(spec.rank, step_seq, mask, TransferKind::ForwardResidual);
            self.step_banks.begin_send(tb, step_seq)?;
            let tx_tok = match transport.begin_send(CardRank(spec.rank + 1), src, tag, tb) {
                Ok(t) => t,
                Err(e) => {
                    self.step_banks.cancel_tx(tb);
                    return Err(e);
                }
            };
            self.step_tx_ord = self.step_tx_ord.wrapping_add(1);
            self.step_banks.assert_conserved()?;
            self.flush_step_tx(transport, sock)?;
            inbox.poll();
            if matches!(inbox.steps.front(), Some(WorkerCmd::RunStep { .. })) {
                defer_tx = Some(tx_tok);
            } else {
                let hop = match transport.finish_send(tx_tok) {
                    Ok(h) => h,
                    Err(e) => {
                        self.step_banks.cancel_tx(tb);
                        return Err(e);
                    }
                };
                self.step_banks.finish_send(tb, step_seq)?;
                self.step_banks.assert_conserved()?;
                tx_hop = Some(hop);
            }
        }
        Ok((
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
            defer_tx,
        ))
    }

    /// Executes one double-buffered prefill tile (`RunTile`), overlapping next-tile RX prefetch
    /// and prior-tile TX send concurrently with stage compute on alternate banks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_async_tile<B: CardStageBackend, T: CardTransport>(
        &mut self,
        spec: &WorkerOpenSpec,
        backend: &mut B,
        transport: &mut T,
        inbox: &mut Inbox,
        sock: &mut UnixStream,
        rx_tag: Option<TransferTag>,
        did: Did,
        step_seq: u64,
        input_tokens: &[i32],
        tile: TileArgs,
        want_logits: bool,
    ) -> Result<Option<WorkerReply>, String> {
        let (rx_hop, rx_bank) = match rx_tag {
            Some(tag) => {
                if let Some(pf) = self.prefetched_tile_rx.take() {
                    if pf.step_seq != step_seq || pf.rows != tile.active_rows {
                        self.tile_banks.cancel_rx(pf.bank);
                        return Err(format!(
                            "prefetched tile RX mismatch: got seq={} rows={}, expected seq={step_seq} rows={}",
                            pf.step_seq, pf.rows, tile.active_rows
                        ));
                    }
                    let hop = match transport.finish_recv(pf.token) {
                        Ok(h) => h,
                        Err(e) => {
                            self.tile_banks.cancel_rx(pf.bank);
                            return Err(e);
                        }
                    };
                    self.tile_banks.finish_recv(pf.bank, step_seq)?;
                    self.tile_banks.begin_compute_rx(pf.bank, step_seq)?;
                    if let Err(e) = backend.stage_rx_from_bank(pf.bank, tile.active_rows, false) {
                        self.tile_banks.cancel_rx(pf.bank);
                        return Err(e);
                    }
                    (Some(hop), Some(pf.bank))
                } else {
                    let rb = BorderBank::from_seq(self.tile_rx_ord);
                    let dst = backend.rx_span_bank(rb, tile.active_rows)?;
                    self.tile_banks.begin_recv(rb, step_seq)?;
                    let tok = match transport.begin_recv(CardRank(spec.rank - 1), dst, tag, rb) {
                        Ok(t) => t,
                        Err(e) => {
                            self.tile_banks.cancel_rx(rb);
                            return Err(e);
                        }
                    };
                    self.tile_rx_ord = self.tile_rx_ord.wrapping_add(1);
                    let hop = match transport.finish_recv(tok) {
                        Ok(h) => h,
                        Err(e) => {
                            self.tile_banks.cancel_rx(rb);
                            return Err(e);
                        }
                    };
                    self.tile_banks.finish_recv(rb, step_seq)?;
                    self.tile_banks.begin_compute_rx(rb, step_seq)?;
                    if let Err(e) = backend.stage_rx_from_bank(rb, tile.active_rows, false) {
                        self.tile_banks.cancel_rx(rb);
                        return Err(e);
                    }
                    (Some(hop), Some(rb))
                }
            }
            None => (None, None),
        };

        self.maybe_prefetch_next_tile(spec, backend, transport, inbox)?;

        let tx_bank = if spec.rank + 1 < spec.world_size {
            let tb = BorderBank::from_seq(self.tile_tx_ord);
            if self.tile_banks.tx_state(tb) != BorderBankState::Free {
                self.flush_tile_tx(transport, sock)?;
            }
            self.tile_banks.begin_compute_tx(tb, step_seq)?;
            self.tile_banks.assert_conserved()?;
            Some(tb)
        } else {
            None
        };

        let t0 = Instant::now();
        inbox.running_tile = Some(tile.lane);
        let mut between = StepsBetween {
            spec,
            inbox,
            transport,
            async_b: self,
            sock,
            used: Duration::ZERO,
        };
        let done = backend.exec_tile_with_breaks(input_tokens, tile, want_logits, &mut between);
        let used = between.used;
        inbox.running_tile = None;
        let (output_token, logits_f32) = match done {
            Ok(v) => v,
            Err(e) => {
                if let Some(rb) = rx_bank {
                    self.tile_banks.cancel_rx(rb);
                }
                if let Some(tb) = tx_bank {
                    self.tile_banks.cancel_tx(tb);
                }
                return Err(e);
            }
        };
        let compute_us = t0.elapsed().saturating_sub(used).as_secs_f64() * 1e6;
        if let Some(rb) = rx_bank {
            self.tile_banks.finish_compute_rx(rb, step_seq)?;
        }

        let mut rep = WorkerReply::TileDone {
            step_seq,
            output_token,
            logits_f32,
            compute_us,
            rx_hop,
            tx_hop: None,
            counts: None,
        };
        inbox.log.after(backend.live(), did, &mut rep);

        if let Some(tb) = tx_bank {
            if let Err(e) = backend.stage_tx_to_bank(tb, tile.active_rows, false) {
                self.tile_banks.cancel_tx(tb);
                return Err(e);
            }
            self.tile_banks.finish_compute_tx(tb, step_seq)?;
            let src = backend.tx_span_bank(tb, tile.active_rows)?;
            let tag = forward_tag(spec.rank, step_seq, lane_bit(tile.lane), TransferKind::ForwardTile);
            self.tile_banks.begin_send(tb, step_seq)?;
            let tx_tok = match transport.begin_send(CardRank(spec.rank + 1), src, tag, tb) {
                Ok(t) => t,
                Err(e) => {
                    self.tile_banks.cancel_tx(tb);
                    return Err(e);
                }
            };
            self.tile_tx_ord = self.tile_tx_ord.wrapping_add(1);
            self.tile_banks.assert_conserved()?;
            self.flush_tile_tx(transport, sock)?;

            inbox.poll();
            if matches!(inbox.next_tile(), Some(WorkerCmd::RunTile { .. })) {
                self.pending_tile_tx = Some(PendingAsyncTx {
                    token: tx_tok,
                    reply: rep,
                });
                return Ok(None);
            }
            let hop = match transport.finish_send(tx_tok) {
                Ok(h) => h,
                Err(e) => {
                    self.tile_banks.cancel_tx(tb);
                    return Err(e);
                }
            };
            self.tile_banks.finish_send(tb, step_seq)?;
            self.tile_banks.assert_conserved()?;
            Self::set_reply_tx_hop(&mut rep, hop);
        }
        Ok(Some(rep))
    }
}
