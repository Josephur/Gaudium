//! Asynchronous double-buffered (`border_buffers = 2`) staging pumps for
//! [`super::HostMemoryTransport`].
//!
//! Keeps all `CardMemoryIo` PDMA calls strictly on the worker thread (zero contention with card
//! compute) while bounded background TX/RX threads overlap shared-memory ring waits, copies,
//! integrity checksums, and slot handshakes with stage compute on the alternate border bank.

use super::super::BorderBankState;
use super::{
    payload_checksum, AsyncTransferToken, BorderBank, BorderBankTracker, CardMemoryIo, CardRank,
    CardSpan, HopTiming, HostMemoryTransport, ShmRingMapping, TransferKind, TransferTag,
    TransportKind, SLOT_EMPTY, SLOT_FLAG_CHECKSUM, SLOT_READY,
};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

pub(super) struct AsyncTxJob {
    ring: Arc<ShmRingMapping>,
    slot: usize,
    tag: TransferTag,
    payload: Vec<u8>,
    verify_integrity: bool,
    timeout: Duration,
    started_at: Instant,
    dma_us: f64,
    what: String,
    done_tx: mpsc::Sender<Result<(HopTiming, Vec<u8>), String>>,
}

pub(super) struct AsyncRxJob {
    ring: Arc<ShmRingMapping>,
    slot: usize,
    tag: TransferTag,
    expected_bytes: u64,
    verify_integrity: bool,
    timeout: Duration,
    what: String,
    buf: Vec<u8>,
    done_tx: mpsc::Sender<Result<Vec<u8>, String>>,
}

pub(super) struct AsyncPump<J> {
    tx: Option<mpsc::Sender<J>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl<J> AsyncPump<J> {
    pub(super) fn shutdown(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl<J> Drop for AsyncPump<J> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

pub(super) struct PendingHostTx {
    pub(super) token: AsyncTransferToken,
    rx: mpsc::Receiver<Result<(HopTiming, Vec<u8>), String>>,
    completed: Option<Result<(HopTiming, Vec<u8>), String>>,
}

pub(super) struct PendingHostRx {
    pub(super) token: AsyncTransferToken,
    dst: CardSpan,
    started_at: Instant,
    rx: mpsc::Receiver<Result<Vec<u8>, String>>,
    completed: Option<Result<Vec<u8>, String>>,
}

pub(super) struct HostAsyncState {
    next_token_id: u64,
    tile_tx_pump: Option<AsyncPump<AsyncTxJob>>,
    step_tx_pump: Option<AsyncPump<AsyncTxJob>>,
    tile_rx_pump: Option<AsyncPump<AsyncRxJob>>,
    step_rx_pump: Option<AsyncPump<AsyncRxJob>>,
    pending_tx: BTreeMap<u64, PendingHostTx>,
    pending_rx: BTreeMap<u64, PendingHostRx>,
    tx_buf_pool: Vec<Vec<u8>>,
    rx_buf_pool: Vec<Vec<u8>>,
    pub(super) tile_banks: BorderBankTracker,
    pub(super) step_banks: BorderBankTracker,
}

impl HostAsyncState {
    pub(super) fn new() -> Self {
        Self {
            next_token_id: 1,
            tile_tx_pump: None,
            step_tx_pump: None,
            tile_rx_pump: None,
            step_rx_pump: None,
            pending_tx: BTreeMap::new(),
            pending_rx: BTreeMap::new(),
            tx_buf_pool: Vec::new(),
            rx_buf_pool: Vec::new(),
            tile_banks: BorderBankTracker::new(),
            step_banks: BorderBankTracker::new(),
        }
    }

    pub(super) fn inflight_count(&self) -> usize {
        self.pending_tx.len() + self.pending_rx.len()
    }

    pub(super) fn shutdown_pumps(&mut self) {
        if let Some(p) = self.tile_tx_pump.as_mut() {
            p.shutdown();
        }
        if let Some(p) = self.step_tx_pump.as_mut() {
            p.shutdown();
        }
        if let Some(p) = self.tile_rx_pump.as_mut() {
            p.shutdown();
        }
        if let Some(p) = self.step_rx_pump.as_mut() {
            p.shutdown();
        }
    }

    fn alloc_token_id(&mut self) -> u64 {
        let id = self.next_token_id;
        self.next_token_id = self.next_token_id.wrapping_add(1).max(1);
        id
    }

    fn bank_tracker_mut(&mut self, kind: TransferKind) -> &mut BorderBankTracker {
        if kind == TransferKind::ForwardResidual {
            &mut self.step_banks
        } else {
            &mut self.tile_banks
        }
    }

    fn take_pool_buf(pool: &mut Vec<Vec<u8>>, len: usize) -> Vec<u8> {
        let mut buf = pool.pop().unwrap_or_default();
        buf.resize(len, 0);
        buf
    }

    fn recycle_pool_buf(pool: &mut Vec<Vec<u8>>, buf: Vec<u8>) {
        if pool.len() < 4 {
            pool.push(buf);
        }
    }
}

fn ensure_tx_pump<'a>(
    slot: &'a mut Option<AsyncPump<AsyncTxJob>>,
    aborted: &Arc<AtomicBool>,
    name: &str,
) -> Result<&'a mpsc::Sender<AsyncTxJob>, String> {
    if slot.is_none() {
        let (tx, rx) = mpsc::channel::<AsyncTxJob>();
        let ab = Arc::clone(aborted);
        let handle = std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                for job in rx {
                    let res = (|| -> Result<HopTiming, String> {
                        super::wait_slot_state(
                            &ab,
                            &job.ring,
                            job.slot,
                            SLOT_EMPTY,
                            job.timeout,
                            &job.what,
                        )?;
                        // SAFETY: `state == SLOT_EMPTY` grants exclusive write access to this slot.
                        unsafe {
                            let payload = job.ring.slot_payload_mut(job.slot, job.payload.len());
                            payload.copy_from_slice(&job.payload);
                            let checksum = if job.verify_integrity {
                                payload_checksum(payload)
                            } else {
                                0
                            };
                            let sh = job.ring.slot_header_mut(job.slot);
                            sh.step_seq = job.tag.step_seq;
                            sh.lane_mask = job.tag.lane_mask;
                            sh.stage_hop = job.tag.stage_hop;
                            sh.kind = job.tag.kind as u16;
                            sh.bytes = job.payload.len() as u64;
                            sh.checksum = checksum;
                            sh.flags = if job.verify_integrity { SLOT_FLAG_CHECKSUM } else { 0 };
                        }
                        job.ring
                            .slot_header(job.slot)
                            .state
                            .store(SLOT_READY, Ordering::Release);
                        job.ring.ring_header().tx_count.fetch_add(1, Ordering::Relaxed);
                        Ok(HopTiming {
                            bytes: job.payload.len() as u64,
                            elapsed_us: job.started_at.elapsed().as_secs_f64() * 1e6,
                            dma_us: job.dma_us,
                        })
                    })();
                    let _ = job.done_tx.send(res.map(|t| (t, job.payload)));
                }
            })
            .map_err(|e| format!("spawn {name}: {e}"))?;
        *slot = Some(AsyncPump { tx: Some(tx), handle: Some(handle) });
    }
    slot.as_ref()
        .and_then(|p| p.tx.as_ref())
        .ok_or_else(|| format!("{name} already shut down"))
}

fn ensure_rx_pump<'a>(
    slot: &'a mut Option<AsyncPump<AsyncRxJob>>,
    aborted: &Arc<AtomicBool>,
    name: &str,
) -> Result<&'a mpsc::Sender<AsyncRxJob>, String> {
    if slot.is_none() {
        let (tx, rx) = mpsc::channel::<AsyncRxJob>();
        let ab = Arc::clone(aborted);
        let handle = std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                for mut job in rx {
                    let res = (|| -> Result<Vec<u8>, String> {
                        super::wait_slot_state(
                            &ab,
                            &job.ring,
                            job.slot,
                            SLOT_READY,
                            job.timeout,
                            &job.what,
                        )?;
                        let (got_tag, got_bytes, want_checksum, has_checksum) = {
                            let sh = job.ring.slot_header(job.slot);
                            let kind = TransferKind::from_u16(sh.kind).ok_or_else(|| {
                                job.ring.abort();
                                format!("{}: corrupt transfer kind {}", job.what, sh.kind)
                            })?;
                            (
                                TransferTag {
                                    step_seq: sh.step_seq,
                                    lane_mask: sh.lane_mask,
                                    stage_hop: sh.stage_hop,
                                    kind,
                                },
                                sh.bytes,
                                sh.checksum,
                                (sh.flags & SLOT_FLAG_CHECKSUM) != 0,
                            )
                        };
                        if got_tag != job.tag || got_bytes != job.expected_bytes {
                            job.ring.abort();
                            return Err(format!(
                                "{}: recv mismatch got tag={got_tag:?} bytes={got_bytes}, expected tag={:?} bytes={}",
                                job.what, job.tag, job.expected_bytes
                            ));
                        }
                        // SAFETY: `state == SLOT_READY` (Acquire) grants exclusive read access;
                        // `got_bytes == job.expected_bytes == job.buf.len()`.
                        let copy_res: Result<(), String> = unsafe {
                            let payload = job.ring.slot_payload(job.slot, got_bytes as usize);
                            if job.verify_integrity || has_checksum {
                                if job.verify_integrity && !has_checksum {
                                    job.ring.abort();
                                    return Err(format!(
                                        "{}: expected integrity checksum, but sender omitted it",
                                        job.what
                                    ));
                                }
                                let got_checksum = payload_checksum(payload);
                                if got_checksum != want_checksum {
                                    job.ring.abort();
                                    return Err(format!(
                                        "{}: integrity checksum mismatch got {got_checksum:#018x}, expected {want_checksum:#018x}",
                                        job.what
                                    ));
                                }
                            }
                            job.buf.copy_from_slice(payload);
                            Ok(())
                        };
                        // Release slot immediately so upstream peer can overlap the next hop!
                        job.ring
                            .slot_header(job.slot)
                            .state
                            .store(SLOT_EMPTY, Ordering::Release);
                        job.ring.ring_header().rx_count.fetch_add(1, Ordering::Relaxed);
                        copy_res?;
                        Ok(job.buf)
                    })();
                    let _ = job.done_tx.send(res);
                }
            })
            .map_err(|e| format!("spawn {name}: {e}"))?;
        *slot = Some(AsyncPump { tx: Some(tx), handle: Some(handle) });
    }
    slot.as_ref()
        .and_then(|p| p.tx.as_ref())
        .ok_or_else(|| format!("{name} already shut down"))
}

impl<M: CardMemoryIo> HostMemoryTransport<M> {
    pub(super) fn begin_send_async(
        &mut self,
        dst_rank: CardRank,
        src: CardSpan,
        tag: TransferTag,
        bank: BorderBank,
    ) -> Result<AsyncTransferToken, String> {
        let started_at = Instant::now();
        if self.aborted.load(Ordering::Acquire) {
            return Err(format!("rank {} host async send aborted", self.rank.0));
        }
        let steps = tag.kind == TransferKind::ForwardResidual && !self.step_tx.is_empty();
        let (ring, slot) = {
            let map = if steps { &mut self.step_tx } else { &mut self.tx };
            let link = map.get_mut(&dst_rank).ok_or_else(|| {
                format!(
                    "rank {} has no host-memory TX link to rank {}",
                    self.rank.0, dst_rank.0
                )
            })?;
            let hdr = link.ring.ring_header();
            let cap = hdr.slot_payload_bytes;
            if src.bytes == 0 || src.bytes > cap {
                return Err(format!(
                    "rank {} -> {} send bytes {} outside slot capacity 1..={cap}",
                    self.rank.0, dst_rank.0, src.bytes
                ));
            }
            let slots = hdr.ring_slots as usize;
            (Arc::clone(&link.ring), link.cursor % slots)
        };
        {
            let tr = self.async_state.bank_tracker_mut(tag.kind);
            if tr.tx_state(bank) == BorderBankState::Free {
                tr.begin_compute_tx(bank, tag.step_seq)?;
                tr.finish_compute_tx(bank, tag.step_seq)?;
            }
            tr.begin_send(bank, tag.step_seq)?;
        }

        let mut payload =
            HostAsyncState::take_pool_buf(&mut self.async_state.tx_buf_pool, src.bytes as usize);
        let dma_start = Instant::now();
        if let Err(e) = self.io.read_from_card(src, &mut payload) {
            HostAsyncState::recycle_pool_buf(&mut self.async_state.tx_buf_pool, payload);
            self.async_state.bank_tracker_mut(tag.kind).cancel_tx(bank);
            return Err(e);
        }
        let dma_us = dma_start.elapsed().as_secs_f64() * 1e6;

        let (done_tx, done_rx) = mpsc::channel();
        let what = format!(
            "host async send rank {} -> {} seq {}",
            self.rank.0, dst_rank.0, tag.step_seq
        );
        let pump_slot = if steps {
            &mut self.async_state.step_tx_pump
        } else {
            &mut self.async_state.tile_tx_pump
        };
        let pump_name = if steps {
            format!("host-step-tx-r{}", self.rank.0)
        } else {
            format!("host-tile-tx-r{}", self.rank.0)
        };
        let tx_sender = match ensure_tx_pump(pump_slot, &self.aborted, &pump_name) {
            Ok(s) => s,
            Err(e) => {
                HostAsyncState::recycle_pool_buf(&mut self.async_state.tx_buf_pool, payload);
                self.async_state.bank_tracker_mut(tag.kind).cancel_tx(bank);
                return Err(e);
            }
        };
        let job = AsyncTxJob {
            ring,
            slot,
            tag,
            payload,
            verify_integrity: self.verify_integrity,
            timeout: self.timeout,
            started_at,
            dma_us,
            what,
            done_tx,
        };
        if tx_sender.send(job).is_err() {
            self.async_state.bank_tracker_mut(tag.kind).cancel_tx(bank);
            return Err(format!("rank {} async TX pump disconnected", self.rank.0));
        }

        let map = if steps { &mut self.step_tx } else { &mut self.tx };
        let link = map.get_mut(&dst_rank).expect("link checked above");
        link.cursor = link.cursor.wrapping_add(1);

        let id = self.async_state.alloc_token_id();
        let token = AsyncTransferToken {
            id,
            peer: dst_rank,
            tag,
            bank,
            bytes: src.bytes,
            is_send: true,
            way: TransportKind::HostMemory,
        };
        self.async_state.pending_tx.insert(
            id,
            PendingHostTx {
                token,
                rx: done_rx,
                completed: None,
            },
        );
        Ok(token)
    }

    pub(super) fn finish_send_async(&mut self, token: AsyncTransferToken) -> Result<HopTiming, String> {
        if !token.is_send {
            return Err("finish_send called with RX token".into());
        }
        let op = self
            .async_state
            .pending_tx
            .remove(&token.id)
            .ok_or_else(|| format!("unknown host async TX token {}", token.id))?;
        let res = match op.completed {
            Some(r) => r,
            None => op.rx.recv().map_err(|_| {
                format!(
                    "rank {} async TX pump dropped before completing seq {}",
                    self.rank.0, token.tag.step_seq
                )
            })?,
        };
        match res {
            Ok((timing, buf)) => {
                HostAsyncState::recycle_pool_buf(&mut self.async_state.tx_buf_pool, buf);
                self.async_state
                    .bank_tracker_mut(token.tag.kind)
                    .finish_send(token.bank, token.tag.step_seq)?;
                Ok(timing)
            }
            Err(e) => {
                self.async_state
                    .bank_tracker_mut(token.tag.kind)
                    .cancel_tx(token.bank);
                Err(e)
            }
        }
    }

    pub(super) fn begin_recv_async(
        &mut self,
        src_rank: CardRank,
        dst: CardSpan,
        tag: TransferTag,
        bank: BorderBank,
    ) -> Result<AsyncTransferToken, String> {
        let started_at = Instant::now();
        if self.aborted.load(Ordering::Acquire) {
            return Err(format!("rank {} host async recv aborted", self.rank.0));
        }
        let steps = tag.kind == TransferKind::ForwardResidual && !self.step_rx.is_empty();
        let (ring, slot) = {
            let map = if steps { &mut self.step_rx } else { &mut self.rx };
            let link = map.get_mut(&src_rank).ok_or_else(|| {
                format!(
                    "rank {} has no host-memory RX link from rank {}",
                    self.rank.0, src_rank.0
                )
            })?;
            let hdr = link.ring.ring_header();
            let cap = hdr.slot_payload_bytes;
            if dst.bytes == 0 || dst.bytes > cap {
                return Err(format!(
                    "rank {} <- {} recv bytes {} outside slot capacity 1..={cap}",
                    self.rank.0, src_rank.0, dst.bytes
                ));
            }
            let slots = hdr.ring_slots as usize;
            (Arc::clone(&link.ring), link.cursor % slots)
        };
        self.async_state
            .bank_tracker_mut(tag.kind)
            .begin_recv(bank, tag.step_seq)?;

        let buf =
            HostAsyncState::take_pool_buf(&mut self.async_state.rx_buf_pool, dst.bytes as usize);
        let (done_tx, done_rx) = mpsc::channel();
        let what = format!(
            "host async recv rank {} <- {} seq {}",
            self.rank.0, src_rank.0, tag.step_seq
        );
        let pump_slot = if steps {
            &mut self.async_state.step_rx_pump
        } else {
            &mut self.async_state.tile_rx_pump
        };
        let pump_name = if steps {
            format!("host-step-rx-r{}", self.rank.0)
        } else {
            format!("host-tile-rx-r{}", self.rank.0)
        };
        let rx_sender = match ensure_rx_pump(pump_slot, &self.aborted, &pump_name) {
            Ok(s) => s,
            Err(e) => {
                HostAsyncState::recycle_pool_buf(&mut self.async_state.rx_buf_pool, buf);
                self.async_state.bank_tracker_mut(tag.kind).cancel_rx(bank);
                return Err(e);
            }
        };
        let job = AsyncRxJob {
            ring,
            slot,
            tag,
            expected_bytes: dst.bytes,
            verify_integrity: self.verify_integrity,
            timeout: self.timeout,
            what,
            buf,
            done_tx,
        };
        if rx_sender.send(job).is_err() {
            self.async_state.bank_tracker_mut(tag.kind).cancel_rx(bank);
            return Err(format!("rank {} async RX pump disconnected", self.rank.0));
        }

        let map = if steps { &mut self.step_rx } else { &mut self.rx };
        let link = map.get_mut(&src_rank).expect("link checked above");
        link.cursor = link.cursor.wrapping_add(1);

        let id = self.async_state.alloc_token_id();
        let token = AsyncTransferToken {
            id,
            peer: src_rank,
            tag,
            bank,
            bytes: dst.bytes,
            is_send: false,
            way: TransportKind::HostMemory,
        };
        self.async_state.pending_rx.insert(
            id,
            PendingHostRx {
                token,
                dst,
                started_at,
                rx: done_rx,
                completed: None,
            },
        );
        Ok(token)
    }

    pub(super) fn finish_recv_async(&mut self, token: AsyncTransferToken) -> Result<HopTiming, String> {
        if token.is_send {
            return Err("finish_recv called with TX token".into());
        }
        let op = self
            .async_state
            .pending_rx
            .remove(&token.id)
            .ok_or_else(|| format!("unknown host async RX token {}", token.id))?;
        let buf_res = match op.completed {
            Some(r) => r,
            None => op.rx.recv().map_err(|_| {
                format!(
                    "rank {} async RX pump dropped before completing seq {}",
                    self.rank.0, token.tag.step_seq
                )
            })?,
        };
        let buf = match buf_res {
            Ok(b) => b,
            Err(e) => {
                self.async_state
                    .bank_tracker_mut(token.tag.kind)
                    .cancel_rx(token.bank);
                return Err(e);
            }
        };
        let dma_start = Instant::now();
        let write_res = self.io.write_to_card(op.dst, &buf);
        let dma_us = dma_start.elapsed().as_secs_f64() * 1e6;
        HostAsyncState::recycle_pool_buf(&mut self.async_state.rx_buf_pool, buf);
        if let Err(e) = write_res {
            self.async_state
                .bank_tracker_mut(token.tag.kind)
                .cancel_rx(token.bank);
            return Err(e);
        }
        let tr = self.async_state.bank_tracker_mut(token.tag.kind);
        tr.finish_recv(token.bank, token.tag.step_seq)?;
        tr.begin_compute_rx(token.bank, token.tag.step_seq)?;
        tr.finish_compute_rx(token.bank, token.tag.step_seq)?;
        Ok(HopTiming {
            bytes: token.bytes,
            elapsed_us: op.started_at.elapsed().as_secs_f64() * 1e6,
            dma_us,
        })
    }

    pub(super) fn poll_transfer_async(&mut self, token: AsyncTransferToken) -> Result<bool, String> {
        if token.is_send {
            let Some(op) = self.async_state.pending_tx.get_mut(&token.id) else {
                return Err(format!("unknown host async TX token {}", token.id));
            };
            if op.completed.is_some() {
                return Ok(true);
            }
            match op.rx.try_recv() {
                Ok(res) => {
                    op.completed = Some(res);
                    Ok(true)
                }
                Err(mpsc::TryRecvError::Empty) => Ok(false),
                Err(mpsc::TryRecvError::Disconnected) => {
                    Err(format!("rank {} async TX pump disconnected", self.rank.0))
                }
            }
        } else {
            let Some(op) = self.async_state.pending_rx.get_mut(&token.id) else {
                return Err(format!("unknown host async RX token {}", token.id));
            };
            if op.completed.is_some() {
                return Ok(true);
            }
            match op.rx.try_recv() {
                Ok(res) => {
                    op.completed = Some(res);
                    Ok(true)
                }
                Err(mpsc::TryRecvError::Empty) => Ok(false),
                Err(mpsc::TryRecvError::Disconnected) => {
                    Err(format!("rank {} async RX pump disconnected", self.rank.0))
                }
            }
        }
    }

    pub(super) fn drain_async_on_close(&mut self) {
        let tx_tokens: Vec<_> = self.async_state.pending_tx.values().map(|p| p.token).collect();
        for tok in tx_tokens {
            let _ = self.finish_send_async(tok);
        }
        let rx_tokens: Vec<_> = self.async_state.pending_rx.values().map(|p| p.token).collect();
        for tok in rx_tokens {
            let _ = self.finish_recv_async(tok);
        }
        self.async_state.shutdown_pumps();
        self.async_state.tile_banks.reset_after_drain();
        self.async_state.step_banks.reset_after_drain();
    }
}
