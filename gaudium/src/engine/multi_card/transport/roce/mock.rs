//! Deterministic in-process HLS2 scale-up RoCEv2 fabric simulator for host unit and 4-stage
//! differential parity tests (encodes/decodes real `g2cf_proto::network::wqe::{Tx, Rx, Cqe}`
//! descriptors across 3 striped HLS2 ports with direct rank-to-rank HBM memory buffers).

use super::super::{payload_checksum, TransferKind};
use super::*;
use g2cf_proto::network::wqe::{Cqe, Rx as RxWqe, Tx as TxWqe};
use std::sync::{Arc, Condvar, Mutex};

struct WireFrame {
    tag: TransferTag,
    way: TransportKind,
    bank: BorderBank,
    wqes: Vec<StripedPortWqe>,
    stripes: Vec<Vec<u8>>,
    checksum: Option<u64>,
    ready_at: Instant,
}

struct MockFabricInner {
    /// Per-rank HBM buffers keyed by `(rank, buffer_id)`.
    hbm: BTreeMap<(usize, u32), Vec<u8>>,
    /// Per-rank remote RX span lookup: `(rank, bank, is_step) -> (device_addr, buffer_id, offset)`.
    rx_anchors: BTreeMap<(usize, u8, bool), (u64, u32, u64)>,
    /// Delivered frames waiting for receiver `post_rx` keyed by `(src_rank, dst_rank, seq, kind)`.
    wire: BTreeMap<(usize, usize, u64, u16), WireFrame>,
    /// Optional one-shot corruption hook flipping 1 bit on `(src_rank, step_seq)`.
    corrupt_once: Option<(usize, u64)>,
    aborted: bool,
}

#[derive(Clone)]
pub struct MockScaleUpFabric {
    inner: Arc<(Mutex<MockFabricInner>, Condvar)>,
    wire_delay: Duration,
}

impl MockScaleUpFabric {
    pub fn new(wire_delay: Duration) -> Self {
        Self {
            inner: Arc::new((
                Mutex::new(MockFabricInner {
                    hbm: BTreeMap::new(),
                    rx_anchors: BTreeMap::new(),
                    wire: BTreeMap::new(),
                    corrupt_once: None,
                    aborted: false,
                }),
                Condvar::new(),
            )),
            wire_delay,
        }
    }

    pub fn register_hbm(&self, rank: usize, buffer_id: u32, bytes: usize) {
        let mut g = self.inner.0.lock().unwrap();
        g.hbm.insert((rank, buffer_id), vec![0u8; bytes]);
    }

    pub fn register_rx_anchor(
        &self,
        rank: usize,
        bank: BorderBank,
        is_step: bool,
        device_addr: u64,
        buffer_id: u32,
        offset: u64,
    ) {
        let mut g = self.inner.0.lock().unwrap();
        g.rx_anchors.insert(
            (rank, bank.index() as u8, is_step),
            (device_addr, buffer_id, offset),
        );
    }

    pub fn write_hbm(&self, rank: usize, buffer_id: u32, offset: usize, data: &[u8]) {
        let mut g = self.inner.0.lock().unwrap();
        let buf = g.hbm.get_mut(&(rank, buffer_id)).expect("missing mock HBM");
        buf[offset..offset + data.len()].copy_from_slice(data);
    }

    pub fn read_hbm(&self, rank: usize, buffer_id: u32, offset: usize, len: usize) -> Vec<u8> {
        let g = self.inner.0.lock().unwrap();
        let buf = g.hbm.get(&(rank, buffer_id)).expect("missing mock HBM");
        buf[offset..offset + len].to_vec()
    }

    pub fn inject_bit_flip_once(&self, src_rank: usize, step_seq: u64) {
        self.inner.0.lock().unwrap().corrupt_once = Some((src_rank, step_seq));
    }

    pub fn endpoint(&self, rank: usize) -> MockScaleUpRdmaOps {
        MockScaleUpRdmaOps {
            rank,
            fabric: self.clone(),
            next_ticket: 1,
            tx_tickets: BTreeMap::new(),
            rx_tickets: BTreeMap::new(),
        }
    }
}

struct TxTicketState {
    cqes: Vec<Cqe>,
    ready_at: Instant,
    dma_us: f64,
}

struct RxTicketState {
    src_rank: usize,
    way: TransportKind,
    tag: TransferTag,
    bank: BorderBank,
    dst: CardSpan,
    ports: ([u8; 3], [u8; 3]),
    verify_integrity: bool,
}

pub struct MockScaleUpRdmaOps {
    rank: usize,
    fabric: MockScaleUpFabric,
    next_ticket: u64,
    tx_tickets: BTreeMap<u64, TxTicketState>,
    rx_tickets: BTreeMap<u64, RxTicketState>,
}

impl ScaleUpRdmaOps for MockScaleUpRdmaOps {
    fn remote_rx_span(
        &self,
        dst_rank: CardRank,
        bank: BorderBank,
        kind: TransferKind,
        bytes: u64,
    ) -> Result<CardSpan, String> {
        let is_step = kind == TransferKind::ForwardResidual;
        let g = self.fabric.inner.0.lock().unwrap();
        let &(addr, buf_id, off) = g
            .rx_anchors
            .get(&(dst_rank.0, bank.index() as u8, is_step))
            .ok_or_else(|| {
                format!(
                    "mock fabric missing remote RX anchor for rank {} bank {} is_step={is_step}",
                    dst_rank.0,
                    bank.index()
                )
            })?;
        CardSpan::checked_hbm(addr, buf_id, off, bytes)
    }

    fn post_tx(
        &mut self,
        dst_rank: CardRank,
        way: TransportKind,
        tag: TransferTag,
        bank: BorderBank,
        wqes: &[StripedPortWqe],
        verify_integrity: bool,
    ) -> Result<u64, String> {
        let t0 = Instant::now();
        let mut g = self.fabric.inner.0.lock().unwrap();
        if g.aborted {
            return Err(format!("mock RoCEv2 rank {} aborted", self.rank));
        }
        let mut stripes = Vec::with_capacity(wqes.len());
        let mut full = Vec::new();
        let mut cqes = Vec::with_capacity(wqes.len());
        for (i, w) in wqes.iter().enumerate() {
            let dec_tx = TxWqe::decode(w.tx_words)
                .map_err(|e| format!("mock TxWqe decode stripe {i}: {e:?}"))?;
            let _ = RxWqe::decode(w.rx_words)
                .map_err(|e| format!("mock RxWqe decode stripe {i}: {e:?}"))?;
            let buf = g.hbm.get(&(self.rank, w.local_span.buffer_id)).ok_or_else(|| {
                format!("mock rank {} missing HBM buf {}", self.rank, w.local_span.buffer_id)
            })?;
            let start = w.local_span.offset as usize;
            let end = start + dec_tx.bytes as usize;
            if end > buf.len() {
                return Err("mock RoCEv2 TX HBM read OOB".into());
            }
            let mut slice = buf[start..end].to_vec();
            if verify_integrity {
                full.extend_from_slice(&slice);
            }
            if i == 0 && g.corrupt_once == Some((self.rank, tag.step_seq)) {
                g.corrupt_once = None;
                if let Some(b) = slice.first_mut() {
                    *b ^= 0x01;
                }
            }
            stripes.push(slice);
            let cqe = Cqe {
                requester: true,
                qpn: u32::from(w.local_port),
                index: u32::from(dec_tx.index),
                tag: dec_tx.tag,
                bytes: 0,
            };
            let encoded = cqe.encode().map_err(|e| format!("encode TX CQE: {e:?}"))?;
            cqes.push(Cqe::decode(encoded).map_err(|e| format!("decode TX CQE: {e:?}"))?);
        }
        let checksum = verify_integrity.then(|| payload_checksum(&full));
        let ready_at = Instant::now() + self.fabric.wire_delay;
        g.wire.insert(
            (self.rank, dst_rank.0, tag.step_seq, tag.kind as u16),
            WireFrame {
                tag,
                way,
                bank,
                wqes: wqes.to_vec(),
                stripes,
                checksum,
                ready_at,
            },
        );
        self.fabric.inner.1.notify_all();
        let ticket = self.next_ticket;
        self.next_ticket += 1;
        self.tx_tickets.insert(
            ticket,
            TxTicketState {
                cqes,
                ready_at,
                dma_us: t0.elapsed().as_secs_f64() * 1e6,
            },
        );
        Ok(ticket)
    }

    fn poll_or_wait_tx(
        &mut self,
        ticket: u64,
        blocking: bool,
        timeout: Duration,
    ) -> Result<Option<(Vec<Cqe>, f64)>, String> {
        let Some(st) = self.tx_tickets.get(&ticket) else {
            return Err(format!("unknown mock TX ticket {ticket}"));
        };
        let now = Instant::now();
        if now < st.ready_at {
            if !blocking {
                return Ok(None);
            }
            let wait = st.ready_at.saturating_duration_since(now).min(timeout);
            let (lock, cv) = &*self.fabric.inner;
            let g = lock.lock().unwrap();
            let (g, _) = cv.wait_timeout(g, wait).unwrap();
            if g.aborted {
                return Err(format!("mock RoCEv2 rank {} TX aborted", self.rank));
            }
        }
        let st = self.tx_tickets.remove(&ticket).unwrap();
        Ok(Some((st.cqes, st.dma_us)))
    }

    fn rx_ready(&self, src_rank: CardRank, tag: TransferTag) -> Result<bool, String> {
        let g = self.fabric.inner.0.lock().unwrap();
        if g.aborted {
            return Err(format!("mock RoCEv2 rank {} aborted", self.rank));
        }
        Ok(g.wire
            .contains_key(&(src_rank.0, self.rank, tag.step_seq, tag.kind as u16)))
    }

    fn post_rx(
        &mut self,
        src_rank: CardRank,
        way: TransportKind,
        tag: TransferTag,
        bank: BorderBank,
        dst: CardSpan,
        ports: ([u8; 3], [u8; 3]),
        verify_integrity: bool,
    ) -> Result<u64, String> {
        let ticket = self.next_ticket;
        self.next_ticket += 1;
        self.rx_tickets.insert(
            ticket,
            RxTicketState {
                src_rank: src_rank.0,
                way,
                tag,
                bank,
                dst,
                ports,
                verify_integrity,
            },
        );
        Ok(ticket)
    }

    fn poll_or_wait_rx(
        &mut self,
        ticket: u64,
        blocking: bool,
        timeout: Duration,
    ) -> Result<Option<(Vec<Cqe>, f64)>, String> {
        let Some(st) = self.rx_tickets.get(&ticket) else {
            return Err(format!("unknown mock RX ticket {ticket}"));
        };
        let key = (st.src_rank, self.rank, st.tag.step_seq, st.tag.kind as u16);
        let deadline = Instant::now() + timeout;
        let (lock, cv) = &*self.fabric.inner;
        let mut g = lock.lock().unwrap();
        loop {
            if g.aborted {
                return Err(format!("mock RoCEv2 rank {} RX aborted", self.rank));
            }
            if let Some(frame) = g.wire.get(&key) {
                if Instant::now() >= frame.ready_at {
                    break;
                }
                if !blocking {
                    return Ok(None);
                }
                let rem = frame.ready_at.saturating_duration_since(Instant::now());
                let (ng, _) = cv.wait_timeout(g, rem).unwrap();
                g = ng;
                continue;
            }
            if !blocking {
                return Ok(None);
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err(format!(
                    "mock RoCEv2 rank {} RX timed out waiting for rank {} seq {}",
                    self.rank, st.src_rank, st.tag.step_seq
                ));
            }
            let (ng, _) = cv.wait_timeout(g, rem).unwrap();
            g = ng;
        }
        let st = self.rx_tickets.remove(&ticket).unwrap();
        let frame = g.wire.remove(&key).unwrap();
        if frame.tag != st.tag || frame.way != st.way || frame.bank != st.bank {
            g.aborted = true;
            cv.notify_all();
            return Err(format!(
                "mock RoCEv2 rank {} frame mismatch: got tag={:?} way={:?} bank={:?}, expected tag={:?} way={:?} bank={:?}",
                self.rank, frame.tag, frame.way, frame.bank, st.tag, st.way, st.bank
            ));
        }
        let t0 = Instant::now();
        let mut full = Vec::new();
        let mut cqes = Vec::with_capacity(frame.wqes.len());
        let mut rel = 0usize;
        for (i, (w, bytes)) in frame.wqes.iter().zip(&frame.stripes).enumerate() {
            if w.remote_port != st.ports.0[i] || w.local_port != st.ports.1[i] {
                g.aborted = true;
                cv.notify_all();
                return Err(format!(
                    "mock RoCEv2 rank {} port wiring mismatch on stripe {i}",
                    self.rank
                ));
            }
            if w.remote_span.device_addr != st.dst.device_addr + rel as u64
                || w.remote_span.buffer_id != st.dst.buffer_id
                || w.remote_span.offset != st.dst.offset + rel as u64
            {
                g.aborted = true;
                cv.notify_all();
                return Err("mock RoCEv2 remote HBM target mismatch".into());
            }
            let dec_rx = RxWqe::decode(w.rx_words)
                .map_err(|e| format!("mock RxWqe decode stripe {i}: {e:?}"))?;
            if st.verify_integrity {
                full.extend_from_slice(bytes);
            }
            let buf = g.hbm.get_mut(&(self.rank, st.dst.buffer_id)).ok_or_else(|| {
                format!("mock rank {} missing RX buf {}", self.rank, st.dst.buffer_id)
            })?;
            let dst_start = st.dst.offset as usize + rel;
            let dst_end = dst_start + bytes.len();
            if dst_end > buf.len() {
                return Err("mock RoCEv2 RX HBM write OOB".into());
            }
            buf[dst_start..dst_end].copy_from_slice(bytes);
            rel += bytes.len();
            let cqe = Cqe {
                requester: false,
                qpn: u32::from(w.remote_port),
                index: u32::from(dec_rx.index),
                tag: dec_rx.tag,
                bytes: dec_rx.bytes,
            };
            let enc = cqe.encode().map_err(|e| format!("encode RX CQE: {e:?}"))?;
            cqes.push(Cqe::decode(enc).map_err(|e| format!("decode RX CQE: {e:?}"))?);
        }
        if st.verify_integrity {
            let want = frame.checksum.ok_or_else(|| {
                g.aborted = true;
                cv.notify_all();
                "mock RoCEv2 sender omitted integrity checksum".to_string()
            })?;
            let got = payload_checksum(&full);
            if got != want {
                g.aborted = true;
                cv.notify_all();
                return Err(format!(
                    "mock RoCEv2 rank {} integrity checksum mismatch seq {}: got {got:#018x}, want {want:#018x}",
                    self.rank, st.tag.step_seq
                ));
            }
        }
        Ok(Some((cqes, t0.elapsed().as_secs_f64() * 1e6)))
    }

    fn abort(&self) {
        let (lock, cv) = &*self.fabric.inner;
        lock.lock().unwrap().aborted = true;
        cv.notify_all();
    }

    fn close(&mut self) -> Result<(), String> {
        self.tx_tickets.clear();
        self.rx_tickets.clear();
        Ok(())
    }
}
