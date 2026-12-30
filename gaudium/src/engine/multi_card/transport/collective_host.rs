//! Exchanges between several cards through host memory ([`super::collective_arena`]).

use super::collective_arena::{
    CardCollective, ExchangeTag, ShmCollectiveArena, StepDecision, MAX_COLLECTIVE_RANKS,
};
use super::shm_ring::{payload_checksum, SLOT_FLAG_CHECKSUM};
use super::{CardMemoryIo, CardRank, CardSpan, HopTiming, TransportKind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Host-memory collective group (`TransportKind::HostMemory`, default for `world_size = 2..=8`).
///
/// Uses one shared 2-bank [`ShmCollectiveArena`] (`memfd` across worker processes or heap for
/// tests) with optional per-rank 64-bit integrity verification and clean peer-abort wakeup.
pub struct HostCollectiveGroup<M: CardMemoryIo> {
    rank: CardRank,
    world_size: usize,
    timeout: Duration,
    verify_integrity: bool,
    io: M,
    arena: Arc<ShmCollectiveArena>,
    last_seq: u64,
    last_barrier_seq: u64,
    active_step: Option<(u64, u32)>,
    step_exchanges_done: u32,
    scratch: Vec<u8>,
    aborted: Arc<AtomicBool>,
}

impl<M: CardMemoryIo> HostCollectiveGroup<M> {
    pub fn new(
        rank: CardRank,
        world_size: usize,
        timeout: Duration,
        io: M,
        arena: Arc<ShmCollectiveArena>,
    ) -> Result<Self, String> {
        if !(1..=MAX_COLLECTIVE_RANKS).contains(&world_size) || rank.0 >= world_size {
            return Err(format!(
                "invalid HostCollectiveGroup rank {} / world_size {world_size}",
                rank.0
            ));
        }
        if timeout.is_zero() {
            return Err("HostCollectiveGroup timeout must be > 0".into());
        }
        if arena.header().world_size as usize != world_size {
            return Err(format!(
                "collective arena world_size {} != {world_size}",
                arena.header().world_size
            ));
        }
        Ok(Self {
            rank,
            world_size,
            timeout,
            verify_integrity: false,
            io,
            arena,
            last_seq: 0,
            last_barrier_seq: 0,
            active_step: None,
            step_exchanges_done: 0,
            scratch: Vec::new(),
            aborted: Arc::new(AtomicBool::new(false)),
        })
    }

    pub fn with_integrity_check(mut self, enabled: bool) -> Self {
        self.verify_integrity = enabled;
        self
    }

    pub fn io_mut(&mut self) -> &mut M {
        &mut self.io
    }

    pub fn last_exchange_seq(&self) -> u64 {
        self.last_seq
    }

    pub fn step_exchanges_done(&self) -> u32 {
        self.step_exchanges_done
    }

    fn wait_table_peers(
        rank: CardRank,
        aborted: &AtomicBool,
        arena: &ShmCollectiveArena,
        world_size: usize,
        table: &[AtomicU64; MAX_COLLECTIVE_RANKS],
        want_seq: u64,
        timeout: Duration,
        ctx_desc: &str,
    ) -> Result<(), String> {
        let start = Instant::now();
        let mut spins = 0u32;
        loop {
            if aborted.load(Ordering::Acquire) || arena.is_aborted() {
                return Err(format!(
                    "card {} {ctx_desc}: collective aborted by peer failure or shutdown",
                    rank.0
                ));
            }
            let mut all_ok = true;
            for r in 0..world_size {
                if table[r].load(Ordering::Acquire) < want_seq {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                return Ok(());
            }
            if start.elapsed() >= timeout {
                let missing: Vec<usize> = (0..world_size)
                    .filter(|&r| table[r].load(Ordering::Acquire) < want_seq)
                    .collect();
                arena.abort();
                return Err(format!(
                    "card {} {ctx_desc}: collective timed out after {timeout:?} (waiting for peers {missing:?})",
                    rank.0
                ));
            }
            spins += 1;
            if spins < 2000 {
                std::hint::spin_loop();
            } else {
                std::thread::sleep(Duration::from_micros(50));
            }
        }
    }

    fn begin_exchange(
        &mut self,
        tag: ExchangeTag,
        shard_bytes: u64,
        what: &str,
    ) -> Result<usize, String> {
        if tag.seq == 0 || tag.seq <= self.last_seq {
            self.arena.abort();
            return Err(format!(
                "card {} exchange seq={} layer={} ({what}): seq must be strictly > last_seq {}",
                self.rank.0, tag.seq, tag.layer, self.last_seq
            ));
        }
        if let Some((step_seq, expected)) = self.active_step {
            if self.step_exchanges_done >= expected {
                self.arena.abort();
                return Err(format!(
                    "card {} exchange seq={} layer={} ({what}): exceeded step_seq={step_seq} fixed budget of {expected} exchanges",
                    self.rank.0, tag.seq, tag.layer
                ));
            }
        }
        let cap = self.arena.header().max_shard_bytes;
        if shard_bytes == 0 || shard_bytes > cap {
            self.arena.abort();
            return Err(format!(
                "card {} exchange seq={} layer={} ({what}): shard bytes {shard_bytes} outside collective slot capacity 1..={cap}",
                self.rank.0, tag.seq, tag.layer
            ));
        }
        let bank = (tag.seq as usize) & 1;
        if tag.seq > 2 {
            // Ping-pong bank reuse invariant: wait until every peer finished consuming `seq - 2`.
            let desc = format!("exchange seq={} layer={} ({what} bank-reuse)", tag.seq, tag.layer);
            Self::wait_table_peers(
                self.rank,
                &self.aborted,
                &self.arena,
                self.world_size,
                &self.arena.header().done_seq[bank],
                tag.seq - 2,
                self.timeout,
                &desc,
            )?;
        }
        Ok(bank)
    }

    fn verify_peer_slot<'a>(
        arena: &'a ShmCollectiveArena,
        rank: CardRank,
        verify_integrity: bool,
        bank: usize,
        peer: usize,
        tag: ExchangeTag,
        want_bytes: u64,
    ) -> Result<&'a [u8], String> {
        let sh = arena.slot_header(bank, peer);
        if sh.seq != tag.seq || sh.layer != tag.layer || sh.bytes != want_bytes {
            arena.abort();
            return Err(format!(
                "card {} exchange seq={} layer={} mismatch from peer {peer}: got seq={} layer={} bytes={}, expected bytes={want_bytes}",
                rank.0, tag.seq, tag.layer, sh.seq, sh.layer, sh.bytes
            ));
        }
        let has_ck = (sh.flags & SLOT_FLAG_CHECKSUM) != 0;
        // SAFETY: `ready_seq[bank][peer] >= tag.seq` observed with Acquire; `want_bytes <= max_shard_bytes`.
        let payload = unsafe { arena.slot_payload(bank, peer, want_bytes as usize) };
        if verify_integrity || has_ck {
            if verify_integrity && !has_ck {
                arena.abort();
                return Err(format!(
                    "card {} exchange seq={} layer={} expected integrity checksum from peer {peer}, but sender omitted it",
                    rank.0, tag.seq, tag.layer
                ));
            }
            let got = payload_checksum(payload);
            if got != sh.checksum {
                arena.abort();
                return Err(format!(
                    "card {} exchange seq={} layer={} integrity checksum mismatch from peer {peer}: got {got:#018x}, expected {:#018x}",
                    rank.0, tag.seq, tag.layer, sh.checksum
                ));
            }
        }
        Ok(payload)
    }

    fn finish_exchange(&mut self, bank: usize, tag: ExchangeTag) {
        self.arena.header().done_seq[bank][self.rank.0].store(tag.seq, Ordering::Release);
        self.last_seq = tag.seq;
        self.step_exchanges_done = self.step_exchanges_done.saturating_add(1);
    }
}

impl<M: CardMemoryIo + Send> CardCollective for HostCollectiveGroup<M> {
    fn kind(&self) -> TransportKind {
        TransportKind::HostMemory
    }

    fn rank(&self) -> CardRank {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn barrier_ready(&mut self, decision: &StepDecision) -> Result<(), String> {
        if decision.step_seq == 0 || decision.step_seq <= self.last_barrier_seq {
            self.arena.abort();
            return Err(format!(
                "card {} step_seq={} barrier_ready: step_seq must be strictly > last_barrier_seq {}",
                self.rank.0, decision.step_seq, self.last_barrier_seq
            ));
        }
        if !decision.drafts_enabled && decision.draft_count != 0 {
            self.arena.abort();
            return Err(format!(
                "card {} step_seq={} barrier_ready: draft_count={} while drafts_enabled=false",
                self.rank.0, decision.step_seq, decision.draft_count
            ));
        }
        if (decision.stop || decision.cancel) && decision.expected_exchanges != 0 {
            self.arena.abort();
            return Err(format!(
                "card {} step_seq={} barrier_ready: stop/cancel step must have expected_exchanges=0, got {}",
                self.rank.0, decision.step_seq, decision.expected_exchanges
            ));
        }
        if let Some((prev_step, prev_exp)) = self.active_step {
            if self.step_exchanges_done != prev_exp {
                self.arena.abort();
                return Err(format!(
                    "card {} step_seq={prev_step} executed {} exchanges, expected {prev_exp} (refusing step_seq={})",
                    self.rank.0, self.step_exchanges_done, decision.step_seq
                ));
            }
        }

        let bank = (decision.step_seq as usize) & 1;
        if decision.step_seq > 2 {
            let desc = format!("step_seq={} (barrier_ready bank-reuse)", decision.step_seq);
            Self::wait_table_peers(
                self.rank,
                &self.aborted,
                &self.arena,
                self.world_size,
                &self.arena.header().barrier_done_seq[bank],
                decision.step_seq - 2,
                self.timeout,
                &desc,
            )?;
        }

        let digest = decision.digest();
        let hdr = self.arena.header();
        hdr.barrier_digest[bank][self.rank.0].store(digest, Ordering::Relaxed);
        hdr.barrier_ready_seq[bank][self.rank.0].store(decision.step_seq, Ordering::Release);

        let desc = format!("step_seq={} (barrier_ready)", decision.step_seq);
        Self::wait_table_peers(
            self.rank,
            &self.aborted,
            &self.arena,
            self.world_size,
            &hdr.barrier_ready_seq[bank],
            decision.step_seq,
            self.timeout,
            &desc,
        )?;

        for peer in 0..self.world_size {
            let peer_seq = hdr.barrier_ready_seq[bank][peer].load(Ordering::Acquire);
            let peer_digest = hdr.barrier_digest[bank][peer].load(Ordering::Acquire);
            if peer_seq != decision.step_seq || peer_digest != digest {
                self.arena.abort();
                return Err(format!(
                    "card {} step_seq={} decision mismatch with card {peer}: peer seq={peer_seq} digest={peer_digest:#018x}, local digest={digest:#018x} (refused before launch)",
                    self.rank.0, decision.step_seq
                ));
            }
        }

        hdr.barrier_done_seq[bank][self.rank.0].store(decision.step_seq, Ordering::Release);
        self.last_barrier_seq = decision.step_seq;
        self.active_step = Some((decision.step_seq, decision.expected_exchanges));
        self.step_exchanges_done = 0;
        Ok(())
    }

    fn all_gather(
        &mut self,
        local_src: CardSpan,
        gathered_dst: CardSpan,
        tag: ExchangeTag,
    ) -> Result<HopTiming, String> {
        let t0 = Instant::now();
        let shard_bytes = local_src.bytes;
        let expected_dst = shard_bytes
            .checked_mul(self.world_size as u64)
            .ok_or("all_gather gathered_dst bytes overflow")?;
        if gathered_dst.bytes != expected_dst {
            self.arena.abort();
            return Err(format!(
                "card {} exchange seq={} layer={} (all_gather): gathered_dst bytes {} != world_size({}) * local_src({})",
                self.rank.0, tag.seq, tag.layer, gathered_dst.bytes, self.world_size, shard_bytes
            ));
        }
        let bank = self.begin_exchange(tag, shard_bytes, "all_gather")?;

        let dma0 = Instant::now();
        // SAFETY: ping-pong wait guaranteed bank slot `(bank, self.rank.0)` is exclusively writable.
        unsafe {
            let dst = self.arena.slot_payload_mut(bank, self.rank.0, shard_bytes as usize);
            self.io.read_from_card(local_src, dst)?;
            let ck = if self.verify_integrity { payload_checksum(dst) } else { 0 };
            let sh = self.arena.slot_header_mut(bank, self.rank.0);
            sh.seq = tag.seq;
            sh.bytes = shard_bytes;
            sh.checksum = ck;
            sh.flags = if self.verify_integrity { SLOT_FLAG_CHECKSUM } else { 0 };
            sh.layer = tag.layer;
        }
        let mut dma_us = dma0.elapsed().as_secs_f64() * 1e6;
        self.arena.header().ready_seq[bank][self.rank.0].store(tag.seq, Ordering::Release);

        let desc = format!("exchange seq={} layer={} (all_gather)", tag.seq, tag.layer);
        Self::wait_table_peers(
            self.rank,
            &self.aborted,
            &self.arena,
            self.world_size,
            &self.arena.header().ready_seq[bank],
            tag.seq,
            self.timeout,
            &desc,
        )?;

        self.scratch.clear();
        self.scratch.reserve(expected_dst as usize);
        for peer in 0..self.world_size {
            let slice = Self::verify_peer_slot(
                &self.arena,
                self.rank,
                self.verify_integrity,
                bank,
                peer,
                tag,
                shard_bytes,
            )?;
            self.scratch.extend_from_slice(slice);
        }
        let dma1 = Instant::now();
        let write_res = self.io.write_to_card(gathered_dst, &self.scratch);
        dma_us += dma1.elapsed().as_secs_f64() * 1e6;
        self.finish_exchange(bank, tag);
        write_res?;

        Ok(HopTiming {
            bytes: expected_dst,
            elapsed_us: t0.elapsed().as_secs_f64() * 1e6,
            dma_us,
        })
    }

    fn broadcast(
        &mut self,
        root: CardRank,
        buf: CardSpan,
        tag: ExchangeTag,
    ) -> Result<HopTiming, String> {
        let t0 = Instant::now();
        if root.0 >= self.world_size {
            self.arena.abort();
            return Err(format!(
                "card {} exchange seq={} layer={} (broadcast): invalid root {} for world_size {}",
                self.rank.0, tag.seq, tag.layer, root.0, self.world_size
            ));
        }
        let bytes = buf.bytes;
        let bank = self.begin_exchange(tag, bytes, "broadcast")?;

        let mut dma_us = 0.0;
        if self.rank == root {
            let d0 = Instant::now();
            // SAFETY: exclusive writer to `(bank, root.0)` after `begin_exchange`.
            unsafe {
                let dst = self.arena.slot_payload_mut(bank, root.0, bytes as usize);
                self.io.read_from_card(buf, dst)?;
                let ck = if self.verify_integrity { payload_checksum(dst) } else { 0 };
                let sh = self.arena.slot_header_mut(bank, root.0);
                sh.seq = tag.seq;
                sh.bytes = bytes;
                sh.checksum = ck;
                sh.flags = if self.verify_integrity { SLOT_FLAG_CHECKSUM } else { 0 };
                sh.layer = tag.layer;
            }
            dma_us += d0.elapsed().as_secs_f64() * 1e6;
        }
        self.arena.header().ready_seq[bank][self.rank.0].store(tag.seq, Ordering::Release);

        let desc = format!("exchange seq={} layer={} (broadcast)", tag.seq, tag.layer);
        Self::wait_table_peers(
            self.rank,
            &self.aborted,
            &self.arena,
            self.world_size,
            &self.arena.header().ready_seq[bank],
            tag.seq,
            self.timeout,
            &desc,
        )?;

        let write_res = if self.rank != root {
            let slice = Self::verify_peer_slot(
                &self.arena,
                self.rank,
                self.verify_integrity,
                bank,
                root.0,
                tag,
                bytes,
            )?;
            let d1 = Instant::now();
            let r = self.io.write_to_card(buf, slice);
            dma_us += d1.elapsed().as_secs_f64() * 1e6;
            r
        } else {
            Ok(())
        };
        self.finish_exchange(bank, tag);
        write_res?;

        Ok(HopTiming {
            bytes,
            elapsed_us: t0.elapsed().as_secs_f64() * 1e6,
            dma_us,
        })
    }

    fn all_reduce_ordered_f32(
        &mut self,
        local_src: CardSpan,
        dst: CardSpan,
        tag: ExchangeTag,
    ) -> Result<HopTiming, String> {
        let t0 = Instant::now();
        let bytes = local_src.bytes;
        if dst.bytes != bytes || !bytes.is_multiple_of(4) {
            self.arena.abort();
            return Err(format!(
                "card {} exchange seq={} layer={} (all_reduce_ordered_f32): invalid sizes src={} dst={}",
                self.rank.0, tag.seq, tag.layer, bytes, dst.bytes
            ));
        }
        let bank = self.begin_exchange(tag, bytes, "all_reduce_ordered_f32")?;

        let d0 = Instant::now();
        // SAFETY: exclusive writer to `(bank, self.rank.0)` after `begin_exchange`.
        unsafe {
            let slot = self.arena.slot_payload_mut(bank, self.rank.0, bytes as usize);
            self.io.read_from_card(local_src, slot)?;
            let ck = if self.verify_integrity { payload_checksum(slot) } else { 0 };
            let sh = self.arena.slot_header_mut(bank, self.rank.0);
            sh.seq = tag.seq;
            sh.bytes = bytes;
            sh.checksum = ck;
            sh.flags = if self.verify_integrity { SLOT_FLAG_CHECKSUM } else { 0 };
            sh.layer = tag.layer;
        }
        let mut dma_us = d0.elapsed().as_secs_f64() * 1e6;
        self.arena.header().ready_seq[bank][self.rank.0].store(tag.seq, Ordering::Release);

        let desc = format!(
            "exchange seq={} layer={} (all_reduce_ordered_f32)",
            tag.seq, tag.layer
        );
        Self::wait_table_peers(
            self.rank,
            &self.aborted,
            &self.arena,
            self.world_size,
            &self.arena.header().ready_seq[bank],
            tag.seq,
            self.timeout,
            &desc,
        )?;

        let n = (bytes / 4) as usize;
        let mut acc = vec![0.0f32; n];
        for peer in 0..self.world_size {
            let slice = Self::verify_peer_slot(
                &self.arena,
                self.rank,
                self.verify_integrity,
                bank,
                peer,
                tag,
                bytes,
            )?;
            if peer == 0 {
                for (i, ch) in slice.chunks_exact(4).enumerate() {
                    acc[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
            } else {
                for (i, ch) in slice.chunks_exact(4).enumerate() {
                    acc[i] += f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
            }
        }
        self.scratch.clear();
        self.scratch.reserve(bytes as usize);
        for v in acc {
            self.scratch.extend_from_slice(&v.to_le_bytes());
        }
        let d1 = Instant::now();
        let write_res = self.io.write_to_card(dst, &self.scratch);
        dma_us += d1.elapsed().as_secs_f64() * 1e6;
        self.finish_exchange(bank, tag);
        write_res?;

        Ok(HopTiming {
            bytes,
            elapsed_us: t0.elapsed().as_secs_f64() * 1e6,
            dma_us,
        })
    }

    fn all_reduce_ordered_bf16(
        &mut self,
        local_src: CardSpan,
        dst: CardSpan,
        tag: ExchangeTag,
    ) -> Result<HopTiming, String> {
        let t0 = Instant::now();
        let bytes = local_src.bytes;
        if dst.bytes != bytes || !bytes.is_multiple_of(2) {
            self.arena.abort();
            return Err(format!(
                "card {} exchange seq={} layer={} (all_reduce_ordered_bf16): invalid sizes src={} dst={}",
                self.rank.0, tag.seq, tag.layer, bytes, dst.bytes
            ));
        }
        let bank = self.begin_exchange(tag, bytes, "all_reduce_ordered_bf16")?;

        let d0 = Instant::now();
        // SAFETY: exclusive writer to `(bank, self.rank.0)` after `begin_exchange`.
        unsafe {
            let slot = self.arena.slot_payload_mut(bank, self.rank.0, bytes as usize);
            self.io.read_from_card(local_src, slot)?;
            let ck = if self.verify_integrity { payload_checksum(slot) } else { 0 };
            let sh = self.arena.slot_header_mut(bank, self.rank.0);
            sh.seq = tag.seq;
            sh.bytes = bytes;
            sh.checksum = ck;
            sh.flags = if self.verify_integrity { SLOT_FLAG_CHECKSUM } else { 0 };
            sh.layer = tag.layer;
        }
        let mut dma_us = d0.elapsed().as_secs_f64() * 1e6;
        self.arena.header().ready_seq[bank][self.rank.0].store(tag.seq, Ordering::Release);

        let desc = format!(
            "exchange seq={} layer={} (all_reduce_ordered_bf16)",
            tag.seq, tag.layer
        );
        Self::wait_table_peers(
            self.rank,
            &self.aborted,
            &self.arena,
            self.world_size,
            &self.arena.header().ready_seq[bank],
            tag.seq,
            self.timeout,
            &desc,
        )?;

        let n = (bytes / 2) as usize;
        let mut acc = vec![0.0f32; n];
        for peer in 0..self.world_size {
            let slice = Self::verify_peer_slot(
                &self.arena,
                self.rank,
                self.verify_integrity,
                bank,
                peer,
                tag,
                bytes,
            )?;
            if peer == 0 {
                for (i, ch) in slice.chunks_exact(2).enumerate() {
                    acc[i] = crate::fp8::bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                }
            } else {
                for (i, ch) in slice.chunks_exact(2).enumerate() {
                    acc[i] += crate::fp8::bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                }
            }
        }
        self.scratch.clear();
        self.scratch.reserve(bytes as usize);
        for v in acc {
            self.scratch
                .extend_from_slice(&crate::fp8::f32_to_bf16_rne(v).to_le_bytes());
        }
        let d1 = Instant::now();
        let write_res = self.io.write_to_card(dst, &self.scratch);
        dma_us += d1.elapsed().as_secs_f64() * 1e6;
        self.finish_exchange(bank, tag);
        write_res?;

        Ok(HopTiming {
            bytes,
            elapsed_us: t0.elapsed().as_secs_f64() * 1e6,
            dma_us,
        })
    }

    fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
        self.arena.abort();
    }

    fn close(&mut self) -> Result<(), String> {
        // Wait for peers to finish consuming the last 1..2 active banks before releasing mapping.
        for back in 0..2u64 {
            if let Some(s) = self.last_seq.checked_sub(back) {
                if s > 0 && !self.aborted.load(Ordering::Acquire) && !self.arena.is_aborted() {
                    let desc = format!("exchange seq={s} (close drain)");
                    let _ = Self::wait_table_peers(
                        self.rank,
                        &self.aborted,
                        &self.arena,
                        self.world_size,
                        &self.arena.header().done_seq[(s as usize) & 1],
                        s,
                        self.timeout,
                        &desc,
                    );
                }
            }
        }
        self.aborted.store(true, Ordering::Release);
        Ok(())
    }
}
