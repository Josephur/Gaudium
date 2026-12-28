//! Double-buffered (`border_buffers = 2`) asynchronous border bank tracking and
//! bounded background staging helpers for multi-card pipeline overlap.
//!
//! Tracks exact ownership of RX and TX border banks (`0` and `1`) so incoming
//! prefetches (`begin_recv`) and outgoing transmissions (`begin_send`) can
//! overlap with stage compute on the alternate bank with zero aliasing hazards
//! and guaranteed drain on barriers, faults, and teardown (`AGENTS.md §6.6`).

use super::{CardRank, TransferTag, TransportKind};

/// Border buffer bank index (`0` or `1`) for `border_buffers = 2` ping-pong overlap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BorderBank(pub u8);

impl BorderBank {
    /// Number of ping-pong border banks per direction (`RX` and `TX`).
    pub const COUNT: usize = 2;
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    /// Maps a monotonically advancing transfer sequence to bank `0` or `1`.
    #[inline]
    pub const fn from_seq(seq: u64) -> Self {
        Self((seq & 1) as u8)
    }

    /// Validated bank index in `0..2`.
    #[inline]
    pub const fn index(self) -> usize {
        (self.0 & 1) as usize
    }

    /// Returns the alternate ping-pong bank (`0 <-> 1`).
    #[inline]
    pub const fn other(self) -> Self {
        Self((self.0 ^ 1) & 1)
    }
}

/// Token identifying one in-flight asynchronous border transfer initiated by
/// [`super::CardTransport::begin_send`] or [`super::CardTransport::begin_recv`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AsyncTransferToken {
    /// Transport-unique monotonic transfer ID (`>= 1`).
    pub id: u64,
    /// Remote peer rank (`dst_rank` for send, `src_rank` for recv).
    pub peer: CardRank,
    /// Exact `(step_seq, lane_mask, stage_hop, kind)` pairing tag.
    pub tag: TransferTag,
    /// Local border bank (`0` or `1`) owned by this in-flight transfer.
    pub bank: BorderBank,
    /// Exact payload byte count.
    pub bytes: u64,
    /// `true` for TX (`begin_send`), `false` for RX (`begin_recv`).
    pub is_send: bool,
    /// Concrete transport way executing this hop (`HostMemory`, `NicRawDb`, `NicWtd`).
    pub way: TransportKind,
}

/// Exclusive ownership state of one border buffer bank (`RX` or `TX`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BorderBankState {
    /// Unowned and safe to acquire for `begin_recv` (RX) or compute write (TX).
    #[default]
    Free,
    /// Owned exclusively by an in-flight `begin_recv` writing incoming bytes for `step_seq`.
    Receiving(u64),
    /// Incoming bytes for `step_seq` landed (`finish_recv` complete); ready for compute read.
    Ready(u64),
    /// Actively read (RX) or written (TX) by stage compute for `step_seq`.
    Computing(u64),
    /// Stage compute finished writing outgoing bytes for `step_seq`; ready for `begin_send`.
    Computed(u64),
    /// Owned exclusively by an in-flight `begin_send` transmitting `step_seq` to peer.
    Sending(u64),
}

/// Enforces strict `border_buffers = 2` ring conservation and read/write hazard freedom
/// across RX (`rx[0..2]`) and TX (`tx[0..2]`) border banks.
///
/// Invariant (`// TODO(rusty-bends-overhaul):`):
/// - At every transition:
///   `free_rx + inflight_rx + active_rx == 2` and `free_tx + inflight_tx + active_tx == 2`.
/// - No bank in `Receiving`/`Sending` may ever be read or written by compute.
/// - No bank in `Computing`/`Ready`/`Computed` may ever be overwritten by `begin_recv` or
///   re-transmitted before `finish_send`.
/// - Every clean barrier, lane reset/rollback, or teardown requires `is_drained() == true`.
// TODO(rusty-bends-overhaul): BorderBankTracker conserves exactly 2 RX and 2 TX bank slots
// across all transitions and rejects any overlapping compute/DMA/RDMA access to the same bank.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BorderBankTracker {
    rx: [BorderBankState; BorderBank::COUNT],
    tx: [BorderBankState; BorderBank::COUNT],
    rx_bank_hits: [u64; BorderBank::COUNT],
    tx_bank_hits: [u64; BorderBank::COUNT],
    peak_inflight_rx: usize,
    peak_inflight_tx: usize,
}

impl BorderBankTracker {
    pub const fn new() -> Self {
        Self {
            rx: [BorderBankState::Free; BorderBank::COUNT],
            tx: [BorderBankState::Free; BorderBank::COUNT],
            rx_bank_hits: [0; BorderBank::COUNT],
            tx_bank_hits: [0; BorderBank::COUNT],
            peak_inflight_rx: 0,
            peak_inflight_tx: 0,
        }
    }

    pub const fn rx_state(&self, bank: BorderBank) -> BorderBankState {
        self.rx[bank.index()]
    }

    pub const fn tx_state(&self, bank: BorderBank) -> BorderBankState {
        self.tx[bank.index()]
    }

    pub const fn rx_bank_hits(&self) -> [u64; BorderBank::COUNT] {
        self.rx_bank_hits
    }

    pub const fn tx_bank_hits(&self) -> [u64; BorderBank::COUNT] {
        self.tx_bank_hits
    }

    pub const fn peak_inflight_rx(&self) -> usize {
        self.peak_inflight_rx
    }

    pub const fn peak_inflight_tx(&self) -> usize {
        self.peak_inflight_tx
    }

    /// Number of RX banks currently owned by an in-flight `begin_recv`.
    pub fn inflight_rx(&self) -> usize {
        self.rx
            .iter()
            .filter(|s| matches!(s, BorderBankState::Receiving(_)))
            .count()
    }

    /// Number of TX banks currently owned by an in-flight `begin_send`.
    pub fn inflight_tx(&self) -> usize {
        self.tx
            .iter()
            .filter(|s| matches!(s, BorderBankState::Sending(_)))
            .count()
    }

    /// Returns `true` iff every RX and TX bank is `Free` (zero in-flight or active work).
    pub fn is_drained(&self) -> bool {
        self.rx.iter().all(|s| *s == BorderBankState::Free)
            && self.tx.iter().all(|s| *s == BorderBankState::Free)
    }

    /// Checks bank conservation counts (`free + inflight + active == 2` for both RX and TX).
    pub fn assert_conserved(&self) -> Result<(), String> {
        let check = |banks: &[BorderBankState; 2], dir: &str| -> Result<(), String> {
            let mut free = 0usize;
            let mut inflight = 0usize;
            let mut active = 0usize;
            for b in banks {
                match b {
                    BorderBankState::Free => free += 1,
                    BorderBankState::Receiving(_) | BorderBankState::Sending(_) => inflight += 1,
                    BorderBankState::Ready(_)
                    | BorderBankState::Computing(_)
                    | BorderBankState::Computed(_) => active += 1,
                }
            }
            if free + inflight + active != BorderBank::COUNT {
                return Err(format!(
                    "border {dir} bank conservation violated: free={free} inflight={inflight} active={active}"
                ));
            }
            Ok(())
        };
        check(&self.rx, "RX")?;
        check(&self.tx, "TX")
    }

    // ---- RX lifecycle: Free -> Receiving(seq) -> Ready(seq) -> Computing(seq) -> Free ----

    pub fn begin_recv(&mut self, bank: BorderBank, seq: u64) -> Result<(), String> {
        let idx = bank.index();
        if self.rx[idx] != BorderBankState::Free {
            return Err(format!(
                "RX bank {idx} cannot start recv(seq={seq}): current state {:?}",
                self.rx[idx]
            ));
        }
        self.rx[idx] = BorderBankState::Receiving(seq);
        self.rx_bank_hits[idx] += 1;
        let inflight = self.inflight_rx();
        if inflight > self.peak_inflight_rx {
            self.peak_inflight_rx = inflight;
        }
        Ok(())
    }

    pub fn finish_recv(&mut self, bank: BorderBank, seq: u64) -> Result<(), String> {
        let idx = bank.index();
        if self.rx[idx] != BorderBankState::Receiving(seq) {
            return Err(format!(
                "RX bank {idx} cannot finish recv(seq={seq}): current state {:?}",
                self.rx[idx]
            ));
        }
        self.rx[idx] = BorderBankState::Ready(seq);
        Ok(())
    }

    pub fn begin_compute_rx(&mut self, bank: BorderBank, seq: u64) -> Result<(), String> {
        let idx = bank.index();
        if self.rx[idx] != BorderBankState::Ready(seq) {
            return Err(format!(
                "RX bank {idx} cannot enter compute(seq={seq}): current state {:?}",
                self.rx[idx]
            ));
        }
        self.rx[idx] = BorderBankState::Computing(seq);
        Ok(())
    }

    pub fn finish_compute_rx(&mut self, bank: BorderBank, seq: u64) -> Result<(), String> {
        let idx = bank.index();
        if self.rx[idx] != BorderBankState::Computing(seq) {
            return Err(format!(
                "RX bank {idx} cannot release compute(seq={seq}): current state {:?}",
                self.rx[idx]
            ));
        }
        self.rx[idx] = BorderBankState::Free;
        Ok(())
    }

    /// Cancels/drops an in-flight or ready RX bank on abort/teardown.
    pub fn cancel_rx(&mut self, bank: BorderBank) {
        self.rx[bank.index()] = BorderBankState::Free;
    }

    // ---- TX lifecycle: Free -> Computing(seq) -> Computed(seq) -> Sending(seq) -> Free ----

    pub fn begin_compute_tx(&mut self, bank: BorderBank, seq: u64) -> Result<(), String> {
        let idx = bank.index();
        if self.tx[idx] != BorderBankState::Free {
            return Err(format!(
                "TX bank {idx} cannot enter compute(seq={seq}): current state {:?} (still in flight!)",
                self.tx[idx]
            ));
        }
        self.tx[idx] = BorderBankState::Computing(seq);
        Ok(())
    }

    pub fn finish_compute_tx(&mut self, bank: BorderBank, seq: u64) -> Result<(), String> {
        let idx = bank.index();
        if self.tx[idx] != BorderBankState::Computing(seq) {
            return Err(format!(
                "TX bank {idx} cannot finish compute(seq={seq}): current state {:?}",
                self.tx[idx]
            ));
        }
        self.tx[idx] = BorderBankState::Computed(seq);
        Ok(())
    }

    pub fn begin_send(&mut self, bank: BorderBank, seq: u64) -> Result<(), String> {
        let idx = bank.index();
        if self.tx[idx] != BorderBankState::Computed(seq) {
            return Err(format!(
                "TX bank {idx} cannot start send(seq={seq}): current state {:?}",
                self.tx[idx]
            ));
        }
        self.tx[idx] = BorderBankState::Sending(seq);
        self.tx_bank_hits[idx] += 1;
        let inflight = self.inflight_tx();
        if inflight > self.peak_inflight_tx {
            self.peak_inflight_tx = inflight;
        }
        Ok(())
    }

    pub fn finish_send(&mut self, bank: BorderBank, seq: u64) -> Result<(), String> {
        let idx = bank.index();
        if self.tx[idx] != BorderBankState::Sending(seq) {
            return Err(format!(
                "TX bank {idx} cannot finish send(seq={seq}): current state {:?}",
                self.tx[idx]
            ));
        }
        self.tx[idx] = BorderBankState::Free;
        Ok(())
    }

    /// Releases a TX bank if compute failed before `begin_send`.
    pub fn cancel_tx(&mut self, bank: BorderBank) {
        self.tx[bank.index()] = BorderBankState::Free;
    }

    /// Resets all banks to `Free` after transport abort & full hardware drain.
    pub fn reset_after_drain(&mut self) {
        self.rx = [BorderBankState::Free; BorderBank::COUNT];
        self.tx = [BorderBankState::Free; BorderBank::COUNT];
    }
}
