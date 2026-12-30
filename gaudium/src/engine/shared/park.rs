//! What a load plans for parking held prompts and what parking did for one request.

use crate::decisions::pc_boundary;

/// What a load plans for parking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParkPlan {
    /// Slots the arena holds.
    pub slots: u64,
    pub slot_bytes: u64,
    /// Whole prefill tiles of a prompt one slot holds.
    pub cap_tiles: u64,
    /// Runs of a slot: one per K/V cache and head.
    pub runs: u64,
    /// Bytes of one tile's rows of one run.
    pub piece: u64,
    pub state_bytes: u64,
    pub ring_bytes: u64,
    pub tile: u64,
}

impl ParkPlan {
    /// Bytes of the arena.
    pub fn bytes(&self) -> u64 {
        self.slots * self.slot_bytes
    }

    /// Rows of a prompt one slot holds.
    pub fn slot_rows(&self) -> u64 {
        pc_boundary(self.cap_tiles, self.tile)
    }
}

/// What parking did for one request.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ParkReport {
    /// The held prompt was copied into a slot before this request overwrote it.
    pub parked: bool,
    pub park_bytes: u64,
    pub park_ms: f64,
    /// The start of this request's prompt was copied back from a slot.
    pub restored: bool,
    pub restore_bytes: u64,
    pub restore_ms: f64,
    /// Rows the restore made resumable beyond what the device held.
    pub restore_rows: u64,
    /// Tiles of the restored prefix that were not copied (the device held them already).
    pub restore_skipped_tiles: u64,
    /// The copies of this request went to the network DMA engines.
    pub edma: bool,
    /// Of the copies: handing the commands over, and waiting for the device.
    pub submit_ms: f64,
    pub wait_ms: f64,
}

impl ParkReport {
    /// The report as words (times by their bits), for a worker process's reply.
    pub fn words(&self) -> [u64; 11] {
        [
            u64::from(self.parked),
            self.park_bytes,
            self.park_ms.to_bits(),
            u64::from(self.restored),
            self.restore_bytes,
            self.restore_ms.to_bits(),
            self.restore_rows,
            self.restore_skipped_tiles,
            u64::from(self.edma),
            self.submit_ms.to_bits(),
            self.wait_ms.to_bits(),
        ]
    }

    /// The report [`Self::words`] wrote.
    pub fn of_words(w: [u64; 11]) -> Self {
        Self {
            parked: w[0] != 0,
            park_bytes: w[1],
            park_ms: f64::from_bits(w[2]),
            restored: w[3] != 0,
            restore_bytes: w[4],
            restore_ms: f64::from_bits(w[5]),
            restore_rows: w[6],
            restore_skipped_tiles: w[7],
            edma: w[8] != 0,
            submit_ms: f64::from_bits(w[9]),
            wait_ms: f64::from_bits(w[10]),
        }
    }
}
