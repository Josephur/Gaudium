//! What a copy between device memory and host memory moves ([`Piece`]), and its counters ([`XferStats`]).

/// One device range and where its bytes live on the host.
#[derive(Debug, Clone, Copy)]
pub struct Piece {
    pub dev: u64,
    pub host: *mut u8,
    pub len: usize,
}

/// Counters of one copy.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct XferStats {
    pub bytes: u64,
    /// DMA commands issued.
    pub commands: u64,
    /// Whole copy, first byte to last synchronisation.
    pub wall_s: f64,
    /// Host time copying between the ring and host memory.
    pub copy_s: f64,
    /// Host time waiting for the link.
    pub wait_s: f64,
    /// Thread time spent on checksums, summed over the threads that ran beside the transfers.
    pub sum_s: f64,
}

impl XferStats {
    /// Bytes per second of the whole copy (0 for an empty one).
    pub fn rate(&self) -> u64 {
        if self.bytes == 0 || self.wall_s <= 0.0 {
            return 0;
        }
        (self.bytes as f64 / self.wall_s) as u64
    }

    pub fn add(&mut self, o: &XferStats) {
        self.bytes += o.bytes;
        self.commands += o.commands;
        self.wall_s += o.wall_s;
        self.copy_s += o.copy_s;
        self.wait_s += o.wait_s;
    }
}
