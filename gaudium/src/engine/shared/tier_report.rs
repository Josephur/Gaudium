//! Where the rows of a prompt came from and what a host tier measured: what a request reports about its reuse.

/// Where the rows of a request's prompt came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tier {
    /// All prefilled.
    #[default]
    Prefilled,
    /// The first rows were still on the device.
    Device,
    /// The first rows were copied back from host memory.
    Host,
}

impl Tier {
    /// The tier of a request that reused `reused` rows, `restored`: after a restore from host
    /// memory (the verified `hc_tier`).
    pub fn of(restored: bool, reused: u64) -> Self {
        match crate::decisions::hc_tier(restored, reused) {
            crate::decisions::HcTier::HcPrefilled => Self::Prefilled,
            crate::decisions::HcTier::HcFromDevice => Self::Device,
            crate::decisions::HcTier::HcFromHost => Self::Host,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Prefilled => "prefilled",
            Self::Device => "device",
            Self::Host => "host",
        }
    }
}

/// What the tier did for one request.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TierReport {
    pub tier: Tier,
    /// The restore, inside the request's time to first token.
    pub restore_ms: f64,
    pub restore_bytes: u64,
    /// Rows the restore made resumable beyond what the device held.
    pub restore_rows: u64,
    /// A save the request paid for before it overwrote kept positions.
    pub save_ms: f64,
    pub save_bytes: u64,
}

/// Measured rates of this engine: copies in bytes per second, prefill in rows per second
/// (0 = not measured yet).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Rates {
    pub to_host: u64,
    pub to_device: u64,
    pub prefill_rows: u64,
}

/// What a loaded engine's tier measured and what its entries cost, with its last request.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TierFacts {
    pub rates: Rates,
    /// Host bytes per saved prompt row (K/V rows), per kept position, and of the drafter rings.
    pub bytes_per_row: u64,
    pub bytes_per_state: u64,
    pub ring_bytes: u64,
    pub last: TierReport,
}
