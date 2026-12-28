//! Where a load keeps the routed experts that do not fit on the card expanded.

/// [moe] Where the routed experts past `--moe-cache-mb` are kept (`--moe-cache-tier`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoeCacheTier {
    /// The first that the cap and the checkpoint allow: hot, packed slots, slots.
    #[default]
    Auto,
    /// Packed on the card (FP8 codes), with hot slots that keep experts expanded between passes
    /// where the cap has room for them.
    Hot,
    /// Packed on the card (FP8 codes, expanded per pass): refused when they do not fit.
    Packed,
    /// FP8 codes in HBM slots, every expert's codes in host memory.
    PackedSlots,
    /// BF16 experts in HBM slots, every expert in host memory.
    Slots,
}

impl std::str::FromStr for MoeCacheTier {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "hot" => Ok(Self::Hot),
            "packed" => Ok(Self::Packed),
            "packed-slots" => Ok(Self::PackedSlots),
            "slots" => Ok(Self::Slots),
            _ => Err(format!("invalid --moe-cache-tier '{s}' (auto, hot, packed, packed-slots or slots)")),
        }
    }
}
