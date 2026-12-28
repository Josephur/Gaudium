//! Configuration and CLI parsers for hardware/CPU media decode and buffer split planning.

use gaudium_base::core::vdec::{VdecMode, VDEC_BPS_SCALE};

/// Default total VDEC media pool capacity (512 MiB).
pub const DEFAULT_VDEC_POOL_BYTES: u64 = 512 * 1024 * 1024;

/// Default HBM split ratio in basis points (`0` = `0,1`, 100% host-RAM / HMMU so
/// tight-HBM serving loses 0 KV tokens).
pub const DEFAULT_VDEC_HBM_BPS: u64 = 0;

/// Configuration for Gaudium's hardware/CPU media codec subsystem (`--vdec`, `--vdec-cpu-hevc`,
/// `--vdec-pool`, `--vdec-split`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VdecConfig {
    pub mode: VdecMode,
    /// Whether the processor decodes HEVC, too.
    pub cpu_hevc: bool,
    pub pool_bytes: u64,
    /// Fraction of the media pool placed in HBM, in basis points (`0..=10_000`).
    /// The remainder is placed in pinned/mapped host RAM (accessed via HMMU).
    pub hbm_bps: u64,
    /// Whether to look for the vendor's decoder library. It opens its own Synapse device, so a
    /// server whose model runs in a Direct worker leaves it out and uses the native driver.
    pub library: bool,
}

impl Default for VdecConfig {
    // A damaged video can make a decoder core report an uncorrectable memory error, and the driver
    // answers that with a reset of the card: the cores are used only by choice.
    // TODO(rusty-bends-overhaul): without `--vdec auto` or `gaudi2` no decoder core is opened.
    fn default() -> Self {
        Self {
            mode: VdecMode::VdecModeCpu,
            cpu_hevc: false,
            pool_bytes: DEFAULT_VDEC_POOL_BYTES,
            hbm_bps: DEFAULT_VDEC_HBM_BPS,
            library: true,
        }
    }
}

/// Parses `--vdec <auto|cpu|gaudi2>`.
pub fn parse_vdec_mode(raw: &str) -> Result<VdecMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(VdecMode::VdecModeAuto),
        "cpu" => Ok(VdecMode::VdecModeCpu),
        "gaudi2" => Ok(VdecMode::VdecModeGaudi2),
        other => Err(format!(
            "invalid vdec mode '{other}' (expected 'auto', 'cpu', or 'gaudi2')"
        )),
    }
}

/// Formats a [`VdecMode`] as its canonical CLI string.
pub fn vdec_mode_name(mode: VdecMode) -> &'static str {
    match mode {
        VdecMode::VdecModeAuto => "auto",
        VdecMode::VdecModeCpu => "cpu",
        VdecMode::VdecModeGaudi2 => "gaudi2",
    }
}

/// Parses `--vdec-pool <SIZE>` (e.g. `512M`, `2G`, `16G`, `1024MiB`, or byte count).
pub fn parse_vdec_pool_size(raw: &str) -> Result<u64, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("vdec pool size cannot be empty".to_string());
    }
    let split_idx = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let (num_str, unit_str) = s.split_at(split_idx);
    if num_str.is_empty() {
        return Err(format!("invalid vdec pool size '{s}'"));
    }

    let mult: u64 = match unit_str.trim().to_ascii_uppercase().as_str() {
        "" | "B" => 1,
        "K" | "KB" | "KIB" => 1024,
        "M" | "MB" | "MIB" => 1024 * 1024,
        "G" | "GB" | "GIB" => 1024 * 1024 * 1024,
        "T" | "TB" | "TIB" => 1024 * 1024 * 1024 * 1024,
        other => {
            return Err(format!(
                "invalid vdec pool size unit '{other}' in '{s}' (expected B, K, M, G, or T)"
            ));
        }
    };

    let bytes = if num_str.contains('.') {
        let val: f64 = num_str
            .parse()
            .map_err(|_| format!("invalid number '{num_str}' in vdec pool size '{s}'"))?;
        if !val.is_finite() || val <= 0.0 {
            return Err(format!("vdec pool size must be positive in '{s}'"));
        }
        let scaled = val * (mult as f64);
        if !scaled.is_finite() || scaled >= (u64::MAX as f64) {
            return Err(format!("vdec pool size overflows u64 in '{s}'"));
        }
        scaled.round() as u64
    } else {
        let val: u64 = num_str
            .parse()
            .map_err(|_| format!("invalid integer '{num_str}' in vdec pool size '{s}'"))?;
        val.checked_mul(mult)
            .ok_or_else(|| format!("vdec pool size overflows u64 in '{s}'"))?
    };

    if bytes == 0 {
        return Err("vdec pool size must be greater than zero".to_string());
    }
    Ok(bytes)
}

/// Parses `--vdec-split <hbm,host>` into an HBM ratio in basis points (`0..=10_000`).
///
/// Examples:
/// - `0,1` -> `0` bps (100% host RAM / HMMU)
/// - `0.5,0.5` -> `5000` bps (50% HBM / 50% host RAM)
/// - `1,0` -> `10000` bps (100% HBM, subject to usable HBM margin)
/// - `1,3` -> `2500` bps (25% HBM / 75% host RAM)
pub fn parse_vdec_split(raw: &str) -> Result<u64, String> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 2 {
        return Err(format!(
            "invalid vdec split '{raw}' (expected '<hbm>,<host>', e.g. '0,1' or '0.5,0.5')"
        ));
    }
    let parse_part = |s: &str| -> Result<f64, String> {
        let v: f64 = s
            .trim()
            .parse()
            .map_err(|_| format!("invalid weight '{s}' in vdec split '{raw}'"))?;
        if !v.is_finite() || v < 0.0 {
            return Err(format!(
                "vdec split weights must be finite and non-negative in '{raw}'"
            ));
        }
        Ok(v)
    };

    let hbm_w = parse_part(parts[0])?;
    let host_w = parse_part(parts[1])?;
    let sum = hbm_w + host_w;
    if !sum.is_finite() || sum <= 0.0 {
        return Err(format!(
            "vdec split '{raw}' must have at least one positive weight"
        ));
    }

    let bps = ((hbm_w / sum) * (VDEC_BPS_SCALE as f64)).round();
    Ok((bps as u64).min(VDEC_BPS_SCALE))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_leaves_the_decoder_cores_alone_and_uses_no_hbm() {
        let cfg = VdecConfig::default();
        assert_eq!(cfg.mode, VdecMode::VdecModeCpu);
        assert!(!gaudium_base::core::vdec::mode_allows_hw(cfg.mode));
        assert_eq!(cfg.pool_bytes, 512 * 1024 * 1024);
        assert_eq!(cfg.hbm_bps, 0);
    }

    #[test]
    fn mode_parsing_accepts_known_modes_case_insensitively() {
        assert_eq!(parse_vdec_mode("auto").unwrap(), VdecMode::VdecModeAuto);
        assert_eq!(parse_vdec_mode("CPU").unwrap(), VdecMode::VdecModeCpu);
        assert_eq!(parse_vdec_mode(" Gaudi2 ").unwrap(), VdecMode::VdecModeGaudi2);
        assert!(parse_vdec_mode("gpu").is_err());
        assert!(parse_vdec_mode("").is_err());
    }

    #[test]
    fn pool_size_parsing_handles_units_and_rejects_bad_inputs() {
        assert_eq!(parse_vdec_pool_size("512M").unwrap(), 512 * 1024 * 1024);
        assert_eq!(parse_vdec_pool_size("2G").unwrap(), 2 * 1024 * 1024 * 1024);
        assert_eq!(parse_vdec_pool_size("16GiB").unwrap(), 16 * 1024 * 1024 * 1024);
        assert_eq!(parse_vdec_pool_size("4096").unwrap(), 4096);
        assert_eq!(parse_vdec_pool_size("1.5G").unwrap(), 1610612736);

        assert!(parse_vdec_pool_size("").is_err());
        assert!(parse_vdec_pool_size("0").is_err());
        assert!(parse_vdec_pool_size("0M").is_err());
        assert!(parse_vdec_pool_size("512X").is_err());
        assert!(parse_vdec_pool_size("100000000T").is_err());
    }

    #[test]
    fn split_parsing_normalizes_weights_to_bps() {
        assert_eq!(parse_vdec_split("0,1").unwrap(), 0);
        assert_eq!(parse_vdec_split("0.5,0.5").unwrap(), 5000);
        assert_eq!(parse_vdec_split("1,0").unwrap(), 10_000);
        assert_eq!(parse_vdec_split("1,3").unwrap(), 2500);
        assert_eq!(parse_vdec_split(" 2.5 , 7.5 ").unwrap(), 2500);

        assert!(parse_vdec_split("0,0").is_err());
        assert!(parse_vdec_split("-1,1").is_err());
        assert!(parse_vdec_split("0.5").is_err());
        assert!(parse_vdec_split("1,2,3").is_err());
        assert!(parse_vdec_split("NaN,1").is_err());
        assert!(parse_vdec_split("inf,1").is_err());
    }
}
