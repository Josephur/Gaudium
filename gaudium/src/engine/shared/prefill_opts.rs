//! The levers of the prompt tiles (`--prefill k=v,..` or `GAUDIUM_PREFILL`).

use crate::engine::shared::config::Qwen3Config;
use crate::engine::shared::kv::TILE_MAX;

/// Widest prefill tile `--prefill tile=N` accepts across all Qwen engines (Qwen4 up to 2048).
pub const PREFILL_OPT_TILE_MAX: u64 = 2048;

/// The prefill levers as the user sets them (`--prefill`, `GAUDIUM_PREFILL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillOpts {
    /// Rows of a full tile (multiple of 64, at most [`TILE_MAX`]); 0 = the widest that fits.
    pub tile: u64,
    /// DeltaNet recurrence as chunked MME GEMMs.
    pub mme: bool,
    /// Conv prep / gated norm kernels of the MME form: 0 = one point per channel block,
    /// 1 = row-parallel (two tables per kernel), 2 = row-parallel, one table per kernel.
    pub rows: u32,
    /// Tile attention recipes use the fast-`exp` chunk softmax and the paired-row combine.
    pub fastexp: bool,
    /// Chunk groups of a tile attention layer (1 = one QK / softmax / PV node each).
    pub groups: u64,
    /// Ring slots the chunk groups' score and `P` buffers take in turn (0 = every group its own
    /// buffers); `None` = by context ([`RING_SLOTS`] past [`RING_FROM`] tokens, else 0).
    pub ring: Option<u64>,
    /// Half-width attention core: 0 = f32 scores, 1 = BF16 scores, 2 = BF16 scores and FP8 `P`;
    /// `None` = by model (2 for dense FP8 weights, else 0).
    pub s16: Option<u32>,
    /// Synchronise after every prefill launch and report the device time per recipe class.
    pub profile: bool,
    /// Report the host-side split of the tile loop (uploads, launch calls, waiting) per request.
    pub stats: bool,
    /// Measurement: after the first request, time every half-layer recipe form over this many
    /// launches (0 = off). The engine serves nothing afterwards.
    pub half_probe: u32,
    /// Two tiles in flight: full tiles run pairwise through two-body recipes (the second half of
    /// one tile's layer with the first half of the next tile's), so the card overlaps one tile's
    /// MME work with the other's TPC work. The same nodes on the same rows: the same bits.
    pub wave: bool,
}

impl Default for PrefillOpts {
    fn default() -> Self {
        Self {
            tile: 0,
            mme: true,
            rows: 2,
            fastexp: true,
            groups: 16,
            ring: None,
            s16: None,
            profile: false,
            stats: false,
            half_probe: 0,
            wave: true,
        }
    }
}

impl PrefillOpts {
    /// The plain per-layer recipes of `qwen3.rs` on 256-row tiles.
    pub fn plain() -> Self {
        Self {
            tile: 256,
            mme: false,
            rows: 0,
            fastexp: false,
            groups: 1,
            ring: Some(0),
            s16: Some(0),
            profile: false,
            stats: false,
            half_probe: 0,
            wave: false,
        }
    }

    /// Parses `k=v[,k=v..]`: `tile`, `mme`, `rows`, `fastexp`, `groups`, `ring`, `s16`, `wave`, and the bare
    /// words `plain` (every lever off, 256-row tiles), `profile` and `stats`. Later entries win.
    pub fn parse(s: &str) -> Result<Self, String> {
        let mut o = Self::default();
        for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (k, v) = match part.split_once('=') {
                Some((k, v)) => (k.trim(), Some(v.trim())),
                None => (part, None),
            };
            let num = |what: &str| -> Result<u64, String> {
                v.ok_or_else(|| format!("prefill option '{what}' needs a value"))?
                    .parse::<u64>()
                    .map_err(|_| format!("prefill option '{part}': not a number"))
            };
            match k {
                "plain" => {
                    let (profile, stats, half_probe) = (o.profile, o.stats, o.half_probe);
                    o = Self::plain();
                    o.profile = profile;
                    o.stats = stats;
                    o.half_probe = half_probe;
                }
                "halfprobe" => o.half_probe = num("halfprobe")?.min(10_000) as u32,
                "profile" => o.profile = v.is_none_or(|v| v != "0"),
                "stats" => o.stats = v.is_none_or(|v| v != "0"),
                "tile" => {
                    let t = num("tile")?;
                    if t != 0 && (t % 64 != 0 || t > PREFILL_OPT_TILE_MAX) {
                        return Err(format!(
                            "prefill tile {t}: must be a multiple of 64 up to {PREFILL_OPT_TILE_MAX} (0 = automatic)"
                        ));
                    }
                    o.tile = t;
                }
                "mme" => o.mme = num("mme")? != 0,
                "wave" => o.wave = num("wave")? != 0,
                "rows" => {
                    let r = num("rows")?;
                    if r > 2 {
                        return Err(format!("prefill rows {r}: 0, 1 or 2"));
                    }
                    o.rows = r as u32;
                }
                "fastexp" => o.fastexp = num("fastexp")? != 0,
                "groups" => o.groups = num("groups")?.max(1),
                "ring" => {
                    let r = num("ring")?;
                    if r > 16 {
                        return Err(format!("prefill ring {r}: 0 (off) to 16 slots"));
                    }
                    o.ring = Some(r);
                }
                "s16" => {
                    let s = num("s16")?;
                    if s > 2 {
                        return Err(format!("prefill s16 {s}: 0, 1 or 2"));
                    }
                    o.s16 = Some(s as u32);
                }
                other => {
                    return Err(format!(
                        "unknown prefill option '{other}' (tile, mme, rows, fastexp, groups, ring, s16, wave, plain, profile, stats, halfprobe)"
                    ))
                }
            }
        }
        Ok(o)
    }

    /// The options of a load: `Qwen3Config::prefill`, else `GAUDIUM_PREFILL`, else the defaults.
    pub fn from_config(cfg: &Qwen3Config) -> Result<Self, String> {
        let mut o = match &cfg.prefill {
            Some(s) => Self::parse(s)?,
            None => match std::env::var("GAUDIUM_PREFILL") {
                Ok(s) => Self::parse(&s).map_err(|e| format!("GAUDIUM_PREFILL: {e}"))?,
                Err(_) => Self::default(),
            },
        };
        // an explicit narrower `Qwen3Config::prefill_tile` still caps the tile, and Qwen3 never
        // exceeds its own `TILE_MAX`
        if o.tile > TILE_MAX {
            o.tile = TILE_MAX;
        }
        if cfg.prefill_tile < TILE_MAX && (o.tile == 0 || o.tile > cfg.prefill_tile) {
            o.tile = cfg.prefill_tile.max(1);
        }
        Ok(o)
    }
}
