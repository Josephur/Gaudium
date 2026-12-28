//! Placement limits for Qwen4 per-layer embedding rows.
use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Limit {
    Auto,
    Percent(u16), // hundredths of a percent
    Bytes(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PleTier {
    limits: [Option<Limit>; 3],
}

impl FromStr for PleTier {
    type Err = String;
    fn from_str(input: &str) -> Result<Self, String> {
        let spec = input.trim().to_ascii_lowercase();
        if spec == "auto" {
            return Ok(Self::default());
        }
        let mut limits = [None; 3];
        let mut previous = None;
        let mut percent = 0u32;
        let parts: Vec<_> = spec.split(',').collect();
        for (i, part) in parts.iter().enumerate() {
            let (name, size) = part
                .trim()
                .split_once(':')
                .map_or((part.trim(), None), |(k, v)| (k.trim(), Some(v.trim())));
            let tier = match name {
                "hbm" => 0,
                "ram" => 1,
                "nvme" => 2,
                _ => return Err(format!("--ple-tier: unknown tier '{name}'")),
            };
            if previous.is_some_and(|p| tier <= p) {
                return Err("--ple-tier: list each tier once in hbm,ram,nvme order".into());
            }
            previous = Some(tier);
            limits[tier] = Some(match size {
                None if i + 1 < parts.len() => {
                    return Err("--ple-tier: only the trailing tier can omit its size".into());
                }
                None | Some("auto") => Limit::Auto,
                Some(v) if v.ends_with('%') => {
                    let n = &v[..v.len() - 1];
                    let (whole, frac) = n.split_once('.').unwrap_or((n, ""));
                    if whole.is_empty()
                        || !whole.bytes().all(|c| c.is_ascii_digit())
                        || frac.len() > 2
                        || !frac.bytes().all(|c| c.is_ascii_digit())
                        || n.ends_with('.')
                    {
                        return Err(format!("--ple-tier: invalid percentage '{v}'"));
                    }
                    let n: u32 = whole
                        .parse()
                        .map_err(|_| format!("--ple-tier: invalid percentage '{v}'"))?;
                    if n > 100 {
                        return Err("--ple-tier: percentages exceed 100%".into());
                    }
                    let bp = 100 * n + format!("{frac:0<2}").parse::<u32>().unwrap();
                    percent += bp;
                    if percent > 10000 {
                        return Err("--ple-tier: percentages exceed 100%".into());
                    }
                    Limit::Percent(bp as u16)
                }
                Some(v) => {
                    let split = v.find(|c: char| !c.is_ascii_digit()).unwrap_or(v.len());
                    let scale = match &v[split..] {
                        "g" | "gib" => 1u64 << 30,
                        "m" | "mib" => 1u64 << 20,
                        _ => {
                            return Err(format!(
                                "--ple-tier: invalid size '{v}' (use %, GiB, MiB or auto)"
                            ));
                        }
                    };
                    Limit::Bytes(
                        v[..split]
                            .parse::<u64>()
                            .ok()
                            .and_then(|n| n.checked_mul(scale))
                            .ok_or_else(|| format!("--ple-tier: invalid size '{v}'"))?,
                    )
                }
            });
        }
        Ok(Self { limits })
    }
}

/// Resolved host-RAM placement for a Direct Qwen4 PLE table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectRamPlan {
    /// Target host RAM bytes to load (0 = parallel NVMe file reads only).
    pub target_bytes: u64,
    /// True when the operator explicitly requested a RAM size or full RAM placement.
    pub strict: bool,
}

const WIRE_NONE: u64 = 0;
const WIRE_AUTO: u64 = 1;
const WIRE_PERCENT: u64 = 2;
const WIRE_BYTES: u64 = 3;
const WIRE_TAG_SHIFT: u32 = 62;
const WIRE_PAYLOAD_MASK: u64 = (1u64 << WIRE_TAG_SHIFT) - 1;

impl PleTier {
    pub fn requests_hbm(self) -> bool {
        self.limits[0].is_some()
    }

    /// Host-RAM bytes this Direct tier wants to reserve via `hostmem::share` (`0` for `nvme` or `hbm`).
    pub fn direct_requested_bytes(self, total_bytes: u64) -> u64 {
        if self.requests_hbm() || self.is_nvme_only() {
            return 0;
        }
        if self.is_auto() {
            return total_bytes;
        }
        match self.limits[1] {
            None => 0,
            Some(Limit::Auto) => total_bytes,
            Some(Limit::Bytes(b)) => b.min(total_bytes),
            Some(Limit::Percent(bp)) => {
                ((u128::from(total_bytes) * u128::from(bp)) / 10000) as u64
            }
        }
    }

    pub fn is_auto(self) -> bool {
        self == Self::default()
    }

    pub fn is_nvme_only(self) -> bool {
        self.limits[0].is_none() && self.limits[1].is_none() && self.limits[2].is_some()
    }

    // TODO(rusty-bends-overhaul): PleTier wire encoding round-trips every valid Limit variant without tag aliasing or truncation.
    pub fn to_wire_words(self) -> [u64; 3] {
        self.limits.map(|lim| match lim {
            None => WIRE_NONE << WIRE_TAG_SHIFT,
            Some(Limit::Auto) => WIRE_AUTO << WIRE_TAG_SHIFT,
            Some(Limit::Percent(bp)) => (WIRE_PERCENT << WIRE_TAG_SHIFT) | u64::from(bp),
            Some(Limit::Bytes(b)) => (WIRE_BYTES << WIRE_TAG_SHIFT) | (b & WIRE_PAYLOAD_MASK),
        })
    }

    pub fn from_wire_words(words: [u64; 3]) -> Result<Self, String> {
        let mut limits = [None; 3];
        let mut percent = 0u32;
        for (i, &w) in words.iter().enumerate() {
            let tag = w >> WIRE_TAG_SHIFT;
            let payload = w & WIRE_PAYLOAD_MASK;
            limits[i] = match tag {
                WIRE_NONE if payload == 0 => None,
                WIRE_AUTO if payload == 0 => Some(Limit::Auto),
                WIRE_PERCENT if payload <= 10000 => {
                    percent += payload as u32;
                    if percent > 10000 {
                        return Err("invalid wire PleTier percentages".into());
                    }
                    Some(Limit::Percent(payload as u16))
                }
                WIRE_BYTES => Some(Limit::Bytes(payload)),
                _ => return Err("invalid wire PleTier encoding".into()),
            };
        }
        Ok(Self { limits })
    }

    /// Serializes optional `PleTier` and `ple_prefix_reserve` over a worker IPC link.
    pub(crate) fn write_worker_cfg<C>(
        ctx: &mut C,
        tier: Option<Self>,
        reserve: Option<u64>,
        mut tag: impl FnMut(&mut C, u8) -> std::io::Result<()>,
        mut send: impl FnMut(&mut C, u64) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        match tier {
            Some(t) => {
                tag(ctx, 1)?;
                for word in t.to_wire_words() {
                    send(ctx, word)?;
                }
            }
            None => tag(ctx, 0)?,
        }
        match reserve {
            Some(bytes) => {
                tag(ctx, 1)?;
                send(ctx, bytes)
            }
            None => tag(ctx, 0),
        }
    }

    /// Deserializes optional `PleTier` and `ple_prefix_reserve` from a worker IPC link.
    pub(crate) fn read_worker_cfg<C>(
        ctx: &mut C,
        mut flag: impl FnMut(&mut C) -> std::io::Result<bool>,
        mut recv: impl FnMut(&mut C) -> std::io::Result<u64>,
    ) -> std::io::Result<(Option<Self>, Option<u64>)> {
        let tier = if flag(ctx)? {
            let words = [recv(ctx)?, recv(ctx)?, recv(ctx)?];
            Some(Self::from_wire_words(words).map_err(|e| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, e)
            })?)
        } else {
            None
        };
        let reserve = if flag(ctx)? { Some(recv(ctx)?) } else { None };
        Ok((tier, reserve))
    }

    /// Resolves host-RAM placement for Direct Qwen4 (no HBM tier).
    ///
    /// - Any explicit `hbm` tier is refused before opening the card.
    /// - `auto` (default) and `ram:auto,nvme` never fail when memory is short: they take what fits
    ///   (down to 0 for file reads).
    /// - `nvme` forces 0 bytes in RAM (parallel file reads only).
    /// - An explicit RAM request (`ram`, `ram:auto`, `ram:<size>`, `ram:<pct>%`) refuses with the
    ///   exact numbers if `ram_free` cannot satisfy it.
    // TODO(rusty-bends-overhaul): Direct PLE rejects any HBM tier, never fails on automatic or nvme placement, and refuses any explicit RAM request exceeding ram_free.
    pub fn direct_plan(
        self,
        total_bytes: u64,
        ram_free: u64,
        reserve_bytes: u64,
        mem_desc: &str,
    ) -> Result<DirectRamPlan, String> {
        if self.requests_hbm() {
            return Err(
                "--ple-tier HBM placement is not supported on Direct Qwen4 (use auto, ram, ram:<size>,nvme or nvme)"
                    .into(),
            );
        }
        if self.is_nvme_only() {
            return Ok(DirectRamPlan {
                target_bytes: 0,
                strict: false,
            });
        }
        if self.is_auto() || (self.limits[1] == Some(Limit::Auto) && self.limits[2].is_some()) {
            return Ok(DirectRamPlan {
                target_bytes: total_bytes.min(ram_free),
                strict: false,
            });
        }
        let want = match self.limits[1] {
            None => 0,
            Some(Limit::Auto) => total_bytes,
            Some(Limit::Bytes(b)) => b.min(total_bytes),
            Some(Limit::Percent(bp)) => {
                ((u128::from(total_bytes) * u128::from(bp)) / 10000) as u64
            }
        };
        if want > ram_free {
            let gib = |n: u64| n as f64 / (1u64 << 30) as f64;
            return Err(format!(
                "--ple-tier needs {:.2} GiB of host memory, and {:.2} GiB are available after reserving {:.2} GiB for prompt cache and headroom ({})",
                gib(want),
                gib(ram_free),
                gib(reserve_bytes),
                mem_desc,
            ));
        }
        Ok(DirectRamPlan {
            target_bytes: want,
            strict: true,
        })
    }

    pub(in crate::engine) fn automatic_hbm(self) -> bool {
        self == Self::default()
            || (self.limits[0] == Some(Limit::Auto) && self.limits[1..] != [None, None])
    }

    pub(in crate::engine) fn automatic_ram(self) -> bool {
        self == Self::default() || self.limits[1] == Some(Limit::Auto)
    }

    /// Device capacity explicitly required even before a card is opened.
    pub(in crate::engine) fn minimum_hbm(self, total: u64) -> u64 {
        match self.limits[0] {
            Some(Limit::Auto) if self.limits[1..] == [None, None] => total,
            Some(Limit::Bytes(bytes)) => bytes.min(total),
            Some(Limit::Percent(bp)) => (u128::from(total) * u128::from(bp) / 10000) as u64,
            _ => 0,
        }
    }

    /// HBM row bytes and RAM allowance (row bytes and admission metadata combined).
    /// Checkpoint shards back every cache miss, including unfilled or rejected slots.
    pub(in crate::engine) fn budgets(
        self,
        total: u64,
        hbm_free: u64,
        ram_free: u64,
    ) -> Result<(u64, u64), String> {
        let auto = self == Self::default();
        let limits = if auto {
            [Some(Limit::Auto); 3]
        } else {
            self.limits
        };
        let required_hbm = self.minimum_hbm(total);
        if required_hbm > hbm_free {
            let gib = |n: u64| n as f64 / (1u64 << 30) as f64;
            return Err(format!(
                "--ple-tier needs {:.3} GiB HBM, {:.3} GiB free after model and reserves",
                gib(required_hbm),
                gib(hbm_free)
            ));
        }
        // RAM-only requests fall back to positioned reads if the complete resident table cannot fit.
        if limits == [None, Some(Limit::Auto), None] && total > ram_free {
            return Ok((0, 0));
        }
        let mut request = [0u64; 3];
        let mut left = total;
        let mut pct_base = total;
        for (i, cap) in [hbm_free, ram_free, total].into_iter().enumerate() {
            let want = match limits[i] {
                None => 0,
                Some(Limit::Auto) => left,
                Some(Limit::Bytes(b)) => b,
                Some(Limit::Percent(bp)) => {
                    ((u128::from(pct_base) * u128::from(bp)) / 10000) as u64
                }
            };
            let take = want.min(cap).min(left);
            request[i] = take;
            left -= take;
            if limits[i] == Some(Limit::Auto) {
                // Any percentages after an `auto` tier split what remains after it auto-fits.
                pct_base = left;
            }
        }
        Ok((request[0], request[1]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tier_syntax_and_waterfall() {
        let g = 1u64 << 30;
        for (s, h, r) in [
            ("auto", 20, 18),
            ("HBM", 40, 0),
            ("ram", 0, 40),
            ("NVME", 0, 0),
            ("hbm:20%,ram:50%,nvme:30%", 8, 20),
            ("hbm:8g,ram:16GiB,nvme", 8, 16),
            ("ram:12g,nvme", 0, 12),
            ("hbm:auto,ram:8g,nvme", 40, 0),
            ("hbm:50%,ram:50%", 20, 20),
            ("ram:2048m,nvme", 0, 2),
        ] {
            let caps = if s == "auto" {
                (20 * g, 18 * g)
            } else {
                (40 * g, 40 * g)
            };
            assert_eq!(
                s.parse::<PleTier>()
                    .unwrap()
                    .budgets(40 * g, caps.0, caps.1)
                    .unwrap(),
                (h * g, r * g),
                "{s}"
            );
        }
        // `hbm:auto` fills HBM first, then subsequent `%` or byte caps apply to what remains.
        assert_eq!(
            "hbm:auto,ram:80%,nvme:20%"
                .parse::<PleTier>()
                .unwrap()
                .budgets(40 * g, 10 * g, 40 * g)
                .unwrap(),
            (10 * g, 24 * g)
        );
        assert_eq!(
            "hbm:auto,ram:80%,nvme:20%"
                .parse::<PleTier>()
                .unwrap()
                .budgets(40 * g, 40 * g, 40 * g)
                .unwrap(),
            (40 * g, 0)
        );
        assert_eq!(
            "hbm:auto,ram:80%,nvme:20%"
                .parse::<PleTier>()
                .unwrap()
                .budgets(40 * g, 0, 40 * g)
                .unwrap(),
            (0, 32 * g)
        );
        assert_eq!(
            "hbm:auto,ram:8g,nvme"
                .parse::<PleTier>()
                .unwrap()
                .budgets(40 * g, 12 * g, 40 * g)
                .unwrap(),
            (12 * g, 8 * g)
        );
        assert_eq!(
            "hbm:auto,nvme"
                .parse::<PleTier>()
                .unwrap()
                .budgets(40 * g, 12 * g, 40 * g)
                .unwrap(),
            (12 * g, 0)
        );
        assert_eq!(
            "ram"
                .parse::<PleTier>()
                .unwrap()
                .budgets(40 * g, 0, 39 * g)
                .unwrap(),
            (0, 0)
        );
        assert!("hbm"
            .parse::<PleTier>()
            .unwrap()
            .budgets(40 * g, 39 * g, 0)
            .is_err());
        for s in [
            "",
            "hbm,",
            "disk",
            "hbm:-3g",
            "hbm:+3%",
            "ram:1",
            "ram:3g,ram",
            "hbm:60%,ram:40.01%",
            "ram:1gb",
            "ram:NaN%",
            "ram:",
            "nvme:1g,hbm",
            "ram,hbm",
            "ram:18446744073709551615g",
        ] {
            assert!(s.parse::<PleTier>().is_err(), "{s}");
        }
    }

    #[test]
    fn direct_plan_enforces_hbm_refusal_auto_fallback_and_explicit_ram_budget() {
        let g = 1u64 << 30;
        let total = 38 * g;
        let desc = "host available 20.00 GiB; no control group limit";

        // HBM tiers are always refused on Direct before opening the card.
        for s in ["hbm", "hbm:auto", "hbm:8g,ram:16g,nvme", "hbm:20%,ram:50%,nvme:30%"] {
            let tier: PleTier = s.parse().unwrap();
            assert!(tier.requests_hbm(), "{s}");
            let err = tier.direct_plan(total, 100 * g, 2 * g, desc).unwrap_err();
            assert!(err.contains("HBM"), "{s}: {err}");
        }

        // NVMe always selects 0 RAM bytes regardless of free RAM.
        let nvme: PleTier = "nvme".parse().unwrap();
        assert_eq!(
            nvme.direct_plan(total, 0, 2 * g, desc).unwrap(),
            DirectRamPlan { target_bytes: 0, strict: false }
        );

        // Automatic tiers never fail: full fit, partial fit, or 0-byte disk fallback.
        for s in ["auto", "ram:auto,nvme"] {
            let tier: PleTier = s.parse().unwrap();
            assert_eq!(
                tier.direct_plan(total, 50 * g, 10 * g, desc).unwrap(),
                DirectRamPlan { target_bytes: total, strict: false }
            );
            assert_eq!(
                tier.direct_plan(total, 16 * g, 10 * g, desc).unwrap(),
                DirectRamPlan { target_bytes: 16 * g, strict: false }
            );
            assert_eq!(
                tier.direct_plan(total, 0, 10 * g, desc).unwrap(),
                DirectRamPlan { target_bytes: 0, strict: false }
            );
        }

        // Explicit RAM requests succeed when budget fits and refuse with numbers when short.
        let full_ram: PleTier = "ram".parse().unwrap();
        assert_eq!(
            full_ram.direct_plan(total, 38 * g, 2 * g, desc).unwrap(),
            DirectRamPlan { target_bytes: 38 * g, strict: true }
        );
        let err = full_ram.direct_plan(total, 37 * g, 6 * g, desc).unwrap_err();
        assert!(err.contains("38.00 GiB") && err.contains("37.00 GiB") && err.contains("6.00 GiB"), "{err}");

        let part_ram: PleTier = "ram:16g,nvme".parse().unwrap();
        assert_eq!(
            part_ram.direct_plan(total, 20 * g, 4 * g, desc).unwrap(),
            DirectRamPlan { target_bytes: 16 * g, strict: true }
        );
        let err = part_ram.direct_plan(total, 12 * g, 4 * g, desc).unwrap_err();
        assert!(err.contains("16.00 GiB") && err.contains("12.00 GiB"), "{err}");

        let pct_ram: PleTier = "ram:50%,nvme".parse().unwrap();
        assert_eq!(
            pct_ram.direct_plan(total, 19 * g, 2 * g, desc).unwrap(),
            DirectRamPlan { target_bytes: 19 * g, strict: true }
        );
        assert!(pct_ram.direct_plan(total, 18 * g, 2 * g, desc).is_err());
    }

    #[test]
    fn wire_encoding_round_trips_all_tiers_and_rejects_corrupt_words() {
        for s in [
            "auto",
            "hbm",
            "ram",
            "nvme",
            "ram:auto,nvme",
            "ram:16g,nvme",
            "ram:50%,nvme:50%",
            "hbm:20%,ram:30.25%,nvme:49.75%",
        ] {
            let tier: PleTier = s.parse().unwrap();
            let words = tier.to_wire_words();
            assert_eq!(PleTier::from_wire_words(words).unwrap(), tier, "{s}");
        }
        // Invalid tag payload or >100% sum is rejected.
        assert!(PleTier::from_wire_words([1, 0, 0]).is_err());
        assert!(PleTier::from_wire_words([(WIRE_PERCENT << WIRE_TAG_SHIFT) | 10001, 0, 0]).is_err());
        assert!(PleTier::from_wire_words([
            (WIRE_PERCENT << WIRE_TAG_SHIFT) | 6000,
            (WIRE_PERCENT << WIRE_TAG_SHIFT) | 5000,
            0
        ]).is_err());

        // Shared worker IPC helper round-trips optional tier + reserve byte-for-byte.
        for (tier, reserve) in [
            (None, None),
            (Some("auto".parse().unwrap()), Some(0)),
            (Some("ram:16g,nvme".parse().unwrap()), Some(24 << 30)),
            (Some("nvme".parse().unwrap()), None),
        ] {
            let mut buf = (Vec::new(), Vec::new());
            PleTier::write_worker_cfg(
                &mut buf,
                tier,
                reserve,
                |b, v| {
                    b.0.push(v);
                    Ok(())
                },
                |b, w| {
                    b.1.push(w);
                    Ok(())
                },
            )
            .unwrap();
            let mut it = (buf.0.into_iter(), buf.1.into_iter());
            let got = PleTier::read_worker_cfg(
                &mut it,
                |i| Ok(i.0.next().unwrap() != 0),
                |i| Ok(i.1.next().unwrap()),
            )
            .unwrap();
            assert_eq!(got, (tier, reserve));
        }
    }
}
