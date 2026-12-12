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

impl PleTier {
    pub(super) fn automatic_hbm(self) -> bool {
        self == Self::default()
            || (self.limits[0] == Some(Limit::Auto) && self.limits[1..] != [None, None])
    }

    pub(super) fn automatic_ram(self) -> bool {
        self == Self::default() || self.limits[1] == Some(Limit::Auto)
    }

    /// Device capacity explicitly required even before a card is opened.
    pub(super) fn minimum_hbm(self, total: u64) -> u64 {
        match self.limits[0] {
            Some(Limit::Auto) if self.limits[1..] == [None, None] => total,
            Some(Limit::Bytes(bytes)) => bytes.min(total),
            Some(Limit::Percent(bp)) => (u128::from(total) * u128::from(bp) / 10000) as u64,
            _ => 0,
        }
    }

    /// HBM row bytes and RAM allowance (row bytes and admission metadata combined).
    /// Checkpoint shards back every cache miss, including unfilled or rejected slots.
    pub(super) fn budgets(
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
}
