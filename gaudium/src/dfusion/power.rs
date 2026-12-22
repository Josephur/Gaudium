//! Optional, read-only power admission for background generation (and the card readout's
//! power sensor, `server/telemetry.rs`). The units
//! are explicit because a firmware counter and a generic hwmon attribute can
//! use different scales. DFusion never changes the accelerator's power limit.
use std::{fs, io::Read, path::PathBuf, time::Duration};

#[derive(Clone, Debug)]
pub(crate) struct Sensor {
    scale: f64,
    path: PathBuf,
}
impl Sensor {
    pub fn parse(s: &str) -> Result<Self, String> {
        let (unit, path) = s
            .split_once(':')
            .ok_or("a power sensor is given as mW:PATH or uW:PATH")?;
        let scale = match unit {
            "mW" => 1e-3,
            "uW" => 1e-6,
            _ => return Err("power sensor units must be mW or uW".into()),
        };
        if path.is_empty() {
            return Err("missing power sensor path".into());
        }
        Ok(Self {
            scale,
            path: path.into(),
        })
    }
    pub fn watts(&self) -> Result<f64, String> {
        const BAD: &str = "cannot read the configured power sensor";
        if !fs::metadata(&self.path).is_ok_and(|m| m.is_file()) {
            return Err(BAD.into());
        }
        let mut text = String::new();
        fs::File::open(&self.path)
            .and_then(|f| f.take(32).read_to_string(&mut text))
            .map_err(|_| BAD)?;
        let reading = text.trim().parse::<u64>().map_err(|_| BAD)?;
        if text.len() >= 32 || reading == 0 {
            return Err(BAD.into());
        }
        Ok(reading as f64 * self.scale)
    }
}

#[derive(Default)]
pub(crate) struct Usage {
    pub elapsed: Duration,
    pub wh: f64,
    pub last_watts: Option<f64>,
    pub high: bool,
}
impl Usage {
    pub fn available(&self, time: Option<Duration>, energy: Option<f64>) -> bool {
        time.is_none_or(|limit| self.elapsed < limit) && energy.is_none_or(|limit| self.wh < limit)
    }
    pub fn admit(&mut self, watts: Option<f64>, limit: Option<f64>) -> bool {
        self.last_watts = watts;
        self.high = limit.is_some_and(|max| watts.is_none_or(|sample| sample >= max));
        !self.high
    }
    // Estimate total device energy during the job from its higher boundary
    // sample. A running verifier call can cross a limit before the next check.
    pub fn charge(&mut self, duration: Duration, after: Option<f64>) {
        self.elapsed = self.elapsed.saturating_add(duration);
        if let (Some(a), Some(b)) = (self.last_watts, after) {
            self.wh += a.max(b) * duration.as_secs_f64() / 3600.;
        }
        self.last_watts = after;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_units_and_fail_closed_sensor() {
        let file = std::env::temp_dir().join(format!(
            "dfusion-power-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sensor = |unit: &str| Sensor::parse(&format!("{unit}:{}", file.display())).unwrap();
        let mw = sensor("mW");
        assert!(mw.watts().is_err());
        fs::write(&file, "210500\n").unwrap();
        assert_eq!(mw.watts().unwrap(), 210.5);
        assert!((sensor("uW").watts().unwrap() - 0.2105).abs() < 1e-8);
        for bad in [
            "0",
            "-12",
            "NaN",
            "12 34",
            "12345678901234567890123456789012",
        ] {
            fs::write(&file, bad).unwrap();
            assert!(mw.watts().is_err());
        }
        fs::remove_file(file).unwrap();
    }
    #[test]
    fn power_and_run_budgets() {
        let mut usage = Usage::default();
        assert!(!usage.admit(None, Some(175.)));
        assert!(!usage.admit(Some(175.), Some(175.)));
        assert!(usage.admit(Some(100.), Some(175.)));
        usage.charge(Duration::from_secs(180), Some(150.));
        assert_eq!(usage.wh, 7.5);
        assert!(!usage.available(None, Some(7.5)));
        assert!(!usage.available(Some(Duration::from_secs(170)), None));
        assert!(usage.available(None, Some(10.)));
    }
}
