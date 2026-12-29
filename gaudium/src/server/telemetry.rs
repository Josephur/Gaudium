//! Card power, temperature and utilization for the readout (`--card-telemetry`), from an optional
//! source, sampled on a thread of its own every [`EVERY`] and never on a request's path:
//!
//! - `mW:PATH` / `uW:PATH`: a power sensor file (a hwmon `power*_input`, or any file holding one
//!   integer), read as DFusion's sensor is (`dfusion::power::Sensor`). Power only.
//! - `hlml` / `hlml:LIB`: the vendor management library, loaded at run time with `dlopen` (no link
//!   dependency; default name `libhlml.so`), device `--card-telemetry-device` (default 0). Power
//!   (milliwatts), the chip temperature (`HLML_TEMPERATURE_ON_AIP`, degrees C) and the library's
//!   "utilization". That utilization is derived from the power draw, not from engine activity, and
//!   it can exceed 100% (`hlml.h`: "OAM compute utilization. Can be more then 100%").
//!
//! The library reads the card through the driver's control node, as the vendor's `hl-smi` does
//! beside a running job; it never opens the compute device this server holds.
//!
//! Fail-soft: a source that does not load or a read that fails leaves the fields empty and says
//! why (`error`), and is tried again; the server serves as before.

use std::ffi::{c_int, c_uint, c_void, CString};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::dfusion::power::Sensor;

/// Time between two samples.
pub const EVERY: Duration = Duration::from_secs(2);
/// Time before a source that failed to open is tried again.
const RETRY: Duration = Duration::from_secs(30);

/// Where the readings come from (`--card-telemetry`).
#[derive(Debug, Clone)]
pub enum SourceSpec {
    /// A power sensor file, as `mW:PATH` or `uW:PATH` (checked by `parse`).
    File(String),
    /// The management library: its file name, and the device index.
    Hlml { lib: String, device: u32 },
}

impl SourceSpec {
    /// Parses `--card-telemetry`'s value; `device`: `--card-telemetry-device`.
    pub fn parse(v: &str, device: u32) -> Result<Self, String> {
        if v == "hlml" {
            return Ok(SourceSpec::Hlml {
                lib: "libhlml.so".into(),
                device,
            });
        }
        if let Some(lib) = v.strip_prefix("hlml:").filter(|l| !l.is_empty()) {
            return Ok(SourceSpec::Hlml {
                lib: lib.into(),
                device,
            });
        }
        if v.starts_with("mW:") || v.starts_with("uW:") {
            return Sensor::parse(v)
                .map(|_| SourceSpec::File(v.to_string()))
                .map_err(|e| format!("--card-telemetry: {e}"));
        }
        Err(format!(
            "--card-telemetry: '{v}' is not a source (hlml, hlml:LIBRARY, mW:PATH or uW:PATH)"
        ))
    }

    /// The source's name in the readout.
    pub fn name(&self) -> String {
        match self {
            SourceSpec::File(_) => "power sensor".into(),
            SourceSpec::Hlml { device, .. } => format!("management library, device {device}"),
        }
    }

    /// The reader of this source (opened lazily, on the sampling thread).
    pub fn reader(&self) -> Box<dyn Reader> {
        match self {
            SourceSpec::File(v) => match Sensor::parse(v) {
                Ok(s) => Box::new(FileReader(s)),
                Err(e) => Box::new(Broken(e)),
            },
            SourceSpec::Hlml { lib, device } => Box::new(HlmlReader {
                lib: lib.clone(),
                device: *device,
                api: None,
                failed_at: None,
            }),
        }
    }
}

/// One reading. A field the source does not give, or failed to read, is `None`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Sample {
    pub power_w: Option<f64>,
    pub temp_c: Option<u32>,
    pub util_pct: Option<u32>,
}

/// A source of readings. `sample` returns what it read and why a part is missing.
pub trait Reader: Send {
    fn sample(&mut self) -> (Sample, Option<String>);
}

struct FileReader(Sensor);

/// A source whose setting stopped parsing (never expected: `parse` checked it).
struct Broken(String);

impl Reader for Broken {
    fn sample(&mut self) -> (Sample, Option<String>) {
        (Sample::default(), Some(self.0.clone()))
    }
}

impl Reader for FileReader {
    fn sample(&mut self) -> (Sample, Option<String>) {
        match self.0.watts() {
            Ok(w) => (
                Sample {
                    power_w: Some(w),
                    ..Sample::default()
                },
                None,
            ),
            Err(e) => (Sample::default(), Some(e)),
        }
    }
}

type Ret = c_int;
type Device = *mut c_void;
/// `hlml_utilization_t`: `aip`, `memory`.
#[repr(C)]
#[derive(Default)]
struct Utilization {
    aip: c_uint,
    memory: c_uint,
}
const HLML_SUCCESS: Ret = 0;
const HLML_TEMPERATURE_ON_AIP: c_int = 0;

struct Hlml {
    device: Device,
    power: unsafe extern "C" fn(Device, *mut c_uint) -> Ret,
    temperature: unsafe extern "C" fn(Device, c_int, *mut c_uint) -> Ret,
    utilization: unsafe extern "C" fn(Device, *mut Utilization) -> Ret,
}

// SAFETY: the handle is used only on the sampling thread that owns the reader.
unsafe impl Send for Hlml {}

struct HlmlReader {
    lib: String,
    device: u32,
    api: Option<Hlml>,
    failed_at: Option<Instant>,
}

impl HlmlReader {
    /// The library's file name: the readout does not show where it is installed.
    fn shown(&self) -> &str {
        self.lib.rsplit('/').next().unwrap_or(&self.lib)
    }

    fn open(&self) -> Result<Hlml, String> {
        use crate::tls::{dl, lookup};
        let name = CString::new(self.lib.as_str()).map_err(|_| "bad library name".to_string())?;
        // SAFETY: a NUL-terminated library name; the flags are valid.
        let h = unsafe { dl::dlopen(name.as_ptr(), dl::RTLD_NOW | dl::RTLD_LOCAL) };
        if h.is_null() {
            return Err(format!("the management library {} was not found", self.shown()));
        }
        let what = |e: String| format!("{}: {e}", self.shown());
        // SAFETY: each symbol is read as the type its declaration in `hlml.h` has.
        unsafe {
            let init: unsafe extern "C" fn() -> Ret = lookup(h, "hlml_init").map_err(what)?;
            let by_index: unsafe extern "C" fn(c_uint, *mut Device) -> Ret =
                lookup(h, "hlml_device_get_handle_by_index").map_err(what)?;
            let api = Hlml {
                device: std::ptr::null_mut(),
                power: lookup(h, "hlml_device_get_power_usage").map_err(what)?,
                temperature: lookup(h, "hlml_device_get_temperature").map_err(what)?,
                utilization: lookup(h, "hlml_device_get_utilization_rates").map_err(what)?,
            };
            let r = init();
            if r != HLML_SUCCESS {
                return Err(format!("hlml_init failed (error {r})"));
            }
            let mut dev: Device = std::ptr::null_mut();
            let r = by_index(self.device, &mut dev);
            if r != HLML_SUCCESS || dev.is_null() {
                return Err(format!("no device {} (hlml error {r})", self.device));
            }
            Ok(Hlml { device: dev, ..api })
        }
    }
}

impl Reader for HlmlReader {
    fn sample(&mut self) -> (Sample, Option<String>) {
        if self.api.is_none() {
            if self.failed_at.is_some_and(|t| t.elapsed() < RETRY) {
                return (Sample::default(), Some(format!("{} did not open", self.shown())));
            }
            match self.open() {
                Ok(a) => self.api = Some(a),
                Err(e) => {
                    self.failed_at = Some(Instant::now());
                    return (Sample::default(), Some(e));
                }
            }
        }
        let a = self.api.as_ref().expect("opened above");
        let mut why = Vec::new();
        let mut s = Sample::default();
        let (mut mw, mut t, mut u) = (0 as c_uint, 0 as c_uint, Utilization::default());
        // SAFETY: a live device handle and out-pointers to locals of the declared types.
        unsafe {
            match (a.power)(a.device, &mut mw) {
                HLML_SUCCESS => s.power_w = Some(f64::from(mw) / 1000.0),
                r => why.push(format!("power (error {r})")),
            }
            match (a.temperature)(a.device, HLML_TEMPERATURE_ON_AIP, &mut t) {
                HLML_SUCCESS => s.temp_c = Some(t),
                r => why.push(format!("temperature (error {r})")),
            }
            match (a.utilization)(a.device, &mut u) {
                HLML_SUCCESS => s.util_pct = Some(u.aip),
                r => why.push(format!("utilization (error {r})")),
            }
        }
        let why = (!why.is_empty()).then(|| format!("{} could not read {}", self.shown(), why.join(", ")));
        (s, why)
    }
}

/// The last reading and when it was taken.
#[derive(Debug, Default)]
struct Last {
    sample: Sample,
    at: Option<Instant>,
    error: Option<String>,
}

/// The readings the readout shows.
pub struct Telemetry {
    source: String,
    last: Mutex<Last>,
}

fn num(v: Option<f64>) -> String {
    v.filter(|x| x.is_finite())
        .map_or("null".into(), |x| format!("{x:.1}"))
}

fn int(v: Option<u32>) -> String {
    v.map_or("null".into(), |x| x.to_string())
}

impl Telemetry {
    pub fn new(source: String) -> Arc<Self> {
        Arc::new(Telemetry {
            source,
            last: Mutex::new(Last {
                error: Some("no reading yet".into()),
                ..Last::default()
            }),
        })
    }

    /// Takes one reading from `reader`.
    pub fn take(&self, reader: &mut dyn Reader) {
        let (sample, error) = reader.sample();
        let mut l = self.last.lock().unwrap();
        *l = Last {
            sample,
            at: Some(Instant::now()),
            error,
        };
    }

    /// The readings as the readout's `telemetry` object (without a `type`).
    pub fn json(&self) -> String {
        let l = self.last.lock().unwrap();
        format!(
            "{{\"source\":{},\"power_w\":{},\"temp_c\":{},\"util_pct\":{},\"age_s\":{},\"error\":{}}}",
            crate::json::quote_json(&self.source),
            num(l.sample.power_w),
            int(l.sample.temp_c),
            int(l.sample.util_pct),
            num(l.at.map(|t| t.elapsed().as_secs_f64())),
            l.error.as_deref().map_or("null".into(), crate::json::quote_json),
        )
    }

    /// The event the sampler sends to the readout.
    pub fn event(&self) -> String {
        let body = self.json();
        format!("{{\"type\":\"telemetry\",{}", &body[1..])
    }
}

/// The source the server was started with (`--card-telemetry`), set once by `main` before
/// [`super::run_server`]; process-wide, as a server drives one card.
static SOURCE: std::sync::OnceLock<SourceSpec> = std::sync::OnceLock::new();
/// The readings, once the sampler runs.
static ACTIVE: std::sync::OnceLock<Arc<Telemetry>> = std::sync::OnceLock::new();

/// Names the source the server samples (before it starts).
pub fn configure(spec: SourceSpec) {
    let _ = SOURCE.set(spec);
}

/// The readings the readout shows (`None`: no source configured).
pub fn active() -> Option<&'static Arc<Telemetry>> {
    ACTIVE.get()
}

/// Starts sampling the configured source, if any; each reading goes to `publish` as an event.
pub(super) fn start(publish: impl Fn(String) + Send + 'static) {
    let Some(spec) = SOURCE.get() else {
        return;
    };
    let t = Telemetry::new(spec.name());
    if ACTIVE.set(Arc::clone(&t)).is_ok() {
        eprintln!("[server] card telemetry from {} every {} s", spec.name(), EVERY.as_secs());
        spawn(t, spec.reader(), publish);
    }
}

/// Starts the sampling thread: a reading every [`EVERY`], each handed to `publish` as an event.
pub fn spawn(t: Arc<Telemetry>, mut reader: Box<dyn Reader>, publish: impl Fn(String) + Send + 'static) {
    let _ = crate::threads::spawn_os(
        thread::Builder::new().name("gaudium-telemetry".into()),
        move || loop {
            if crate::signals::term_requested() {
                break;
            }
            t.take(reader.as_mut());
            publish(t.event());
            thread::sleep(EVERY);
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake(Vec<(Sample, Option<String>)>);
    impl Reader for Fake {
        fn sample(&mut self) -> (Sample, Option<String>) {
            self.0.remove(0)
        }
    }

    #[test]
    fn sources_parse_and_name_themselves() {
        assert!(matches!(
            SourceSpec::parse("hlml", 0),
            Ok(SourceSpec::Hlml { ref lib, device: 0 }) if lib == "libhlml.so"
        ));
        match SourceSpec::parse("hlml:/opt/x/libhlml.so", 3).unwrap() {
            SourceSpec::Hlml { lib, device } => assert_eq!((lib.as_str(), device), ("/opt/x/libhlml.so", 3)),
            other => panic!("{other:?}"),
        }
        assert_eq!(SourceSpec::parse("mW:/sys/x", 0).unwrap().name(), "power sensor");
        for bad in ["", "hlml:", "W:/x", "nvml"] {
            assert!(SourceSpec::parse(bad, 0).is_err(), "{bad}");
        }
    }

    #[test]
    fn readings_and_reasons_reach_the_readout() {
        let t = Telemetry::new("fake".into());
        assert!(t.json().contains("\"error\":\"no reading yet\""), "{}", t.json());
        let mut r = Fake(vec![
            (
                Sample {
                    power_w: Some(312.46),
                    temp_c: Some(54),
                    util_pct: Some(112),
                },
                None,
            ),
            (
                Sample {
                    power_w: Some(90.0),
                    ..Sample::default()
                },
                Some("x could not read temperature (error 3)".into()),
            ),
        ]);
        t.take(&mut r);
        let j = t.json();
        assert!(j.starts_with("{\"source\":\"fake\",\"power_w\":312.5,\"temp_c\":54,\"util_pct\":112,\"age_s\":"), "{j}");
        assert!(j.ends_with("\"error\":null}"), "{j}");
        assert!(crate::json::parse_json(&t.event()).is_ok());
        assert!(t.event().starts_with("{\"type\":\"telemetry\",\"source\":\"fake\""));
        t.take(&mut r);
        let j = t.json();
        assert!(j.contains("\"temp_c\":null") && j.contains("could not read temperature"), "{j}");
    }

    #[test]
    fn a_missing_library_fails_soft_and_waits_before_trying_again() {
        let spec = SourceSpec::parse("hlml:/no/such/dir/libgaudium-hlml.so", 0).unwrap();
        let mut r = spec.reader();
        let (s, why) = r.sample();
        assert_eq!(s, Sample::default());
        let why = why.unwrap();
        // the reason names the file, not where the server was told to look for it
        assert!(why.contains("was not found") && !why.contains('/'), "{why}");
        // within the retry time the library is not looked for again
        let (_, why) = r.sample();
        assert!(why.unwrap().contains("did not open"));
    }

    #[test]
    fn a_sensor_file_gives_the_power() {
        let path = std::env::temp_dir().join(format!("gaudium-telemetry-{}", std::process::id()));
        std::fs::write(&path, "245000\n").unwrap();
        let spec = SourceSpec::parse(&format!("mW:{}", path.display()), 0).unwrap();
        let t = Telemetry::new(spec.name());
        t.take(spec.reader().as_mut());
        assert!(t.json().contains("\"power_w\":245.0,\"temp_c\":null"), "{}", t.json());
        std::fs::remove_file(&path).unwrap();
        t.take(spec.reader().as_mut());
        assert!(t.json().contains("\"power_w\":null") && t.json().contains("cannot read"), "{}", t.json());
    }
}
