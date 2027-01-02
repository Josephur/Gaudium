//! Bounded host timestamps for joining one lane's synchronous decode steps across processes.

use crate::host_clock::monotonic_ns;
use std::io::Write;

const LIMIT: usize = 16_384;

/// One process owns each buffer. All labels are static, and no prompt or sampled token is recorded.
pub(crate) struct Trace {
    source: &'static str,
    rank: usize,
    events: Vec<Event>,
    dropped: u64,
}

struct Event {
    name: &'static str,
    seq: u64,
    ns: u64,
    a: u64,
    b: u64,
}

impl Trace {
    pub(crate) fn open(source: &'static str, rank: usize, supported: bool) -> Option<Self> {
        if std::env::var_os("GAUDIUM_NEMO_STEP_TIMELINE").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return None;
        }
        // Workers, card sessions and the scheduler must agree on whether to log.
        // Keep ordinary profiling intact when someone sets incompatible switches.
        if !supported || std::env::var_os("GAUDIUM_NEMO_PROFILE").is_some()
            || std::env::var_os("GAUDIUM_DIRECT_STEP_PROF").is_some()
            || std::env::var_os("GAUDIUM_NEMO_ASYNC_BORDERS").as_deref() == Some(std::ffi::OsStr::new("1"))
        {
            eprintln!("[step-wall] unsupported {source} rank={rank}, requires one synchronous lane and both profiles unset");
            return None;
        }
        Some(Self { source, rank, events: Vec::with_capacity(LIMIT), dropped: 0 })
    }

    /// A zero timestamp or a full buffer invalidates the capture. Keep the complete prefix
    /// without allocating, writing logs or waiting for a consumer inside the measured interval.
    #[inline]
    pub(crate) fn note(&mut self, name: &'static str, seq: u64, a: u64, b: u64) {
        self.record(Event { name, seq, ns: monotonic_ns(), a, b });
    }

    fn record(&mut self, e: Event) {
        if self.events.len() == LIMIT || e.ns == 0 {
            self.dropped = self.dropped.saturating_add(1);
        } else {
            self.events.push(e);
        }
    }

    fn write(&self, to: &mut impl Write) -> std::io::Result<()> {
        let source = self.source;
        let rank = self.rank;
        let build = crate::json::quote_json(&crate::version());
        let prefix = format!(r#"[step-wall] {{"v":1,"source":"{source}","rank":{rank},"#);
        for (index, e) in self.events.iter().enumerate() {
            let Event { name, seq, ns, a, b } = e;
            let line = format!(r#"{prefix}"i":{index},"event":"{name}","seq":{seq},"ns":{ns},"a":{a},"b":{b}}}"#);
            to.write_all(format!("{line}\n").as_bytes())?;
        }
        let end = format!(r#"{prefix}"build":{build},"records":{},"dropped":{}}}"#, self.events.len(), self.dropped);
        to.write_all(format!("{end}\n").as_bytes())
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        // Write only during teardown. A failed write leaves no trailer, invalidating the capture.
        let _ = self.write(&mut std::io::stderr().lock());
    }
}

#[test]
fn timestamps_are_bounded_and_loss_is_observable() {
    let mut trace = Trace { source: "worker", rank: 3, events: Vec::with_capacity(LIMIT), dropped: 0 };
    trace.record(Event { name: "queue", seq: 1, ns: 0, a: 0, b: 0 });
    trace.note("queue", 2, 4000, 1);
    trace.note("receive", 2, 0, 0);
    assert!(trace.events[1].ns >= trace.events[0].ns);
    let mut data = Vec::new();
    trace.write(&mut data).unwrap();
    let text = String::from_utf8(data).unwrap();
    let lines: Vec<_> = text.lines().map(|s| crate::json::parse_json(s.strip_prefix("[step-wall] ").unwrap()).unwrap()).collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0].get("event").unwrap().as_str(), Some("queue"));
    assert!(text.contains(r#""records":2,"dropped":1"#));
    for _ in 0..LIMIT {
        trace.record(Event { name: "queue", seq: 3, ns: 1, a: 0, b: 0 });
    }
    assert_eq!(trace.events.len(), LIMIT);
    assert_eq!(trace.dropped, 3);
    trace.events.clear();
}
