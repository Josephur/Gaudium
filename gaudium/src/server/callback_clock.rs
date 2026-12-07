//! How long a request's output handlers took, for the `--verbose` log.
//!
//! Two handlers turn the engine's work into what the client reads:
//!
//! - the token callback (`on_token` in `handle_generation`), once per generated token: it takes
//!   the token's log-probability entry, passes the thinking budget's gate, decodes the bytes and
//!   feeds the reply parser;
//! - the launch feed's writers (`StreamOut::on_event`), once per launch.
//!
//! Whichever of the two completes a launch's tokens writes the chunk to the client. A request
//! served by the engine alone runs both on the engine's thread, between two launches (or, in a
//! decode loop that enqueues ahead, while the next launch runs); a request served in a lane runs
//! both on the request's own thread, fed by the lane's channel. The times are only reported:
//! nothing reads them to decide anything.

use std::time::Duration;

/// Histogram bins of one call's duration, as upper bounds in microseconds (the last bin is open).
pub(super) const BINS_US: [u64; 4] = [10, 100, 1_000, 10_000];

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct CallbackClock {
    calls: u64,
    sum_ns: u128,
    max_ns: u128,
    hist: [u64; BINS_US.len() + 1],
}

impl CallbackClock {
    pub fn record(&mut self, d: Duration) {
        let ns = d.as_nanos();
        self.calls += 1;
        self.sum_ns += ns;
        self.max_ns = self.max_ns.max(ns);
        let us = ns / 1_000;
        let bin = BINS_US
            .iter()
            .position(|&b| us < u128::from(b))
            .unwrap_or(BINS_US.len());
        self.hist[bin] += 1;
    }

    /// The log line's text after the request's name, or `None` when the handler `what` was never
    /// called. `thread` says where it ran.
    pub fn line(&self, what: &str, thread: &str) -> Option<String> {
        if self.calls == 0 {
            return None;
        }
        let mean_us = self.sum_ns as f64 / self.calls as f64 / 1e3;
        Some(format!(
            "{what} on the {thread}: {} calls, mean {mean_us:.1} us, max {:.1} us, total {:.3} ms, \
             calls by duration [<10us, <100us, <1ms, <10ms, >=10ms] = {:?}",
            self.calls,
            self.max_ns as f64 / 1e3,
            self.sum_ns as f64 / 1e6,
            self.hist,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_land_in_their_decade_and_the_line_reports_them() {
        let mut c = CallbackClock::default();
        assert_eq!(c.line("token callback", "engine thread"), None, "no call: no line");
        for us in [0u64, 9, 10, 99, 100, 999, 1_000, 9_999, 10_000, 250_000] {
            c.record(Duration::from_micros(us));
        }
        assert_eq!(c.hist, [2, 2, 2, 2, 2]);
        let line = c.line("token callback", "engine thread").unwrap();
        assert!(line.starts_with("token callback on the engine thread: 10 calls, mean 27221.6 us, max 250000.0 us"));
        assert!(line.ends_with("= [2, 2, 2, 2, 2]"));
    }
}
