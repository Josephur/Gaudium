//! One clock domain for host intervals. Doorbell is a subset of submit to
//! drain. The per-ARC descriptor counts are independent of elapsed time.
use super::{fw, Model};
use crate::observatory::SCHEMA;
use g2cf_exec::runtime::dag::RunReport;
use std::{fmt::Write, time::Duration};

#[derive(Default, Debug, Clone, Copy)]
pub(crate) struct Reports {
    // Disjoint host intervals outside the SDK's submit-to-drain timer.
    pub prepare: Duration,
    pub upload: Duration,
    pub readout: Duration,
    runs: u64,
    submit: Duration,
    doorbell: Duration,
    increments: u64,
    patched: u64,
    skipped: u64,
    passthrough: u64,
}

impl Reports {
    pub(crate) fn add(&mut self, r: &RunReport) {
        self.runs += 1;
        self.submit += r.submit_to_drain;
        self.doorbell += r.doorbell;
        self.increments += u64::from(r.compute_increments);
        self.patched += u64::from(r.mme_patched);
        self.skipped += u64::from(r.mme_skipped);
        self.passthrough += u64::from(r.mme_passthrough);
    }

    fn json(&self) -> String {
        format!(
            "{{\"runs\":{},\"submit_us\":{},\"doorbell_ns\":{},\"increments\":{},\"patched\":{},\"skipped\":{},\"passthrough\":{}}}",
            self.runs, self.submit.as_micros(), self.doorbell.as_nanos(),
            self.increments, self.patched, self.skipped, self.passthrough
        )
    }
}

pub(super) struct Step {
    pub run: std::sync::Arc<str>,
    pub step: u64,
    pub position: usize,
    pub rows: u32,
    pub committed: usize,
    pub prompt: usize,
    pub reused: u64,
    pub wall: Duration,
    pub elapsed: Duration,
    pub ttft: Duration,
    pub target: Reports,
    pub draft: Reports,
    pub dropped: u64,
}

pub(super) struct Sample {
    pub status: &'static str,
    pub ticks: u32,
    pub elapsed: Duration,
    pub words: Vec<u32>,
}

impl Sample {
    pub fn empty(status: &'static str) -> Self {
        Self {
            status,
            ticks: 0,
            elapsed: Duration::ZERO,
            words: vec![],
        }
    }

    /// A route is a single row with distinct experts. No result is usable
    /// if the two projections disagreed or if the device published nulls.
    pub fn checked(model: Model, rows: u32, words: Vec<u32>, invalid: u32) -> Self {
        let count = model.words(rows);
        if invalid != 0 || words.len() != count {
            return Self::empty("invalid");
        }
        if matches!(model, Model::Routed)
            && words.chunks_exact(2).any(|layer| {
                let ids = layer
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>();
                ids.iter().enumerate().any(|(i, id)| ids[..i].contains(id))
            })
        {
            return Self::empty("invalid");
        }
        Self {
            words,
            ..Self::empty("ok")
        }
    }
}

fn matrix<T: std::fmt::Display>(
    out: &mut String,
    name: &str,
    values: impl Iterator<Item = T>,
    columns: usize,
) {
    write!(out, ",\"{name}\":[").unwrap();
    for (i, value) in values.enumerate() {
        if i % columns == 0 {
            if i > 0 {
                out.push_str("],");
            }
            out.push('[');
        } else {
            out.push(',');
        }
        write!(out, "{value}").unwrap();
    }
    out.push_str("]]");
}

impl Step {
    pub fn json(&self, model: Model, sample: Sample) -> String {
        let (name, precision) = match model {
            Model::Routed => ("Qwen4-35B-A3B", "BF16"),
            Model::Dense { fp8 } => ("Qwen3.8-27B", if fp8 { "FP8" } else { "BF16" }),
        };
        let phase = if self.step == 0 { "prefill" } else { "decode" };
        let mut out = format!(
            "{{\"schema\":\"{SCHEMA}\",\"run\":\"{}\",\"step\":{},\"phase\":\"{phase}\",\
             \"backend\":\"direct\",\"model\":\"{name}\",\"precision\":\"{precision}\",\"layers\":{},\
             \"position\":{},\"rows\":{},\"committed\":{},\"prompt\":{},\"reused\":{},\
             \"wall_us\":{},\"elapsed_us\":{},\"ttft_us\":{},\"target\":{},\"draft\":{},\
             \"arc\":{},\"sample\":\"{}\",\"sample_us\":{},\"arc_ticks\":{},\"dropped\":{}",
            self.run, self.step, model.layers(), self.position, self.rows, self.committed, self.prompt, self.reused,
            self.wall.as_micros(), self.elapsed.as_micros(), self.ttft.as_micros(),
            self.target.json(), self.draft.json(), fw::ARC_OBSERVER, sample.status,
            sample.elapsed.as_micros(), sample.ticks, self.dropped
        );
        // DSpine's next draft belongs to the step that consumes it.
        // Sum before rounding so short host operations retain their weight.
        if self.step != 0 {
            write!(
                out,
                r#","host":{{"prepare_us":{},"upload_us":{},"readout_us":{}}}"#,
                (self.target.prepare + self.draft.prepare).as_micros(),
                (self.target.upload + self.draft.upload).as_micros(),
                (self.target.readout + self.draft.readout).as_micros(),
            )
            .unwrap();
        }
        if !sample.words.is_empty() {
            match model {
                Model::Routed => matrix(
                    &mut out,
                    "routes",
                    sample.words.iter().flat_map(|x| x.to_le_bytes()),
                    8,
                ),
                Model::Dense { .. } => {
                    write!(out, ",\"channels\":{}", fw::OBS_CHANNELS).unwrap();
                    matrix(
                        &mut out,
                        "bf16_peaks",
                        sample
                            .words
                            .iter()
                            .flat_map(|x| [*x as u16, (*x >> 16) as u16]),
                        self.rows as usize,
                    );
                }
            }
        }
        out.push('}');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;

    fn test_step(rows: u32) -> Step {
        Step {
            run: "test".into(),
            step: 1,
            position: 12,
            rows,
            committed: 1,
            prompt: 12,
            reused: 0,
            wall: Duration::from_micros(2000),
            elapsed: Duration::from_micros(3000),
            ttft: Duration::from_micros(1000),
            target: Reports::default(),
            draft: Reports::default(),
            dropped: 0,
        }
    }

    #[test]
    fn projection_disagreement_and_duplicate_or_short_rows_are_gaps() {
        let model = Model::Routed;
        for (raw, invalid) in [(vec![0; 80], 0), (vec![0; 79], 0), (vec![0; 80], 1)] {
            let s = Sample::checked(model, 1, raw, invalid);
            assert_eq!(s.status, "invalid");
            let f = parse_json(&test_step(1).json(model, s)).unwrap();
            assert!(f.get("routes").is_none());
        }
        let words = [0x03ff_0100, 0x0706_0504].repeat(40);
        let s = Sample::checked(model, 1, words, 0);
        let f = parse_json(&test_step(1).json(model, s)).unwrap();
        let layers = f.get("routes").unwrap().as_array().unwrap();
        assert_eq!(layers.len(), 40);
        assert_eq!(layers[39].dump(), "[0,1,255,3,4,5,6,7]");
    }

    #[test]
    fn widest_trace_fits_worker_and_preserves_nonfinite_bf16() {
        let model = Model::Dense { fp8: true };
        for rows in [1, 8, 16] {
            let s = Sample::checked(model, rows, vec![0x7fc1_7f80; model.words(rows)], 0);
            let frame = test_step(rows).json(model, s);
            assert!(frame.len() < 16 * 1024);
            let f = parse_json(&frame).unwrap();
            let layers = f.get("bf16_peaks").unwrap().as_array().unwrap();
            assert_eq!(layers.len(), 64);
            assert_eq!(layers[0].as_array().unwrap().len(), rows as usize);
            assert_eq!(layers[0].as_array().unwrap()[0].as_u64(), Some(0x7f80));
        }
    }
}
