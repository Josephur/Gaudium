//! One record of the observatory: the times and counts of a step.
//!
//! One clock domain for host intervals. Doorbell is a subset of submit to
//! drain. The per-ARC descriptor counts are independent of elapsed time.
use super::{
    fw,
    gather::{decode_routes_strided, CellGrid, CELL_ENCODING},
    Kind, Model,
};
use crate::{base64, observatory::SCHEMA};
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
    pub(super) increments: u64,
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

    /// Counts what `other` did too.
    pub(crate) fn join(&mut self, other: &Self) {
        self.prepare += other.prepare;
        self.upload += other.upload;
        self.readout += other.readout;
        self.runs += other.runs;
        self.submit += other.submit;
        self.doorbell += other.doorbell;
        self.increments += other.increments;
        self.patched += other.patched;
        self.skipped += other.skipped;
        self.passthrough += other.passthrough;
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
    pub job: Option<u64>,
    /// Of several lanes: which one the request is on, and how many there are.
    pub lane: Option<[usize; 2]>,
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
    /// Decoded routed expert IDs (`layers * top_k`), present for `ok` routed steps.
    pub routes: Option<Vec<u16>>,
    /// Decoded BF16 activation peaks (`(sampled_rows, layers * sampled_rows)`), present for `ok`
    /// dense steps and optionally on routed steps that also sample layer outputs.
    pub peaks: Option<(u32, Vec<u16>)>,
    /// Optional 256-cell channel-group peak grid for one committed dense row.
    pub cells: Option<CellGrid>,
}

impl Sample {
    pub fn empty(status: &'static str) -> Self {
        Self {
            status,
            ticks: 0,
            elapsed: Duration::ZERO,
            routes: None,
            peaks: None,
            cells: None,
        }
    }

    /// Checks a NIC-core readback. A routed NIC readback carries 8 distinct expert IDs per layer;
    /// a dense readback (including routed models whose NIC core reads `bf16_peaks`) carries
    /// `layers * rows` unsigned BF16 magnitudes.
    pub fn checked(model: &Model, rows: u32, words: Vec<u32>, invalid: u32) -> Self {
        let count = model.words(rows);
        if invalid != 0 || words.len() != count || rows == 0 {
            return Self::empty("invalid");
        }
        if model.reads_nic_routes() {
            let mut routes = Vec::with_capacity(model.layers * model.top_k);
            for layer in words.chunks_exact(2) {
                let ids: [u8; 8] = [
                    layer[0] as u8,
                    (layer[0] >> 8) as u8,
                    (layer[0] >> 16) as u8,
                    (layer[0] >> 24) as u8,
                    layer[1] as u8,
                    (layer[1] >> 8) as u8,
                    (layer[1] >> 16) as u8,
                    (layer[1] >> 24) as u8,
                ];
                if ids.iter().enumerate().any(|(i, id)| usize::from(*id) >= model.experts || ids[..i].contains(id)) {
                    return Self::empty("invalid");
                }
                routes.extend(ids.into_iter().map(u16::from));
            }
            return Self {
                routes: Some(routes),
                ..Self::empty("ok")
            };
        }
        let peaks: Vec<u16> = words
            .iter()
            .flat_map(|x| [*x as u16, (*x >> 16) as u16])
            .take(model.layers * rows as usize)
            .collect();
        if peaks.iter().any(|&v| v >= 0x8000) {
            return Self::empty("invalid");
        }
        Self {
            peaks: Some((rows, peaks)),
            ..Self::empty("ok")
        }
    }

    /// Combines gathered `L{l}_rid` bytes with an optional NIC `bf16_peaks` sample on a routed
    /// model whose NIC core reads peaks (`model.has_peaks`).
    pub fn from_gathered_routes(
        model: &Model,
        peaks_sample: Sample,
        raw_routes: Option<&[u8]>,
        layer_stride: usize,
        missing_status: &'static str,
    ) -> Self {
        let Some(raw) = raw_routes else {
            return Self {
                ticks: peaks_sample.ticks,
                elapsed: peaks_sample.elapsed,
                ..Self::empty(missing_status)
            };
        };
        let Some(routes) = decode_routes_strided(raw, model.layers, model.top_k, model.experts, layer_stride) else {
            return Self {
                ticks: peaks_sample.ticks,
                elapsed: peaks_sample.elapsed,
                ..Self::empty("invalid")
            };
        };
        let peaks = if peaks_sample.status == "ok" {
            peaks_sample.peaks
        } else {
            None
        };
        Self {
            status: "ok",
            ticks: peaks_sample.ticks,
            elapsed: peaks_sample.elapsed,
            routes: Some(routes),
            peaks,
            cells: None,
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
    pub fn json(&self, model: &Model, sample: Sample) -> String {
        let (mut name, precision) = (String::new(), model.precision);
        crate::json::escape_json_into(&mut name, &model.name);
        let phase = if self.step == 0 { "prefill" } else { "decode" };
        let mut out = format!(
            "{{\"schema\":\"{SCHEMA}\",\"run\":\"{}\",\"step\":{},\"phase\":\"{phase}\",\
             \"backend\":\"direct\",\"model\":\"{name}\",\"precision\":\"{precision}\",\"kind\":\"{}\",\"layers\":{},\
             \"position\":{},\"rows\":{},\"committed\":{},\"prompt\":{},\"reused\":{},\
             \"wall_us\":{},\"elapsed_us\":{},\"ttft_us\":{},\"target\":{},\"draft\":{},\
             \"arc\":{},\"sample\":\"{}\",\"sample_us\":{},\"arc_ticks\":{},\"dropped\":{}",
            self.run, self.step, model.kind.name(), model.layers, self.position, self.rows, self.committed, self.prompt, self.reused,
            self.wall.as_micros(), self.elapsed.as_micros(), self.ttft.as_micros(),
            self.target.json(), self.draft.json(), fw::ARC_OBSERVER, sample.status,
            sample.elapsed.as_micros(), sample.ticks, self.dropped
        );
        if let Some(job) = self.job {
            write!(out, ",\"job\":{job}").unwrap();
        }
        if let Some([lane, lanes]) = self.lane {
            write!(out, ",\"lane\":{lane},\"lanes\":{lanes}").unwrap();
        }
        if model.kind == Kind::Routed {
            write!(out, ",\"experts\":{}", model.experts).unwrap();
        }
        if let Some(sram) = model.sram.filter(|s| s.capacity_bytes() > 0) {
            write!(
                out,
                ",\"sram_used\":{},\"sram_capacity\":{}",
                sram.used_bytes(),
                sram.capacity_bytes()
            )
            .unwrap();
        }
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
        if sample.status == "ok" {
            if let Some(routes) = &sample.routes {
                matrix(&mut out, "routes", routes.iter(), model.top_k);
            }
            if let Some((sampled_rows, peaks)) = &sample.peaks {
                write!(out, ",\"channels\":{}", fw::OBS_CHANNELS).unwrap();
                // A reader bound to fewer rows than the program ran
                // samples the step's leading rows only, and says so.
                if *sampled_rows != self.rows {
                    write!(out, ",\"sampled_rows\":{sampled_rows}").unwrap();
                }
                matrix(&mut out, "bf16_peaks", peaks.iter(), *sampled_rows as usize);
            }
            if let Some(cells) = &sample.cells {
                let b64 = base64::encode(&cells.data);
                write!(
                    out,
                    r#","cells":{{"count":{},"hidden":{},"row":{},"encoding":"{CELL_ENCODING}","data":"{b64}"}}"#,
                    cells.count, cells.hidden, cells.row
                )
                .unwrap();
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
            job: None,
            lane: None,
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
    fn reused_lane_keeps_the_job_of_each_observer_step() {
        let model = &Model::routed("test", "BF16", 40);
        for job in [Some(12), Some(1 << 36), None] {
            let mut step = test_step(1);
            step.lane = Some([2, 4]);
            step.job = job;
            let frame = step.json(model, Sample::checked(model, 1, vec![], 0));
            let parsed = parse_json(&frame).unwrap();
            assert_eq!(parsed.get("job").and_then(|j| j.as_u64()), job);
        }
    }

    #[test]
    fn projection_disagreement_and_duplicate_or_short_rows_are_gaps() {
        let model = &Model::routed("Qwen4-35B-A3B", "BF16", 40);
        for (raw, invalid) in [(vec![0; 80], 0), (vec![0; 79], 0), (vec![0; 80], 1)] {
            let s = Sample::checked(model, 1, raw, invalid);
            assert_eq!(s.status, "invalid");
            let f = parse_json(&test_step(1).json(model, s)).unwrap();
            assert!(f.get("routes").is_none());
        }
        let words = [0x03ff_0100, 0x0706_0504].repeat(40);
        let s = Sample::checked(model, 1, words, 0);
        let f = parse_json(&test_step(1).json(model, s)).unwrap();
        assert_eq!(f.get("model").unwrap().as_str(), Some("Qwen4-35B-A3B"));
        assert_eq!(f.get("kind").unwrap().as_str(), Some("routed"));
        assert_eq!(f.get("experts").unwrap().as_u64(), Some(256));
        assert_eq!(f.get("layers").unwrap().as_u64(), Some(40));
        let layers = f.get("routes").unwrap().as_array().unwrap();
        assert_eq!(layers.len(), 40);
        assert_eq!(layers[39].dump(), "[0,1,255,3,4,5,6,7]");
    }

    #[test]
    fn frame_names_sram_footprint_only_when_one_was_stamped() {
        // No program prepared in the session: no footprint, no fields, so the
        // Observatory keeps saying SRAM occupancy is not in the capture.
        let model = &Model::routed("Qwen4-35B-A3B", "BF16", 40);
        let f = parse_json(&test_step(1).json(model, Sample::checked(model, 1, vec![0x03ff_0100, 0x0706_0504].repeat(40), 0))).unwrap();
        assert!(f.get("sram_used").is_none() && f.get("sram_capacity").is_none());
        // A zero-capacity default footprint is not a measurement either.
        let mut model = Model::routed("Qwen4-35B-A3B", "BF16", 40);
        model.sram = Some(g2cf_exec::runtime::dag::SramFootprint::default());
        let f = parse_json(&test_step(1).json(&model, Sample::checked(&model, 1, vec![0x03ff_0100, 0x0706_0504].repeat(40), 0))).unwrap();
        assert!(f.get("sram_used").is_none() && f.get("sram_capacity").is_none());
    }

    #[test]
    fn routed_frame_can_carry_both_gathered_routes_and_bf16_peaks() {
        let model = &Model::routed_with_peaks("Qwen3.6-35B-A3B", "FP8", 40, 256, 8, 4096);
        let peaks = Sample::checked(model, 1, vec![0x3f80_4000; model.words(1)], 0);
        assert_eq!(peaks.status, "ok");
        let raw_routes: Vec<u8> = (0..40u32)
            .flat_map(|l| (0..8u32).map(move |k| ((l + k) % 256).to_le_bytes()))
            .flatten()
            .collect();
        let combined = Sample::from_gathered_routes(model, peaks, Some(&raw_routes), 32, "busy");
        assert_eq!(combined.status, "ok");
        let frame = test_step(8).json(model, combined);
        assert!(frame.len() < 48 * 1024);
        let f = parse_json(&frame).unwrap();
        assert_eq!(f.get("kind").unwrap().as_str(), Some("routed"));
        assert_eq!(f.get("experts").unwrap().as_u64(), Some(256));
        assert_eq!(f.get("routes").unwrap().as_array().unwrap().len(), 40);
        assert_eq!(f.get("bf16_peaks").unwrap().as_array().unwrap().len(), 40);
        assert_eq!(f.get("sampled_rows").unwrap().as_u64(), Some(1));
        assert_eq!(f.get("channels").unwrap().as_u64(), Some(16));
    }

    #[test]
    fn dense_frame_with_256_cells_across_64_layers_fits_worker_limit() {
        let model = &Model::dense("Qwen3.8-27B", "FP8", 64, u64::from(fw::OBS_STRIDE));
        let mut s = Sample::checked(model, 16, vec![0x3f80_4000; model.words(16)], 0);
        s.cells = Some(CellGrid {
            count: 256,
            hidden: 5120,
            row: 0,
            data: vec![120u8; 64 * 256],
        });
        let frame = test_step(16).json(model, s);
        assert!(frame.len() < 48 * 1024, "frame size {} exceeds 48 KiB", frame.len());
        let f = parse_json(&frame).unwrap();
        let cells = f.get("cells").unwrap();
        assert_eq!(cells.get("count").unwrap().as_u64(), Some(256));
        assert_eq!(cells.get("hidden").unwrap().as_u64(), Some(5120));
        assert_eq!(cells.get("row").unwrap().as_u64(), Some(0));
        assert_eq!(cells.get("encoding").unwrap().as_str(), Some(CELL_ENCODING));
        let decoded = base64::decode(cells.get("data").unwrap().as_str().unwrap()).unwrap();
        assert_eq!(decoded.len(), 64 * 256);
    }

    #[test]
    fn widest_trace_fits_worker_and_preserves_nonfinite_bf16() {
        let model = &Model::dense("Qwen3.8-27B", "FP8", 64, u64::from(fw::OBS_STRIDE));
        for rows in [1, 8, 16] {
            let s = Sample::checked(model, rows, vec![0x7fc1_7f80; model.words(rows)], 0);
            let frame = test_step(rows).json(model, s);
            assert!(frame.len() < 16 * 1024);
            let f = parse_json(&frame).unwrap();
            assert_eq!(f.get("precision").unwrap().as_str(), Some("FP8"));
            assert!(f.get("sampled_rows").is_none() && f.get("lane").is_none() && f.get("lanes").is_none());
            let of = Step { lane: Some([3, 16]), ..test_step(rows) };
            let on_a_lane = of.json(model, Sample::checked(model, rows, vec![0x7fc1_7f80; model.words(rows)], 0));
            assert!(on_a_lane.len() < 16 * 1024);
            let g = parse_json(&on_a_lane).unwrap();
            assert_eq!([g.get("lane").unwrap().as_u64(), g.get("lanes").unwrap().as_u64()], [Some(3), Some(16)]);
            let layers = f.get("bf16_peaks").unwrap().as_array().unwrap();
            assert_eq!(layers.len(), 64);
            assert_eq!(layers[0].as_array().unwrap().len(), rows as usize);
            assert_eq!(layers[0].as_array().unwrap()[0].as_u64(), Some(0x7f80));
        }
    }

    #[test]
    fn a_row_zero_reader_names_what_it_sampled_for_any_depth() {
        // An odd layer count leaves half a result word unused.
        // the frames name the directory of the checkpoint
        let model = &Model::dense("/models/any \"model\"/", "BF16", 51, 13312);
        assert_eq!(model.words(1), 26);
        let s = Sample::checked(model, 1, vec![0x0002_0001; 26], 0);
        let f = parse_json(&test_step(16).json(model, s)).unwrap();
        assert_eq!(f.get("model").unwrap().as_str(), Some("any \"model\""));
        assert_eq!(f.get("kind").unwrap().as_str(), Some("dense"));
        assert_eq!(f.get("rows").unwrap().as_u64(), Some(16));
        assert_eq!(f.get("sampled_rows").unwrap().as_u64(), Some(1));
        let layers = f.get("bf16_peaks").unwrap().as_array().unwrap();
        assert_eq!(layers.len(), 51);
        assert!(layers.iter().all(|l| l.as_array().unwrap().len() == 1));
        assert_eq!(layers[50].as_array().unwrap()[0].as_u64(), Some(1));
        assert_eq!(Sample::checked(model, 0, vec![], 0).status, "invalid");
    }
}
