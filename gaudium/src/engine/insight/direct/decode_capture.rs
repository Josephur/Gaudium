//! Capture the committed BF16 rows that a Direct model already retains until its next decode.

use super::{
    host_rows::{BufferSpan, HostRows, TapKey},
    lanes::StepPlanes,
    source::Step,
    TapSource,
};
use crate::core::kv_cache;
use crate::engine::insight::{TapModel, tap_file};
use crate::nic::options::{self, CAPTURE_FLAG, Options, TapKind};
use g2cf_exec::runtime::dag::DagSession;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

pub(crate) struct Plan {
    dir: PathBuf,
    geometry: tap_file::Geometry,
    hidden_stride: u64,
    tensors: Vec<(String, u32)>,
}

impl Plan {
    pub(crate) fn selected(
        model: &TapModel,
        lanes: u64,
        bf16: bool,
    ) -> Result<Option<Self>, String> {
        Self::select(options::get(), model, lanes, bf16)
    }

    fn select(
        opts: &Options,
        model: &TapModel,
        lanes: u64,
        bf16: bool,
    ) -> Result<Option<Self>, String> {
        let Some(dir) = &opts.capture_dir else {
            return Ok(None);
        };
        if lanes != 1 || !bf16 || !model.hidden_bf16 {
            return Err(format!(
                "{CAPTURE_FLAG} for {} Direct requires a one-lane BF16 generation load",
                model.family
            ));
        }
        let tensors = opts.capture_tensors.iter().map(|name| {
            match options::parse_tensor(name) {
                Some((unit, TapKind::Hidden)) if unit < model.units && *name == model.tensor_name(unit, TapKind::Hidden) => {
                    Ok((name.clone(), u32::try_from(unit).map_err(|_| "tap unit exceeds file format")?))
                }
                _ => Err(format!("{CAPTURE_FLAG} for {} Direct cannot capture {name}: select a post-layer hidden row of this checkpoint", model.family)),
            }
        }).collect::<Result<Vec<_>, String>>()?;
        if tensors.is_empty() {
            return Err(format!(
                "{CAPTURE_FLAG} requires at least one decode tensor"
            ));
        }
        let dim = |n| u32::try_from(n).map_err(|_| "tap geometry exceeds file format".to_string());
        Ok(Some(Self {
            dir: dir.clone(),
            geometry: tap_file::Geometry {
                hidden: dim(model.hidden)?,
                kv_heads: dim(model.nkv)?,
                query_heads_per_kv_head: dim(model.gq)?,
                head_dim: dim(model.dh)?,
                kv_elem_bytes: dim(kv_cache::elem_bytes(model.kv_dtype))?,
            },
            hidden_stride: model.hidden_stride,
            tensors,
        }))
    }

    pub(crate) fn units(&self) -> impl Iterator<Item = usize> + '_ {
        self.tensors.iter().map(|(_, unit)| *unit as usize)
    }

    pub(crate) fn bind_rows(&self, source: &dyn TapSource) -> Result<HostRows, String> {
        let width_bytes = u64::from(self.geometry.hidden) * 2;
        let keys: Vec<TapKey> = self.units().map(|unit| TapKey::hidden(unit as u64)).collect();
        HostRows::bind(source, 1, width_bytes, self.hidden_stride, &keys)
            .map_err(|e| format!("{CAPTURE_FLAG}: {e}"))
    }

    pub(crate) fn bind(self, source: &dyn TapSource) -> Result<Capture, String> {
        let rows = self.bind_rows(source)?;
        let keys: Vec<TapKey> = self.units().map(|unit| TapKey::hidden(unit as u64)).collect();
        self.open_with_rows(keys, Some(rows))
    }

    /// Opens the capture file without binding a private [`HostRows`] reader, for callers that
    /// drive [`Capture::step_on_rows`] with a [`HostRows`] shared beside [`SteerReadout`].
    pub(crate) fn open_shared(self) -> Result<Capture, String> {
        let keys: Vec<TapKey> = self
            .tensors
            .iter()
            .map(|(_, unit)| TapKey::hidden(u64::from(*unit)))
            .collect();
        self.open_with_rows(keys, None)
    }

    fn open_with_rows(self, keys: Vec<TapKey>, rows: Option<HostRows>) -> Result<Capture, String> {
        let (path, writer) = open_writer(self.dir, self.geometry, &self.tensors);
        Ok(Capture {
            writer,
            request_open: false,
            path,
            keys,
            rows,
        })
    }
}

fn open_writer(
    mut path: PathBuf,
    geometry: tap_file::Geometry,
    tensors: &[(String, u32)],
) -> (PathBuf, Option<tap_file::Writer<File>>) {
    let opened = fs::create_dir_all(&path)
        .and_then(|()| tap_file::open_numbered(&path))
        .and_then(|(file_path, file)| {
            path = file_path;
            let tensors = tensors.iter().map(|(name, unit)| (name, TapKind::Hidden, *unit));
            tap_file::Writer::new(file, geometry, tensors)
        });
    let writer = match opened {
        Ok(writer) => Some(writer),
        Err(error) => {
            disabled(&path, error);
            None
        }
    };
    (path, writer)
}
pub(crate) struct Capture<W: Write = File> {
    writer: Option<tap_file::Writer<W>>,
    request_open: bool,
    path: PathBuf,
    keys: Vec<TapKey>,
    rows: Option<HostRows>,
}

impl<W: Write> Capture<W> {
    #[cfg(test)]
    pub(crate) fn for_test(output: W, name: &str, unit: u32) -> io::Result<Self> {
        Self::for_test_hidden(output, name, unit, 2)
    }

    #[cfg(test)]
    pub(crate) fn for_test_hidden(output: W, name: &str, unit: u32, hidden: u32) -> io::Result<Self> {
        Ok(Self {
            writer: Some(tap_file::Writer::new(
                output,
                tap_file::Geometry {
                    hidden,
                    kv_heads: 1,
                    query_heads_per_kv_head: 1,
                    head_dim: 2,
                    kv_elem_bytes: 2,
                },
                [(name, TapKind::Hidden, unit)].into_iter(),
            )?),
            request_open: false,
            path: "taps.bin".into(),
            keys: vec![TapKey::hidden(u64::from(unit))],
            rows: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn open_for_test(dir: &Path, name: &str, unit: u32) -> Capture<File> {
        let geometry = tap_file::Geometry {
            hidden: 2,
            kv_heads: 1,
            query_heads_per_kv_head: 1,
            head_dim: 2,
            kv_elem_bytes: 2,
        };
        let tensors = [(name.to_owned(), unit)];
        let (path, writer) = open_writer(dir.to_path_buf(), geometry, &tensors);
        Capture {
            writer,
            request_open: false,
            path,
            keys: vec![TapKey::hidden(u64::from(unit))],
            rows: None,
        }
    }

    /// Whether the capture file is open and still accepting records (false if opening failed or a
    /// later write disabled capture for this load).
    pub(crate) fn is_active(&self) -> bool {
        self.writer.is_some()
    }

    pub(crate) fn begin(&mut self, prompt: &[i32]) {
        self.write(|file| file.begin_request(prompt));
        self.request_open = self.writer.is_some();
    }

    /// Read the rows only after the step drains and the sampler commits their tokens, before a
    /// successor can overwrite the planes. Padding and rejected candidates never enter the file.
    pub(crate) fn step(
        &mut self,
        session: &mut DagSession,
        step: Step,
        input: &[i32],
        output: &[i32],
        logprobs: &[f32],
    ) -> Result<(), String> {
        if self.writer.is_none() {
            return Ok(());
        }
        let mut rows = self
            .rows
            .take()
            .ok_or_else(|| self.failed("missing bound host row reader"))?;
        rows.begin_step();
        let res = self.step_on_rows(&mut rows, step, input, output, logprobs, |buf, off, n| {
            session.download_range(buf, off, n).map_err(|e| e.to_string())
        });
        self.rows = Some(rows);
        res
    }

    /// Writes one drained step using a caller-owned shared [`HostRows`] reader (without resetting
    /// its intra-step download cache so sibling consumers share identical slice transfers).
    pub(crate) fn step_on_rows<B, F>(
        &mut self,
        rows: &mut HostRows<B>,
        step: Step,
        input: &[i32],
        output: &[i32],
        logprobs: &[f32],
        mut download: F,
    ) -> Result<(), String>
    where
        B: BufferSpan,
        F: FnMut(B, u64, u64) -> Result<Vec<u8>, String>,
    {
        if self.writer.is_none() {
            return Ok(());
        }
        let accepted = step.committed;
        if step.lane != 0
            || accepted == 0
            || accepted > step.width as usize
            || accepted != input.len()
            || accepted != output.len()
        {
            return Err(self.failed("invalid decode metadata"));
        }
        let metadata = tap_file::Step {
            path_code: u32::from(step.width > 1),
            slot: u32::from(step.odd),
            total_rows: step.width,
            cursor: step.pos as u64,
            toks_in: input,
            toks_out: output,
            top1: logprobs,
        };
        let of = StepPlanes::Own { width: step.width, odd: step.odd };
        let mut record = tap_file::StepRecord::new(&metadata, accepted, 0);
        for &key in &self.keys {
            let packed = rows
                .read_key_with(of, step.lane, accepted, key, &mut download)
                .map_err(|e| self.failed(e))?
                .ok_or_else(|| self.failed("unbound decode tap key"))?;
            record.tensor(packed);
        }
        self.write(|file| file.step(record));
        Ok(())
    }

    pub(crate) fn end(&mut self) {
        if std::mem::take(&mut self.request_open) {
            self.write(|file| file.end_request().and_then(|()| file.flush()));
        }
    }

    /// Preserve partial data after an interrupted device request. The missing end
    /// record lets the reader refuse the cut request.
    pub(crate) fn abort(&mut self) {
        if std::mem::take(&mut self.request_open) {
            self.write(tap_file::Writer::flush);
            self.writer = None;
        }
    }

    fn write(&mut self, write: impl FnOnce(&mut tap_file::Writer<W>) -> io::Result<()>) {
        // File I/O is optional. Device transfer errors above still go through the owner's drain.
        if let Some(Err(error)) = self.writer.as_mut().map(write) {
            self.writer = None;
            self.request_open = false;
            disabled(&self.path, error);
        }
    }

    fn failed(&self, error: impl std::fmt::Display) -> String {
        format!("{CAPTURE_FLAG}: {}: {error}", self.path.display())
    }
}

fn disabled(path: &Path, error: io::Error) {
    crate::log_behind!(
        "[{CAPTURE_FLAG}] disabled capture at {}: {error}",
        path.display()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::insight::direct::host_rows::{checked, pack_rows};

    fn encode(
        meta: &tap_file::Step<'_>,
        row_bytes: usize,
        stride: usize,
        raw: impl Iterator<Item = Result<Vec<u8>, String>>,
    ) -> Result<tap_file::StepRecord, String> {
        let accepted = meta.toks_in.len();
        let mut record = tap_file::StepRecord::new(meta, accepted, 0);
        for bytes in raw {
            let packed = pack_rows(bytes?, accepted, row_bytes, stride)
                .map_err(|e| format!("{CAPTURE_FLAG}: {e}"))?;
            record.tensor(&packed);
        }
        Ok(record)
    }

    #[test]
    fn a_hidden_view_must_fit_its_allocation_and_the_wire_lengths() {
        use g2cf_exec::arena::Arena;
        let backing = Arena::hbm(0x1001_6000_0000_0000, 32 << 30)
            .unwrap()
            .backing();
        let buffer = backing.subspan(4096, 4096).unwrap();
        let view = buffer.subspan(64, 32).unwrap();
        assert!(checked(buffer, view, 3, 4, 8).is_ok());
        assert!(checked(buffer, view, 0, 4, 8).is_err());
        assert!(checked(buffer, view, 5, 4, 8).is_err());
        assert!(checked(buffer, backing.subspan(0, 32).unwrap(), 1, 4, 8).is_err());
        assert!(checked(buffer, backing.subspan(8192 - 8, 32).unwrap(), 1, 4, 8).is_err());
        assert!(checked(backing, backing, 1 << 16, 1 << 16, 1 << 16).is_err());
    }

    #[test]
    fn a_failed_file_flush_disables_only_capture() -> io::Result<()> {
        struct FullDisk<'a>(&'a std::cell::Cell<u32>);
        impl Write for FullDisk<'_> {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                self.0.set(self.0.get() + 1);
                Err(io::Error::other("disk full"))
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let attempts = std::cell::Cell::new(0);
        let mut capture = Capture::for_test(FullDisk(&attempts), "L0_out", 0)?;
        capture.begin(&[7]);
        assert!(capture.writer.is_some());
        capture.end();
        assert!(capture.writer.is_none());
        let failed = attempts.get();
        assert!(failed > 0);
        capture.begin(&[8]);
        capture.end();
        capture.abort();
        assert!(capture.writer.is_none());
        assert_eq!(attempts.get(), failed);
        Ok(())
    }

    #[test]
    fn a_finished_request_seals_once_and_a_failed_request_stays_cut() -> io::Result<()> {
        fn records(name: &str, unit: u32, complete: bool) -> io::Result<Vec<u8>> {
            let mut bytes = Vec::new();
            {
                let mut capture = Capture::for_test(&mut bytes, name, unit)?;
                capture.end();
                capture.begin(&[7, 8]);
                if complete {
                    capture.end();
                    capture.end();
                } else {
                    capture.abort();
                    capture.end();
                    capture.begin(&[9]);
                    capture.end();
                }
            }
            Ok(bytes)
        }

        for (name, unit) in [("L30_out", 30), ("L47_out", 47)] {
            let complete = records(name, unit, true)?;
            let cut = records(name, unit, false)?;
            assert_eq!(complete.strip_prefix(cut.as_slice()), Some(&[3, 0, 0, 0, 0, 0, 0, 0][..]));
        }
        Ok(())
    }

    #[test]
    fn a_capture_names_existing_bf16_hidden_units_on_one_lane() {
        use crate::engine::insight::{QueryOrder, Unit};
        let model = TapModel {
            family: "Test",
            unit: Unit::Layer,
            units: 4,
            hidden: 2,
            hidden_stride: 8,
            hidden_bf16: true,
            attention_units: vec![1],
            nkv: 1,
            gq: 1,
            dh: 2,
            query_order: QueryOrder::HeadGroupRows,
            kv_dtype: kv_cache::KvDtype::KvBf16,
            kv_chunk: 4096,
            default_radar_unit: Some(1),
            hidden_name: |i| format!("L{i}_out"),
            query_name: |i| format!("L{i}_qb"),
            kcache_name: |i| format!("L{i}_kcache"),
            kstep_name: None,
        };
        assert!(
            Plan::select(&Options::default(), &model, 2, false)
                .unwrap()
                .is_none()
        );
        let mut opts = Options {
            capture_dir: Some("taps".into()),
            ..Options::default()
        };
        for name in ["A1_out", "L1_qb", "L4_out", "L1_R_out"] {
            opts.capture_tensors = vec![name.into()];
            assert!(Plan::select(&opts, &model, 1, true).is_err(), "{name}");
        }
        opts.capture_tensors = vec!["L3_out".into(), "L0_out".into()];
        assert!(Plan::select(&opts, &model, 2, true).is_err());
        assert!(Plan::select(&opts, &model, 1, false).is_err());
        let plan = Plan::select(&opts, &model, 1, true).unwrap().unwrap();
        assert_eq!(
            plan.tensors,
            vec![("L3_out".into(), 3), ("L0_out".into(), 0)]
        );
    }

    #[test]
    fn packs_the_committed_prefix_of_padded_rows_in_header_order()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut file = Vec::new();
        let mut writer = tap_file::Writer::new(
            &mut file,
            tap_file::Geometry {
                hidden: 2,
                kv_heads: 1,
                query_heads_per_kv_head: 1,
                head_dim: 2,
                kv_elem_bytes: 2,
            },
            [
                ("L2_out", TapKind::Hidden, 2),
                ("L0_out", TapKind::Hidden, 0),
            ]
            .into_iter(),
        )?;
        writer.begin_request(&[7, 8])?;
        let step = tap_file::Step {
            path_code: 1,
            slot: 0,
            total_rows: 4,
            cursor: 2,
            toks_in: &[9, 10],
            toks_out: &[10, 11],
            top1: &[-0.5, -0.25],
        };
        assert!(encode(&step, 4, 6, [Ok(vec![0; 9])].into_iter()).is_err());
        writer.step(encode(
            &step,
            4,
            6,
            [
                Ok(vec![1, 2, 3, 4, 99, 99, 5, 6, 7, 8]),
                Ok(vec![11, 12, 13, 14, 99, 99, 15, 16, 17, 18]),
            ]
            .into_iter(),
        )?)?;
        writer.flush()?;
        drop(writer);
        assert_eq!(&file[..8], tap_file::GDMTAPS_MAGIC);
        assert_eq!(&file[36..42], b"L2_out");
        assert_eq!(&file[54..60], b"L0_out");
        assert_eq!(&file[96..104], &[4, 0, 0, 0, 2, 0, 0, 0]);
        assert_eq!(
            &file[136..],
            &[
                8, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 0, 0, 0, 11, 12, 13, 14, 15, 16, 17, 18,
            ]
        );

        // Running Capture::step_on_rows over a shared HostRows produces byte-for-byte identical
        // GDMTAPS1 output and shares a single download with a second reader of the same view.
        let backing = g2cf_exec::arena::Arena::hbm(0x1001_6000_0000_0000, 4096)?.backing();
        let s2 = backing.subspan(64, 64)?;
        let s0 = backing.subspan(128, 64)?;
        let mut own = std::collections::BTreeMap::new();
        own.insert((0, 4, false), vec![Some((backing, s2)), Some((backing, s0))]);
        let mut shared_rows = HostRows::bind_with_views(
            1,
            4,
            6,
            vec![TapKey::hidden(2), TapKey::hidden(0)],
            own,
            std::collections::BTreeMap::new(),
        )?;
        let mut file_via_shared = Vec::new();
        {
            let mut capture = Capture {
                writer: Some(tap_file::Writer::new(
                    &mut file_via_shared,
                    tap_file::Geometry {
                        hidden: 2,
                        kv_heads: 1,
                        query_heads_per_kv_head: 1,
                        head_dim: 2,
                        kv_elem_bytes: 2,
                    },
                    [("L2_out", TapKind::Hidden, 2), ("L0_out", TapKind::Hidden, 0)].into_iter(),
                )?),
                request_open: false,
                path: "taps.bin".into(),
                keys: vec![TapKey::hidden(2), TapKey::hidden(0)],
                rows: None,
            };
            capture.begin(&[7, 8]);
            shared_rows.begin_step();
            let calls = std::cell::Cell::new(0usize);
            let mut dl = |_: g2cf_exec::arena::Span, off: u64, n: u64| -> Result<Vec<u8>, String> {
                calls.set(calls.get() + 1);
                assert_eq!(n, 10);
                if off == 64 {
                    Ok(vec![1, 2, 3, 4, 99, 99, 5, 6, 7, 8])
                } else {
                    Ok(vec![11, 12, 13, 14, 99, 99, 15, 16, 17, 18])
                }
            };
            capture.step_on_rows(
                &mut shared_rows,
                Step { lane: 0, pos: 2, width: 4, committed: 2, odd: false },
                &[9, 10],
                &[10, 11],
                &[-0.5, -0.25],
                &mut dl,
            )?;
            assert_eq!(calls.get(), 2);
            // A sibling consumer reading L2_out in the same drained step reuses the cached transfer.
            let sibling = shared_rows
                .read_key_with(StepPlanes::Own { width: 4, odd: false }, 0, 2, TapKey::hidden(2), &mut dl)?
                .unwrap();
            assert_eq!(sibling, &[1, 2, 3, 4, 5, 6, 7, 8]);
            assert_eq!(calls.get(), 2, "sibling consumer must reuse the same HostRows download");
            // Flush without end record to compare byte-for-byte against `file` above.
            capture.writer.as_mut().unwrap().flush()?;
        }
        assert_eq!(file_via_shared, file, "HostRows capture output must match byte for byte");
        Ok(())
    }
}
