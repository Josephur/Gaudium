//! Capture the committed BF16 rows that a Direct model already retains until its next decode.

use super::{TapSource, View, source::Step};
use crate::core::kv_cache;
use crate::engine::insight::{TapModel, tap_file};
use crate::nic::options::{self, CAPTURE_FLAG, Options, TapKind};
use g2cf_exec::{arena::Span, runtime::dag::DagSession};
use std::collections::BTreeMap;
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

    pub(crate) fn bind(self, source: &dyn TapSource) -> Result<Capture, String> {
        let width_bytes = u64::from(self.geometry.hidden) * 2;
        if width_bytes == 0 || width_bytes > self.hidden_stride {
            return Err(format!("{CAPTURE_FLAG}: invalid stride of a hidden row"));
        }
        let mut planes = BTreeMap::new();
        for width in source.widths() {
            for &odd in source.parities() {
                let row_views = self
                    .tensors
                    .iter()
                    .map(|(_, unit)| {
                        let view = source.hidden(u64::from(*unit), 0, width, odd)?;
                        checked(
                            view.0.span(),
                            view.1,
                            width,
                            width_bytes,
                            self.hidden_stride,
                        )?;
                        Ok(view)
                    })
                    .collect::<Result<_, String>>()?;
                planes.insert((width, odd), row_views);
            }
        }
        if planes.is_empty() {
            return Err(format!("{CAPTURE_FLAG}: no bound decode width"));
        }
        let (path, writer) = open_writer(self.dir, self.geometry, &self.tensors);
        Ok(Capture {
            writer,
            request_open: false,
            path,
            planes,
            row_bytes: width_bytes,
            stride: self.hidden_stride,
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

// TODO(rusty-bends-overhaul): the visible bytes of every bound row lie within both the tensor
// view and its resident allocation, and fit in a GDMTAPS1 record.
fn checked(
    buffer: Span,
    span: Span,
    width: u32,
    row_bytes: u64,
    stride: u64,
) -> Result<(), String> {
    let extent = u64::from(width.saturating_sub(1))
        .checked_mul(stride)
        .and_then(|n| n.checked_add(row_bytes));
    let end = span
        .address()
        .checked_sub(buffer.address())
        .and_then(|offset| offset.checked_add(span.bytes()));
    if width == 0
        || extent.is_none_or(|n| n > span.bytes())
        || end.is_none_or(|end| end > buffer.bytes())
        || row_bytes
            .checked_mul(u64::from(width))
            .is_none_or(|n| n > u64::from(u32::MAX))
    {
        return Err(format!(
            "{CAPTURE_FLAG}: hidden rows exceed their bound view"
        ));
    }
    Ok(())
}

pub(crate) struct Capture<W: Write = File> {
    writer: Option<tap_file::Writer<W>>,
    request_open: bool,
    path: PathBuf,
    planes: BTreeMap<(u32, bool), Vec<View>>,
    row_bytes: u64,
    stride: u64,
}

impl<W: Write> Capture<W> {
    #[cfg(test)]
    pub(crate) fn for_test(output: W, name: &str, unit: u32) -> io::Result<Self> {
        Ok(Self {
            writer: Some(tap_file::Writer::new(
                output,
                tap_file::Geometry {
                    hidden: 2,
                    kv_heads: 1,
                    query_heads_per_kv_head: 1,
                    head_dim: 2,
                    kv_elem_bytes: 2,
                },
                [(name, TapKind::Hidden, unit)].into_iter(),
            )?),
            request_open: false,
            path: "taps.bin".into(),
            planes: BTreeMap::new(),
            row_bytes: 4,
            stride: 4,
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
            planes: BTreeMap::new(),
            row_bytes: 4,
            stride: 4,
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
        let accepted = step.committed;
        if step.lane != 0
            || accepted == 0
            || accepted > step.width as usize
            || accepted != input.len()
            || accepted != output.len()
        {
            return Err(self.failed("invalid decode metadata"));
        }
        let planes = self
            .planes
            .get(&(step.width, step.odd))
            .ok_or_else(|| self.failed("unbound decode width or parity"))?;
        let metadata = tap_file::Step {
            path_code: u32::from(step.width > 1),
            slot: u32::from(step.odd),
            total_rows: step.width,
            cursor: step.pos as u64,
            toks_in: input,
            toks_out: output,
            top1: logprobs,
        };
        let raw = planes.iter().map(|&(buffer, span)| {
            let offset = span.address() - buffer.address();
            let bytes = (accepted as u64 - 1) * self.stride + self.row_bytes;
            session
                .download_range(buffer, offset, bytes)
                .map_err(|e| self.failed(e))
        });
        let record = encode(
            &metadata,
            self.row_bytes as usize,
            self.stride as usize,
            raw,
        )?;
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
    eprintln!(
        "[{CAPTURE_FLAG}] disabled capture at {}: {error}",
        path.display()
    );
}

fn encode(
    meta: &tap_file::Step<'_>,
    row_bytes: usize,
    stride: usize,
    raw: impl Iterator<Item = Result<Vec<u8>, String>>,
) -> Result<tap_file::StepRecord, String> {
    let accepted = meta.toks_in.len();
    let expected = (accepted - 1) * stride + row_bytes;
    let mut record = tap_file::StepRecord::new(meta, accepted, 0);
    for bytes in raw {
        let mut bytes = bytes?;
        if bytes.len() != expected {
            return Err(format!("{CAPTURE_FLAG}: incomplete hidden rows"));
        }
        // Keep the leading committed rows and strip their HBM row padding.
        if row_bytes != stride {
            for row in 1..accepted {
                bytes.copy_within(row * stride..row * stride + row_bytes, row * row_bytes);
            }
            bytes.truncate(accepted * row_bytes);
        }
        record.tensor(&bytes);
    }
    Ok(record)
}

#[cfg(test)]
mod tests {
    use super::*;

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
            watchdog_unit: 3,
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
        Ok(())
    }
}
