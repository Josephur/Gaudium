//! GDMTAPS1 framing shared by the capture paths. Callers choose which rows to
//! read and how to lay out each tensor before passing the bytes here.
//!
//! Per-row selected-token log-probability (`Step::top1`, written as `<f4` `lp`
//! after `(tin, tout)`):
//! - Natural log-probability `ln p(tok_out)` (`<= 0.0`) of the emitted token
//!   from the model's unmasked logits (after model soft-cap and suppressed-token
//!   masks, before any request-level bias, penalties, or grammar):
//!   - Unmasked greedy (`temperature <= 0`): whole-row softmax at temperature 1
//!     with no truncation (`F_GREEDY`, the model's own distribution).
//!   - Unmasked sampled (`temperature > 0`): softmax at `1 / T` over the
//!     sampler's support (`top_k`, `top_p`, `min_p`, and `20.5 * T` window).
//! - `f32::NAN` marks a row whose log-probability was not recorded or whose
//!   token was picked after a request mask (penalties, `logit_bias`, or
//!   grammar). Because GDMTAPS1 has no per-row mask bit, masked rows must never
//!   be mixed with unmasked rows without a mark.
//! - Contrast with API `logprobs` (`crate::logprobs`): the HTTP/CLI API always
//!   reports the post-mask distribution the sampler drew from (after penalties,
//!   `logit_bias`, and grammar). Unmasked greedy and unmasked seeded requests
//!   agree bit-for-bit (`logprob as f32`) between GDMTAPS1 and API `logprobs`;
//!   masked requests keep their post-mask API `logprobs` and record `NaN` here.
//! - NemoChonk Synapse captures (`cli/options.rs::tapped_params`) record this
//!   same unmasked `row_logprobs` definition; NemoChonk Direct's capture writer
//!   currently passes `&[]` (`NaN`). `tools/draft_distill/data.py` preserves
//!   the `float32` column (including `NaN`) verbatim, and
//!   `tools/nic_insight/train_probes.py` skips `NaN` rows.

use crate::nic::options::{capture_file_name, TapKind};
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

pub const GDMTAPS_MAGIC: &[u8; 8] = b"GDMTAPS1";
pub const RECORD_KIND_STEP: u32 = 2;
pub const RECORD_KIND_END: u32 = 3;
pub const TAP_KIND_HIDDEN: u32 = 0;

const RECORD_KIND_REQUEST: u32 = 1;
const TAP_KIND_QUERY: u32 = 1;

/// Reserve the next capture file without truncating an earlier load's output, including when
/// separate Direct worker processes open in the same directory.
pub(crate) fn open_numbered(dir: &Path) -> io::Result<(PathBuf, File)> {
    for load in 0..u64::MAX {
        let path = dir.join(capture_file_name(load));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::other("capture file numbering exhausted"))
}

pub(crate) struct Geometry {
    pub(crate) hidden: u32,
    pub(crate) kv_heads: u32,
    pub(crate) query_heads_per_kv_head: u32,
    pub(crate) head_dim: u32,
    pub(crate) kv_elem_bytes: u32,
}

/// Metadata of a decode step. A caller supplies the committed row count when
/// encoding, which can be different from the number of candidate rows run.
#[derive(Clone, Debug)]
pub struct Step<'a> {
    pub path_code: u32,
    pub slot: u32,
    pub total_rows: u32,
    pub cursor: u64,
    pub toks_in: &'a [i32],
    pub toks_out: &'a [i32],
    /// Unmasked selected-token log-probability `ln p(tok_out)` per committed row
    /// (`T = 1` whole-row softmax for unmasked greedy; tempered, support-truncated
    /// sampler softmax for unmasked `T > 0`; `f32::NAN` when unavailable or when
    /// penalties, `logit_bias`, or a grammar mask modified the logits).
    pub top1: &'a [f32],
}

pub(crate) struct StepRecord(Vec<u8>);

impl StepRecord {
    pub(crate) fn new(meta: &Step<'_>, accepted: usize, capacity: usize) -> Self {
        let mut bytes = Vec::with_capacity(capacity);
        for word in [
            RECORD_KIND_STEP,
            meta.path_code,
            meta.slot,
            meta.total_rows,
            accepted as u32,
        ] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes.extend_from_slice(&meta.cursor.to_le_bytes());
        for row in 0..accepted {
            bytes.extend_from_slice(&meta.toks_in.get(row).copied().unwrap_or(-1).to_le_bytes());
            bytes.extend_from_slice(&meta.toks_out.get(row).copied().unwrap_or(-1).to_le_bytes());
            bytes.extend_from_slice(
                &meta
                    .top1
                    .get(row)
                    .copied()
                    .unwrap_or(f32::NAN)
                    .to_le_bytes(),
            );
        }
        Self(bytes)
    }

    /// Appends the next tensor in header order. An empty payload records a
    /// tensor unavailable on this step's path.
    pub(crate) fn tensor(&mut self, data: &[u8]) {
        self.0.extend_from_slice(&(data.len() as u32).to_le_bytes());
        self.0.extend_from_slice(data);
    }
}

pub(crate) struct Writer<W: Write>(Option<BufWriter<W>>);

impl<W: Write> Writer<W> {
    pub(crate) fn new<N: AsRef<str>>(
        output: W,
        shape: Geometry,
        tensors: impl ExactSizeIterator<Item = (N, TapKind, u32)>,
    ) -> io::Result<Self> {
        let mut writer = Self(Some(BufWriter::with_capacity(1 << 20, output)));
        let mut header = GDMTAPS_MAGIC.to_vec();
        for word in [
            shape.hidden,
            shape.kv_heads,
            shape.query_heads_per_kv_head,
            shape.head_dim,
            shape.kv_elem_bytes,
            tensors.len() as u32,
        ] {
            header.extend_from_slice(&word.to_le_bytes());
        }
        for (name, kind, unit) in tensors {
            let name = name.as_ref();
            let kind = match kind {
                TapKind::Hidden => TAP_KIND_HIDDEN,
                TapKind::Query => TAP_KIND_QUERY,
            };
            header.extend_from_slice(&(name.len() as u32).to_le_bytes());
            header.extend_from_slice(name.as_bytes());
            header.extend_from_slice(&kind.to_le_bytes());
            header.extend_from_slice(&unit.to_le_bytes());
        }
        writer.write_record(&header)?;
        Ok(writer)
    }

    pub(crate) fn begin_request(&mut self, prompt: &[i32]) -> io::Result<()> {
        let count = u32::try_from(prompt.len()).map_err(io::Error::other)?;
        let mut record = Vec::with_capacity(8 + std::mem::size_of_val(prompt));
        for word in [RECORD_KIND_REQUEST, count]
            .into_iter()
            .chain(prompt.iter().map(|&token| token as u32))
        {
            record.extend_from_slice(&word.to_le_bytes());
        }
        self.write_record(&record)
    }

    pub(crate) fn step(&mut self, record: StepRecord) -> io::Result<()> {
        self.write_record(&record.0)
    }

    /// Appends a request-end record (`RECORD_KIND_END` with 0 key dumps).
    pub(crate) fn end_request(&mut self) -> io::Result<()> {
        let mut record = [0u8; 8];
        record[..4].copy_from_slice(&RECORD_KIND_END.to_le_bytes());
        self.write_record(&record)
    }

    pub(super) fn write_record(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.with_file(|file| file.write_all(bytes))
    }

    pub(crate) fn flush(&mut self) -> io::Result<()> {
        self.with_file(Write::flush)
    }

    fn with_file(
        &mut self,
        write: impl FnOnce(&mut BufWriter<W>) -> io::Result<()>,
    ) -> io::Result<()> {
        let file = self.0.as_mut().ok_or_else(|| {
            io::Error::other("tap capture file is closed after an earlier write failure")
        })?;
        let result = write(file);
        if result.is_err() {
            // A partial record cannot be repaired by appending. Disarm BufWriter's drop flush too.
            let _ = self.0.take().map(BufWriter::into_parts);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_the_gdmtaps1_wire_format() -> io::Result<()> {
        let mut output = Vec::new();
        let mut writer = Writer::new(
            &mut output,
            Geometry {
                hidden: 2,
                kv_heads: 1,
                query_heads_per_kv_head: 1,
                head_dim: 2,
                kv_elem_bytes: 2,
            },
            [("L0_out", TapKind::Hidden, 0), ("L1_qb", TapKind::Query, 1)].into_iter(),
        )?;
        writer.begin_request(&[7, 8])?;
        let mut step = StepRecord::new(
            &Step {
                path_code: 1,
                slot: 1,
                total_rows: 4,
                cursor: 12,
                toks_in: &[8],
                toks_out: &[9, 10],
                top1: &[-0.5],
            },
            2,
            0,
        );
        step.tensor(&[0, 1, 2, 3, 4, 5, 6, 7]);
        step.tensor(&[]);
        writer.step(step)?;
        writer.end_request()?;
        writer.flush()?;
        drop(writer);

        let expected = b"GDMTAPS1\
            \x02\0\0\0\x01\0\0\0\x01\0\0\0\x02\0\0\0\x02\0\0\0\x02\0\0\0\
            \x06\0\0\0L0_out\0\0\0\0\0\0\0\0\
            \x05\0\0\0L1_qb\x01\0\0\0\x01\0\0\0\
            \x01\0\0\0\x02\0\0\0\x07\0\0\0\x08\0\0\0\
            \x02\0\0\0\x01\0\0\0\x01\0\0\0\x04\0\0\0\x02\0\0\0\x0c\0\0\0\0\0\0\0\
            \x08\0\0\0\x09\0\0\0\0\0\0\xbf\
            \xff\xff\xff\xff\x0a\0\0\0\0\0\xc0\x7f\
            \x08\0\0\0\0\x01\x02\x03\x04\x05\x06\x07\0\0\0\0\
            \x03\0\0\0\0\0\0\0";
        assert_eq!(output, expected);
        Ok(())
    }

    #[test]
    fn refuses_to_append_after_a_partial_write() -> io::Result<()> {
        struct FailsOnce<'a>(&'a mut Vec<u8>, Option<usize>);

        impl Write for FailsOnce<'_> {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                let count = match self.1 {
                    Some(0) => {
                        self.1 = None;
                        return Err(io::Error::other("injected write failure"));
                    }
                    Some(remaining) => {
                        let count = remaining.min(bytes.len());
                        self.1 = Some(remaining - count);
                        count
                    }
                    None => bytes.len(),
                };
                self.0.extend_from_slice(&bytes[..count]);
                Ok(count)
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        // A short record hits the failure during flush. A large one bypasses BufWriter.
        for prompt_len in [2, 1 << 18] {
            let mut output = Vec::new();
            let limit = 32 + 8 + 5; // Header, request prefix, and one and a quarter tokens.
            let mut writer = Writer::new(
                FailsOnce(&mut output, Some(limit)),
                Geometry {
                    hidden: 2,
                    kv_heads: 1,
                    query_heads_per_kv_head: 1,
                    head_dim: 2,
                    kv_elem_bytes: 2,
                },
                std::iter::empty::<(&str, TapKind, u32)>(),
            )?;
            let error = writer
                .begin_request(&vec![42; prompt_len])
                .and_then(|()| writer.flush());
            assert_eq!(error.unwrap_err().to_string(), "injected write failure");
            assert!(writer.begin_request(&[43]).is_err());
            assert!(writer.end_request().is_err());
            assert!(writer.flush().is_err());
            drop(writer);
            assert_eq!(output.len(), limit);
        }
        Ok(())
    }
}
