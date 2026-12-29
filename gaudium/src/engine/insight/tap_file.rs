//! GDMTAPS1 framing shared by the capture paths. Callers choose which rows to
//! read and how to lay out each tensor before passing the bytes here.

use crate::nic::options::TapKind;
use std::io::{self, BufWriter, Write};

pub const GDMTAPS_MAGIC: &[u8; 8] = b"GDMTAPS1";
pub const RECORD_KIND_STEP: u32 = 2;
pub const TAP_KIND_HIDDEN: u32 = 0;

const RECORD_KIND_REQUEST: u32 = 1;
const RECORD_KIND_KEYS: u32 = 3;
const TAP_KIND_QUERY: u32 = 1;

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

pub(crate) struct KeysRecord(Vec<u8>);

impl KeysRecord {
    pub(crate) fn new(units: usize) -> Self {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&RECORD_KIND_KEYS.to_le_bytes());
        bytes.extend_from_slice(&(units as u32).to_le_bytes());
        Self(bytes)
    }

    /// The keys of one unit, in position, KV head, channel order.
    pub(crate) fn unit(&mut self, unit: u32, positions: u32, elem_bytes: u32, data: &[u8]) {
        for word in [unit, positions, elem_bytes] {
            self.0.extend_from_slice(&word.to_le_bytes());
        }
        self.0.extend_from_slice(data);
    }
}

pub(crate) struct Writer<W: Write>(BufWriter<W>);

impl<W: Write> Writer<W> {
    pub(crate) fn new<N: AsRef<str>>(
        output: W,
        shape: Geometry,
        tensors: impl ExactSizeIterator<Item = (N, TapKind, u32)>,
    ) -> io::Result<Self> {
        let mut file = BufWriter::with_capacity(1 << 20, output);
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
        file.write_all(&header)?;
        Ok(Self(file))
    }

    pub(crate) fn begin_request(&mut self, prompt: &[i32]) -> io::Result<()> {
        let count = u32::try_from(prompt.len()).map_err(io::Error::other)?;
        for word in [RECORD_KIND_REQUEST, count]
            .into_iter()
            .chain(prompt.iter().map(|&token| token as u32))
        {
            self.0.write_all(&word.to_le_bytes())?;
        }
        Ok(())
    }

    pub(crate) fn step(&mut self, record: StepRecord) -> io::Result<()> {
        self.0.write_all(&record.0)
    }

    pub(crate) fn keys(&mut self, record: KeysRecord) -> io::Result<()> {
        self.0.write_all(&record.0)?;
        self.flush()
    }

    pub(crate) fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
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
        let mut keys = KeysRecord::new(1);
        keys.unit(1, 2, 2, &[1, 2, 3, 4, 5, 6, 7, 8]);
        writer.keys(keys)?;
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
            \x03\0\0\0\x01\0\0\0\x01\0\0\0\x02\0\0\0\x02\0\0\0\
            \x01\x02\x03\x04\x05\x06\x07\x08";
        assert_eq!(output, expected);
        Ok(())
    }
}
