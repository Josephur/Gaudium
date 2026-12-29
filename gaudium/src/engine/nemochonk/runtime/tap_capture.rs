//! Hidden-state tap capture for NemoChonk (`GDMTAPS1` binary format).
//!
//! Records post-block BF16 hidden states (`L<block>_out`, shape `[rows, dim]`) at chosen
//! target blocks while Flash or Nano runs, enabling future training of a Flash DFlash2 or
//! DSpine drafter directly from live trajectories with zero overhead when disabled.
//!
//! Binary layout matches Gaudium's shared `--tap-capture` (`GDMTAPS1`)
//! header and step record format so existing offline training & probe tools read captured
//! streams without conversion. On a multi-card pipeline (`world_size > 1`), each stage writes
//! only the requested blocks owned by its `[block_start, block_end)` slice into
//! `<dir>/taps-s<rank>.bin`, avoiding any extra inter-card transfer.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use crate::engine::insight::tap_file::{open_numbered, Geometry, StepRecord, Writer};
use crate::nic::options::TapKind;

pub use crate::engine::insight::tap_file::{
    Step as TapStepMeta, GDMTAPS_MAGIC, RECORD_KIND_END, RECORD_KIND_STEP, TAP_KIND_HIDDEN,
};

/// User-facing tap capture configuration derived from `--tap-capture <dir>` and
/// `--tap-capture-tensors L<a>_out,L<b>_out,...`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TapCaptureConfig {
    pub dir: PathBuf,
    /// Sorted unique logical block indices whose post-block BF16 hidden states are recorded.
    pub block_indices: Vec<usize>,
    pub hidden_dim: u32,
    pub n_kv_heads: u32,
    pub gq: u32,
    pub head_dim: u32,
    pub kv_elem_bytes: u32,
}

impl TapCaptureConfig {
    /// Parses tensor names such as `["L2_out", "L14_out", "L50_out"]` into sorted unique block
    /// indices, validating each against `num_blocks`.
    pub fn parse_block_taps(names: &[String], num_blocks: usize) -> Result<Vec<usize>, String> {
        let mut out = Vec::with_capacity(names.len());
        for raw in names {
            let s = raw.trim();
            let idx_str = s
                .strip_prefix('L')
                .and_then(|r| r.strip_suffix("_out"))
                .ok_or_else(|| {
                    format!(
                        "NemoChonk tap capture expects tensor names 'L<block>_out', got '{raw}'"
                    )
                })?;
            let idx = idx_str
                .parse::<usize>()
                .map_err(|_| format!("invalid block index in tap tensor '{raw}'"))?;
            if idx >= num_blocks {
                return Err(format!(
                    "tap tensor '{raw}' block {idx} out of range (model has {num_blocks} blocks)"
                ));
            }
            out.push(idx);
        }
        out.sort_unstable();
        out.dedup();
        if out.is_empty() {
            return Err("tap capture requires at least one L<block>_out tensor".into());
        }
        Ok(out)
    }

    /// Returns the subset of captured blocks owned by stage `[block_start, block_end)`.
    pub fn local_blocks_for_stage(&self, block_start: usize, block_end: usize) -> Vec<usize> {
        self.block_indices
            .iter()
            .copied()
            .filter(|&b| b >= block_start && b < block_end)
            .collect()
    }

    /// Base file path for stage `rank` of `world_size` (`taps.bin` for single-card,
    /// `taps-s<rank>.bin` for multi-card stages so workers never contend on one file).
    pub fn stage_file_path(&self, rank: usize, world_size: usize) -> PathBuf {
        if world_size <= 1 {
            self.dir.join("taps.bin")
        } else {
            self.dir.join(format!("taps-s{rank}.bin"))
        }
    }
}

/// Streaming `GDMTAPS1` writer owned by one card stage when tap capture is enabled.
pub struct TapCaptureWriter {
    path: PathBuf,
    hidden_dim: usize,
    local_blocks: Vec<usize>,
    writer: Writer<File>,
    steps: u64,
}

impl TapCaptureWriter {
    /// Opens the next `taps.bin` or `taps-N.bin` (or `taps-s<rank>.bin` when `world_size > 1`) and writes the
    /// `GDMTAPS1` header for the requested blocks that reside in `[block_start, block_end)`.
    /// Returns `Ok(None)` when this stage owns none of the requested tap blocks.
    pub fn open_for_stage(
        cfg: &TapCaptureConfig,
        rank: usize,
        world_size: usize,
        block_start: usize,
        block_end: usize,
    ) -> Result<Option<Self>, String> {
        let local_blocks = cfg.local_blocks_for_stage(block_start, block_end);
        if local_blocks.is_empty() {
            return Ok(None);
        }
        fs::create_dir_all(&cfg.dir)
            .map_err(|e| format!("tap capture create {}: {e}", cfg.dir.display()))?;
        let (path, f) = if world_size <= 1 {
            open_numbered(&cfg.dir).map_err(|e| format!("tap capture create {}: {e}", cfg.dir.display()))?
        } else {
            let path = cfg.stage_file_path(rank, world_size);
            let f = File::create(&path).map_err(|e| format!("tap capture create {}: {e}", path.display()))?;
            (path, f)
        };
        let geometry = Geometry {
            hidden: cfg.hidden_dim,
            kv_heads: cfg.n_kv_heads,
            query_heads_per_kv_head: cfg.gq,
            head_dim: cfg.head_dim,
            kv_elem_bytes: cfg.kv_elem_bytes,
        };
        let tensors = local_blocks.iter().map(|&block| {
            (format!("L{block}_out"), TapKind::Hidden, block as u32)
        });
        let writer = Writer::new(f, geometry, tensors)
            .map_err(|e| format!("tap capture header {}: {e}", path.display()))?;

        Ok(Some(Self {
            path,
            hidden_dim: cfg.hidden_dim as usize,
            local_blocks,
            writer,
            steps: 0,
        }))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn local_blocks(&self) -> &[usize] {
        &self.local_blocks
    }

    pub(crate) fn begin_request(&mut self, prompt: &[i32]) -> Result<(), String> {
        self.writer.begin_request(prompt).map_err(|e| e.to_string())
    }

    pub fn steps_recorded(&self) -> u64 {
        self.steps
    }

    /// Appends one step's accepted BF16 hidden-state rows for every local captured block.
    /// Each slice in `bf16_by_block` must have length `n_acc * hidden_dim * 2` bytes.
    // TODO(rusty-bends-overhaul): every recorded step validates exact byte length `n_acc * hidden_dim * 2`
    // before writing, keeping the GDMTAPS1 framing strictly parseable.
    pub fn record_step(
        &mut self,
        meta: &TapStepMeta<'_>,
        bf16_by_block: &BTreeMap<usize, &[u8]>,
    ) -> Result<(), String> {
        let n_acc = meta.toks_in.len();
        let expected_bytes = n_acc
            .checked_mul(self.hidden_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or("tap capture row byte size overflow")?;

        let mut record = StepRecord::new(
            meta,
            n_acc,
            64 + n_acc * 12 + self.local_blocks.len() * (4 + expected_bytes),
        );
        for &blk in &self.local_blocks {
            let bytes = match bf16_by_block.get(&blk) {
                Some(bytes) if bytes.len() != expected_bytes => {
                    return Err(format!(
                        "tap capture block L{blk}_out byte length {} != expected {} ({n_acc} rows x {} dim BF16)",
                        bytes.len(),
                        expected_bytes,
                        self.hidden_dim
                    ));
                }
                Some(&bytes) => bytes,
                None => &[],
            };
            record.tensor(bytes);
        }
        self.writer
            .step(record)
            .map_err(|e| format!("tap capture write {}: {e}", self.path.display()))?;
        self.steps += 1;
        Ok(())
    }

    /// Appends a request-end record (tag 3 with 0 key dumps) so readers can distinguish a
    /// completed capture from one cut between records.
    pub fn end_request(&mut self) -> Result<(), String> {
        self.writer
            .end_request()
            .map_err(|e| format!("tap capture end {}: {e}", self.path.display()))
    }

    pub fn flush(&mut self) -> Result<(), String> {
        self.writer
            .flush()
            .map_err(|e| format!("tap capture flush {}: {e}", self.path.display()))
    }

    #[cfg(test)]
    pub(crate) fn open_with_file_for_test(path: PathBuf, file: fs::File) -> Result<Self, String> {
        let writer = Writer::new(
            file,
            Geometry {
                hidden: 8,
                kv_heads: 1,
                query_heads_per_kv_head: 32,
                head_dim: 256,
                kv_elem_bytes: 2,
            },
            std::iter::empty::<(&str, TapKind, u32)>(),
        )
        .map_err(|e| e.to_string())?;
        Ok(Self {
            path,
            writer,
            local_blocks: Vec::new(),
            hidden_dim: 8,
            steps: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gdmtaps1_round_trip_and_multicard_stage_filtering() {
        let dir = std::env::temp_dir().join(format!(
            "gaudium-nc-taps-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);

        let blocks = TapCaptureConfig::parse_block_taps(
            &["L50_out".into(), "L2_out".into(), "L14_out".into(), "L14_out".into()],
            52,
        )
        .unwrap();
        assert_eq!(blocks, vec![2, 14, 50]);
        assert!(TapCaptureConfig::parse_block_taps(&["L52_out".into()], 52).is_err());
        assert!(TapCaptureConfig::parse_block_taps(&["bad".into()], 52).is_err());

        let cfg = TapCaptureConfig {
            dir: dir.clone(),
            block_indices: blocks,
            hidden_dim: 8,
            n_kv_heads: 1,
            gq: 32,
            head_dim: 256,
            kv_elem_bytes: 2,
        };

        // 4-card Flash stage split: 0..13, 13..26, 26..40, 40..52.
        // Stage 2 (26..40) owns none of [2, 14, 50] -> opens no file!
        assert!(TapCaptureWriter::open_for_stage(&cfg, 2, 4, 26, 40).unwrap().is_none());

        let mut w0 = TapCaptureWriter::open_for_stage(&cfg, 0, 4, 0, 13).unwrap().unwrap();
        assert_eq!(w0.local_blocks(), &[2]);
        w0.begin_request(&[40, 41]).unwrap();
        let row_bytes: Vec<u8> = (0u8..32).collect(); // 2 rows * 8 dim * 2 B
        let mut map = BTreeMap::new();
        map.insert(2usize, row_bytes.as_slice());
        w0.record_step(
            &TapStepMeta {
                path_code: 1,
                slot: 0,
                total_rows: 2,
                cursor: 128,
                toks_in: &[42, 43],
                toks_out: &[43, 44],
                top1: &[0.9, 0.8],
            },
            &map,
        )
        .unwrap();
        w0.end_request().unwrap();
        w0.flush().unwrap();
        assert_eq!(w0.steps_recorded(), 1);

        let raw = fs::read(w0.path()).unwrap();
        assert_eq!(&raw[0..8], GDMTAPS_MAGIC);
        let hidden = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        let n_taps = u32::from_le_bytes(raw[28..32].try_into().unwrap());
        assert_eq!((hidden, n_taps), (8, 1));
        let request = 32 + 12 + "L2_out".len();
        assert_eq!(&raw[request..request + 16], b"\x01\0\0\0\x02\0\0\0\x28\0\0\0\x29\0\0\0");
        assert!(raw.windows(row_bytes.len()).any(|w| w == row_bytes.as_slice()));
        assert_eq!(&raw[raw.len() - 8..], &[RECORD_KIND_END.to_le_bytes(), 0u32.to_le_bytes()].concat());

        let mut first = TapCaptureWriter::open_for_stage(&cfg, 0, 1, 0, 52).unwrap().unwrap();
        first.begin_request(&[42]).unwrap();
        first.flush().unwrap();
        let saved = fs::read(first.path()).unwrap();
        let mut next = TapCaptureWriter::open_for_stage(&cfg, 0, 1, 0, 52).unwrap().unwrap();
        next.flush().unwrap();
        assert_eq!(first.path(), dir.join("taps.bin"));
        assert_eq!(next.path(), dir.join("taps-2.bin"));
        assert_eq!(fs::read(first.path()).unwrap(), saved);

        let _ = fs::remove_dir_all(&dir);
    }
}
