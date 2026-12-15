//! Synchronous, bounded file staging for the resident Direct target.
//! Cached bytes come from the existing mapping. A cold checkpoint may be
//! read in parallel into one reusable buffer, released after loading.
use super::Result;
use crate::synapse::upload::{cold_mapping, read_file_parallel, ChunkHeads, H2dStreamer};
use std::{fs::File, time::Instant};

const BLOCK: usize = 4096;
const PART: usize = 16 << 20;

#[derive(Default)]
pub(super) struct Reader {
    buf: Vec<u8>,
    pub read: u64,
    pub read_s: f64,
    pub upload_s: f64,
    pub failed: bool,
}

impl Reader {
    pub fn send(
        &mut self,
        bytes: &[u8],
        heads: Option<&mut ChunkHeads>,
        send: impl FnMut(u64, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let from = if self.failed {
            None
        } else {
            cold_mapping(bytes)
        };
        self.transfer(
            bytes,
            from.as_ref().map(|(f, offset)| (f, *offset)),
            heads,
            send,
        )
    }

    // TODO(rusty-bends-overhaul): direct reads stay inside the tensor.
    // Cover it once in increasing order. Never send a partial failed read.
    fn transfer(
        &mut self,
        bytes: &[u8],
        mut from: Option<(&File, u64)>,
        mut heads: Option<&mut ChunkHeads>,
        mut send: impl FnMut(u64, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let threads = H2dStreamer::default_threads();
        let mut at = 0;
        while at < bytes.len() {
            let mut len = PART.min(bytes.len() - at);
            let mut source = None;
            if let Some((file, base)) = from {
                let off = base
                    .checked_add(at as u64)
                    .ok_or("direct checkpoint offset overflow")?;
                let lead = (BLOCK - off as usize % BLOCK) % BLOCK;
                if lead != 0 {
                    len = len.min(lead);
                } else if len >= BLOCK {
                    len = len / BLOCK * BLOCK;
                    if self.buf.len() < PART + BLOCK - 1 {
                        self.buf.resize(PART + BLOCK - 1, 0)
                    }
                    let start = self.buf.as_ptr().align_offset(BLOCK);
                    let dst = &mut self.buf[start..start + len];
                    let begin = Instant::now();
                    if read_file_parallel(file, off, dst, threads) {
                        self.read += len as u64;
                        source = Some(&dst[..]);
                    } else {
                        self.failed = true;
                        from = None;
                    }
                    self.read_s += begin.elapsed().as_secs_f64();
                }
            }
            let piece = &bytes[at..at + len];
            let data = source.unwrap_or(piece);
            let begin = Instant::now();
            if let Some(tap) = heads.as_deref_mut() {
                tap.feed(piece.as_ptr(), data)
            }
            send(at as u64, data)?;
            self.upload_s += begin.elapsed().as_secs_f64();
            at += len;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    #[test]
    fn partial_pages_and_short_file_leave_the_same_byte_stream_and_key() {
        let dir = std::env::temp_dir().join(format!("gaudium-direct-read-{}", std::process::id()));
        let mut file = File::options()
            .create_new(true)
            .write(true)
            .read(true)
            .open(&dir)
            .unwrap();
        std::fs::remove_file(dir).unwrap();
        let bytes: Vec<u8> = (0..PART + 3 * BLOCK)
            .map(|i| ((i * 67 + i / 512) % 251) as u8)
            .collect();
        file.write_all(&bytes).unwrap();
        for (start, trim, short) in [(0, 0, false), (1760, 311, false), (1, 21, true)] {
            let input = &bytes[start..bytes.len() - trim];
            if short {
                file.set_len((PART + BLOCK + 3) as u64).unwrap()
            }
            let mut reader = Reader::default();
            let mut tap = ChunkHeads::new(input, 16384, 64);
            let mut cursor = 0;
            reader
                .transfer(
                    input,
                    Some((&file, start as u64)),
                    Some(&mut tap),
                    |at, b| {
                        assert_eq!(at as usize, cursor);
                        assert!(!b.is_empty() && b.len() <= PART);
                        assert_eq!(b, &input[cursor..cursor + b.len()]);
                        cursor += b.len();
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(cursor, input.len());
            assert_eq!(reader.failed, short);
            assert!(reader.read >= PART as u64);
            assert!(tap.complete() && tap.agrees_with(input, 17));
        }
    }
    #[test]
    fn stop_at_a_failed_upload() {
        let mut calls = 0;
        let mut reader = Reader::default();
        let bytes = vec![0; PART + 1];
        let result = reader.transfer(&bytes, None, None, |_, _| {
            calls += 1;
            Err("stop".into())
        });
        assert!(result.is_err());
        assert_eq!(calls, 1);
    }
}
