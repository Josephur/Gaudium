//! Loading helpers every Direct family uses: the verified H6 tables, weight uploads that stream
//! from a mapped checkpoint, and zeroing device state with eDMA copies of an SRAM zero tile.
//!
//! A load ends when the process is asked to stop. Every transfer and program here has completed
//! when its call returns, so between two of them nothing is in flight: [`check_stop`] is asked
//! there, and the error it returns takes the loader's ordinary way out, which closes the device.

use g2cf_exec::{
    arena::Span,
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{DagSession, ResidentBuffer},
    tpc::{Coefficients, Element, H6_VERSION},
};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Bytes of one host-to-device upload.
pub(crate) const UPLOAD_CHUNK: usize = 16 << 20;

/// Why a load ended early.
pub(crate) const STOPPED: &str = "stop requested while the model was loading";

/// An error once SIGINT or SIGTERM asked this process to stop. A loader asks before each upload,
/// each weight it converts and each program it prepares, so none of them starts afterwards.
// TODO(rusty-bends-overhaul): a load starts no device work after it saw a stop request.
pub(crate) fn check_stop() -> std::result::Result<(), String> {
    stop_error(crate::signals::term_requested())
}

fn stop_error(asked: bool) -> std::result::Result<(), String> {
    if asked { Err(STOPPED.into()) } else { Ok(()) }
}

/// `bytes` in order, in pieces of at most [`UPLOAD_CHUNK`], each with its offset. `check` is asked
/// before every piece, and its error ends the walk.
// TODO(rusty-bends-overhaul): the pieces cover `bytes` once, in order, up to the first refusal.
fn in_pieces(
    bytes: &[u8],
    check: impl Fn() -> std::result::Result<(), String>,
    mut send: impl FnMut(u64, &[u8]) -> Result<()>,
) -> Result<()> {
    for (i, piece) in bytes.chunks(UPLOAD_CHUNK).enumerate() {
        check()?;
        send((i * UPLOAD_CHUNK) as u64, piece)?;
    }
    Ok(())
}

/// Upload `bytes` to `buffer` at byte `at`. A stop request ends it between two pieces.
pub(crate) fn upload(session: &mut DagSession, buffer: ResidentBuffer, at: u64, bytes: &[u8]) -> Result<()> {
    in_pieces(bytes, check_stop, |offset, piece| Ok(session.upload_range(buffer, at + offset, piece)?))
}

/// The H6 tables at `path`, verified against the version this SDK runs.
pub(crate) fn load_h6(path: &Path) -> Result<Vec<u8>> {
    let bytes = std::fs::read(path).map_err(|e| format!("read H6 {}: {e}", path.display()))?;
    let _ = Coefficients::verify(H6_VERSION, &bytes)
        .map_err(|e| format!("verify H6 {}: {e}", path.display()))?;
    Ok(bytes)
}

/// Upload `src` to `dst`, a span of `hbm` (whose arena starts at `base`), streaming from the
/// checkpoint file when `src` is a cold mapping of one.
pub(crate) fn upload_chunked(
    session: &mut DagSession,
    hbm: ResidentBuffer,
    base: u64,
    dst: Span,
    src: &[u8],
) -> Result<()> {
    if src.len() as u64 != dst.bytes() {
        return Err(format!(
            "upload size mismatch: src {} bytes != dst {} bytes",
            src.len(),
            dst.bytes()
        )
        .into());
    }
    let start_off = dst.address() - base;
    let from = crate::synapse::upload::cold_mapping(src);
    if let Some((file, file_base)) = from.as_ref() {
        let threads = crate::synapse::upload::H2dStreamer::default_threads();
        let mut buf = vec![0u8; UPLOAD_CHUNK + 4095];
        let start = buf.as_ptr().align_offset(4096);
        let mut at = 0usize;
        while at < src.len() {
            check_stop()?;
            let mut len = UPLOAD_CHUNK.min(src.len() - at);
            let off = file_base + at as u64;
            let lead = (4096 - (off as usize % 4096)) % 4096;
            if lead != 0 {
                len = len.min(lead);
                session.upload_range(hbm, start_off + at as u64, &src[at..at + len])?;
            } else if len >= 4096 {
                len = (len / 4096) * 4096;
                let slice = &mut buf[start..start + len];
                if crate::synapse::upload::read_file_parallel(file, off, slice, threads) {
                    session.upload_range(hbm, start_off + at as u64, slice)?;
                } else {
                    session.upload_range(hbm, start_off + at as u64, &src[at..at + len])?;
                }
            } else {
                session.upload_range(hbm, start_off + at as u64, &src[at..at + len])?;
            }
            at += len;
        }
        return Ok(());
    }
    upload(session, hbm, start_off, src)
}

/// SRAM bytes [`zero_spans`] uses for its zero tile.
pub(crate) const ZERO_TILE: u64 = 8 << 20;

/// Zero `spans` with stock eDMA copies of a zero tile written at the start of `sram`
/// (which must hold [`ZERO_TILE`] bytes; they are free again afterwards).
pub(crate) fn zero_spans(
    session: &mut DagSession,
    sram: ResidentBuffer,
    spans: impl IntoIterator<Item = Span>,
) -> Result<()> {
    const TILE: u64 = ZERO_TILE;
    let zero_tile = sram.span().subspan(0, TILE)?;
    session.upload_range(sram, 0, &vec![0u8; TILE as usize])?;
    let mut pending: Vec<Node> = Vec::with_capacity(64);
    let flush = |session: &mut DagSession, nodes: &mut Vec<Node>| -> Result<()> {
        if nodes.is_empty() {
            return Ok(());
        }
        check_stop()?;
        let batch = std::mem::take(nodes);
        let dag = session.prepare(|_| Ok(batch))?;
        session.run_sequence(&[&dag])?;
        session.release(dag)?;
        Ok(())
    };
    for span in spans {
        let mut off = 0u64;
        while off < span.bytes() {
            let len = TILE.min(span.bytes() - off);
            let dst = span.subspan(off, len)?;
            let src = zero_tile.subspan(0, len)?;
            let tx = EdmaTransfer::linear(src, dst, u32::try_from(len)?, Element::Bf16)?;
            pending.push(Node { op: Operation::Edma(tx), after: vec![] });
            if pending.len() >= 64 {
                flush(session, &mut pending)?;
            }
            off += len;
        }
    }
    flush(session, &mut pending)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn an_upload_covers_its_bytes_once_and_in_order() {
        let bytes: Vec<u8> = (0..2 * UPLOAD_CHUNK + 5).map(|i| (i >> 16) as u8 ^ i as u8).collect();
        let mut seen = Vec::new();
        in_pieces(&bytes, || Ok(()), |at, piece| {
            assert_eq!(at, seen.len() as u64);
            assert!(!piece.is_empty() && piece.len() <= UPLOAD_CHUNK);
            seen.extend_from_slice(piece);
            Ok(())
        })
        .unwrap();
        assert!(seen == bytes);
        in_pieces(&[], || Err("asked for nothing".into()), |_, _| panic!("no piece")).unwrap();
    }

    #[test]
    fn a_stop_request_ends_an_upload_before_the_next_piece() {
        let bytes = vec![1u8; 4 * UPLOAD_CHUNK];
        let (asked, sent) = (Cell::new(false), Cell::new(0));
        let out = in_pieces(&bytes, || stop_error(asked.get()), |_, _| {
            sent.set(sent.get() + 1);
            // The request arrives while a piece is on its way: that piece completes.
            asked.set(sent.get() == 2);
            Ok(())
        });
        assert_eq!(out.unwrap_err().to_string(), STOPPED);
        assert_eq!(sent.get(), 2);
        // One that came first lets nothing start.
        let none = in_pieces(&bytes, || stop_error(true), |_, _| panic!("started after the request"));
        assert_eq!(none.unwrap_err().to_string(), STOPPED);
    }
}
