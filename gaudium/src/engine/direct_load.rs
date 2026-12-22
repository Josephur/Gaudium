//! Loading helpers every Direct family uses: the verified H6 tables, weight uploads that stream
//! from a mapped checkpoint, and zeroing device state with eDMA copies of an SRAM zero tile.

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
    for (i, chunk) in src.chunks(UPLOAD_CHUNK).enumerate() {
        session.upload_range(hbm, start_off + (i * UPLOAD_CHUNK) as u64, chunk)?;
    }
    Ok(())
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
