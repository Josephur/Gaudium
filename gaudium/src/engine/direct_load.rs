//! Loading helpers every Direct family uses: the verified H6 tables, the weights ([`packing`]:
//! read, packed and uploaded at the same time) and zeroing device state with eDMA copies of an
//! SRAM zero tile.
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

mod kn;
pub mod packing;
pub(crate) use kn::Bank;
pub(crate) use packing::{Card, Link, Pool, Source};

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

/// Most threads and most finished results of [`in_order`].
const AHEAD: usize = 8;

/// Hands `take` what `make` gives for each of `items`, in their order, on this thread. A few
/// threads make the next ones meanwhile. The first error ends it.
// TODO(rusty-bends-overhaul): `take` sees the results of the first items, each once and in order,
// and no more than AHEAD of them exist at a time.
pub(crate) fn in_order<T: Sync, R: Send, E: From<String> + Send>(
    items: &[T],
    make: impl Fn(&T) -> std::result::Result<R, E> + Sync,
    mut take: impl FnMut(&T, R) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    use std::sync::{mpsc, Mutex};
    let (made, results): (Vec<_>, Vec<_>) = items.iter().map(|_| mpsc::sync_channel(1)).unzip();
    // A thread takes a place before the next item, so the first item not made yet always has one.
    let (place, places) = mpsc::channel();
    (0..AHEAD).try_for_each(|_| place.send(())).map_err(|e| e.to_string())?;
    let next = Mutex::new((places, items.iter().zip(made)));
    std::thread::scope(|scope| {
        for _ in 0..AHEAD.min(items.len()) {
            scope.spawn(|| loop {
                let Ok(mut n) = next.lock() else { return };
                let (Ok(()), Some((item, made))) = (n.0.recv(), n.1.next()) else { return };
                drop(n);
                // (nobody waits for it after an error)
                let _ = made.send(make(item));
            });
        }
        // (moved in, so that an error ends the threads that wait for a place)
        let place = place;
        for (item, result) in items.iter().zip(results) {
            let result = result.recv().map_err(|_| E::from("a thread that makes weights ended".into()))??;
            take(item, result)?;
            let _ = place.send(());
        }
        Ok(())
    })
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

    #[test]
    fn results_come_in_order_and_an_error_ends_it() {
        let items: Vec<u64> = (0..100).collect();
        let mut got = vec![];
        let slow = |&n: &u64| {
            std::thread::sleep(std::time::Duration::from_micros(n * 37 % 211));
            if n == 90 { Err("no 90".to_string()) } else { Ok(n * n) }
        };
        let end = in_order(&items, slow, |&n, square| {
            assert_eq!(square, n * n);
            got.push(n);
            Ok(())
        });
        assert_eq!((end, &got[..]), (Err("no 90".into()), &items[..90]));
        let mut calls = 0;
        let refused = in_order(&items, slow, |_, _| {
            calls += 1;
            Err("stop".to_string())
        });
        assert_eq!((refused, calls), (Err("stop".into()), 1));
        assert_eq!(in_order(&[], slow, |_, _| Ok(())), Ok(()));
    }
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
