//! Copies the next piece of a kept prompt ahead of the transfer to the card.
//!
//! Copy the next frame while the pump and worker transfer the current one.
//! These mappings are locked in the server. The worker's session owns the
//! separate registered DMA buffers and drains its upload before acknowledging.
use super::PREFIX_CHUNK;
use crate::engine::multi_card::worker::PrefixBytes;
use crate::hostmem::{Admitted, AnonMap};
use std::io::Read;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc,
};

pub(super) fn pin(map: &AnonMap) -> bool {
    unsafe extern "C" {
        fn mlock(addr: *const std::ffi::c_void, len: usize) -> std::ffi::c_int;
    }
    // SAFETY: this entire private mapping is live. Unmapping releases its lock.
    unsafe { mlock(map.as_ptr().cast(), map.len()) == 0 }
}

fn locked(leave: &mut Admitted) -> Option<AnonMap> {
    let map = AnonMap::stored(PREFIX_CHUNK as u64, leave).ok()?;
    // (tests share one small limit of locked memory, so there the copy runs without the lock)
    (pin(&map) || cfg!(test)).then_some(map)
}

fn pair(leave: &mut Admitted) -> Option<[AnonMap; 2]> {
    Some([locked(leave)?, locked(leave)?])
}

// TODO(rusty-bends-overhaul): frames cover each stage in order without crossing its boundary.
fn frames(sizes: &[u64]) -> impl Iterator<Item = (usize, u64, u64, usize)> + '_ {
    sizes.iter().copied().enumerate().flat_map(|(rank, size)| {
        (0..size).step_by(PREFIX_CHUNK).map(move |offset| {
            (
                rank,
                offset,
                size,
                (size - offset).min(PREFIX_CHUNK as u64) as usize,
            )
        })
    })
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Transfer {
    Serial,
    Prefetched,
    Cancelled,
    Damaged,
}

pub(super) fn stream(
    mut reader: impl Read + Send,
    sizes: &[u64],
    cancel: &AtomicBool,
    leave: &mut Admitted,
    mut write: impl FnMut(usize, u64, u64, PrefixBytes) -> Result<(), String>,
) -> Result<Transfer, String> {
    if sizes.iter().sum::<u64>() > PREFIX_CHUNK as u64 && !cancel.load(Ordering::Relaxed) {
        if let Some(maps) = pair(leave) {
            return pipeline(&mut reader, sizes, cancel, maps, write);
        }
    }
    serial(&mut reader, sizes, cancel, &mut write)
}

fn serial(
    reader: &mut impl Read,
    sizes: &[u64],
    cancel: &AtomicBool,
    write: &mut impl FnMut(usize, u64, u64, PrefixBytes) -> Result<(), String>,
) -> Result<Transfer, String> {
    for (rank, offset, size, n) in frames(sizes) {
        if cancel.load(Ordering::Relaxed) {
            return Ok(Transfer::Cancelled);
        }
        let mut frame = vec![0; n];
        if let Err(e) = reader.read_exact(&mut frame) {
            crate::log_behind!("[gaudium] prompt frame unavailable: {e}");
            return Ok(Transfer::Damaged);
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(Transfer::Cancelled);
        }
        write(rank, offset, size, frame.into())?;
    }
    Ok(Transfer::Serial)
}

struct Recycle(mpsc::Sender<Option<AnonMap>>);

impl Drop for Recycle {
    fn drop(&mut self) {
        // A timed-out pump may still hold a window. Wake a producer waiting
        // for it even on an early return or unwind.
        let _ = self.0.send(None);
    }
}

// TODO(rusty-bends-overhaul): at most two admitted frames exist, and the cache borrow outlives the copy thread.
fn pipeline(
    reader: &mut (impl Read + Send),
    sizes: &[u64],
    cancel: &AtomicBool,
    maps: [AnonMap; 2],
    mut write: impl FnMut(usize, u64, u64, PrefixBytes) -> Result<(), String>,
) -> Result<Transfer, String> {
    let attempt = crate::threads::scope_result(|scope| -> Result<Option<Transfer>, String> {
        let (free, empty) = mpsc::channel();
        let recycle = Recycle(free);
        for map in maps {
            recycle.0.send(Some(map)).unwrap();
        }
        let (filled, ready) = mpsc::sync_channel(1);
        let input = &mut *reader;
        let builder = std::thread::Builder::new().name("prefix-copy".into()).stack_size(256 << 10);
        let producer = crate::threads::spawn_scoped_on(builder, scope, move || {
                for (rank, offset, size, len) in frames(sizes) {
                    let Ok(Some(mut map)) = crate::threads::recv(&empty) else {
                        return;
                    };
                    if cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    if let Err(e) = input.read_exact(&mut map.as_mut_slice()[..len]) {
                        crate::log_behind!("[gaudium] prompt frame unavailable: {e}");
                        return;
                    }
                    if filled.send((rank, offset, size, len, map)).is_err() {
                        return;
                    }
                }
            });
        if producer.is_err() {
            return Ok(None);
        }
        let mut sent = 0u64;
        while let Ok((rank, offset, size, len, map)) = crate::threads::recv(&ready) {
            if cancel.load(Ordering::Relaxed) {
                return Ok(Some(Transfer::Cancelled));
            }
            write(
                rank,
                offset,
                size,
                PrefixBytes::staged(map, len, recycle.0.clone()),
            )?;
            sent += len as u64;
        }
        Ok(Some(if sent == sizes.iter().sum::<u64>() {
            Transfer::Prefetched
        } else if cancel.load(Ordering::Relaxed) {
            Transfer::Cancelled
        } else {
            Transfer::Damaged
        }))
    })?;
    match attempt {
        Some(result) => Ok(result),
        None => serial(reader, sizes, cancel, &mut write),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Exercise the pipeline even where the test runner denies mlock.
    fn maps() -> [AnonMap; 2] {
        let mut leave = Admitted::ask(2 * PREFIX_CHUNK as u64, u64::MAX).unwrap();
        let maps =
            std::array::from_fn(|_| AnonMap::stored(PREFIX_CHUNK as u64, &mut leave).unwrap());
        assert_eq!(leave.left(), 0);
        maps
    }

    #[test]
    fn two_windows_preserve_rank_offsets_and_recycle_after_last_reader() {
        let n = PREFIX_CHUNK;
        let mut body = vec![1; 2 * n + 23];
        body[n..].fill(2);
        body[n + 7..].fill(3);
        body[2 * n + 7..].fill(4);
        let sizes = [(n + 7) as u64, (n + 16) as u64];
        let mut held = None;
        let mut addr = Vec::new();
        let mut sent = 0;
        let ok = pipeline(
            &mut body.as_slice(),
            &sizes,
            &AtomicBool::new(false),
            maps(),
            |rank, off, total, bytes| {
                let i = addr.len();
                assert_eq!(rank, i / 2);
                assert_eq!(total, sizes[rank]);
                assert_eq!(off, ((i % 2) * n) as u64);
                assert_eq!(bytes.len(), [n, 7, n, 16][i]);
                assert_eq!(&*bytes, &body[sent..sent + bytes.len()]);
                sent += bytes.len();
                addr.push(bytes.as_ptr() as usize);
                if i == 0 {
                    held = Some(bytes.clone());
                } else if i == 1 {
                    assert_eq!(&*held.take().unwrap(), &body[..n]);
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(ok, Transfer::Prefetched);
        assert_eq!(sent, body.len());
        assert_ne!(addr[0], addr[1]);
        assert_eq!(&addr[..2], &addr[2..]);
    }

    #[test]
    fn cancel_and_failure_join_the_producer_with_a_window_still_held() {
        let body = [17; 32];
        for error in [false, true] {
            let cancel = AtomicBool::new(false);
            let mut held = None;
            let result = pipeline(
                &mut body.as_slice(),
                &[1; 32],
                &cancel,
                maps(),
                |rank, _, _, bytes| {
                    assert_eq!(rank, 0);
                    held = Some(bytes);
                    if error {
                        return Err("stage failed".into());
                    }
                    cancel.store(true, Ordering::Relaxed);
                    Ok(())
                },
            );
            assert_eq!(
                result,
                if error {
                    Err("stage failed".into())
                } else {
                    Ok(Transfer::Cancelled)
                }
            );
            assert_eq!(&*held.unwrap(), &[17]);
        }
    }

    #[test]
    fn short_stream_never_submits_the_partial_frame() {
        let mut bytes = &[1, 2, 3, 4, 5][..];
        let mut sent = Vec::new();
        let result = pipeline(
            &mut bytes,
            &[2, 2, 2],
            &AtomicBool::new(false),
            maps(),
            |rank, offset, _, frame| {
                assert_eq!(rank, sent.len() / 2);
                assert_eq!(offset, 0);
                sent.extend_from_slice(&frame);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(result, Transfer::Damaged);
        assert_eq!(sent, [1, 2, 3, 4]);
    }

    #[test]
    fn admitted_large_restore_round_trips_the_worker_wire() {
        use crate::engine::multi_card::worker::{
            read_cmd, write_cmd, PrefixOp, PrefixPart, WorkerCmd,
        };

        let mut body = vec![23; PREFIX_CHUNK + 87];
        body[PREFIX_CHUNK..].fill(11);
        let sizes = [PREFIX_CHUNK as u64 + 15, 72];
        let mut leave = Admitted::ask(super::super::STAGING, u64::MAX).unwrap();
        let mut cursor = 0;
        let mut seq = 0;
        let ok = stream(
            body.as_slice(),
            &sizes,
            &AtomicBool::new(false),
            &mut leave,
            |rank, offset, total, bytes| {
                seq += 1;
                let cmd = WorkerCmd::Prefix {
                    step_seq: seq,
                    epoch: 7,
                    part: PrefixPart {
                        lane: 3,
                        pos: 131072,
                        valid: 131071,
                        op: PrefixOp::Write {
                            offset,
                            total,
                            bytes,
                        },
                    },
                };
                let mut frame = Vec::new();
                write_cmd(&mut frame, &cmd.clone()).unwrap();
                let received = read_cmd(&mut &frame[..]).unwrap();
                assert_eq!(cmd, received);
                let WorkerCmd::Prefix {
                    part:
                        PrefixPart {
                            op: PrefixOp::Write { bytes, .. },
                            ..
                        },
                    ..
                } = received
                else {
                    unreachable!()
                };
                let bytes = bytes.into_received().unwrap();
                assert_eq!(sizes[rank], total);
                assert_eq!(bytes, body[cursor..cursor + bytes.len()]);
                cursor += bytes.len();
                Ok(())
            },
        )
        .unwrap();
        assert_ne!(ok, Transfer::Cancelled);
        assert_eq!((seq, cursor), (3, body.len()));
    }

    #[test]
    fn serial_fallback_keeps_rank_boundaries_and_checks_cancellation() {
        let mut leave = Admitted::ask(0, 0).unwrap();
        let body = vec![5; PREFIX_CHUNK + 1];
        let cancel = AtomicBool::new(false);
        let mut count = 0;
        let complete = stream(
            body.as_slice(),
            &[1, PREFIX_CHUNK as u64],
            &cancel,
            &mut leave,
            |rank, offset, size, b| {
                assert_eq!((rank, offset, size), (0, 0, 1));
                assert_eq!(b.into_received().unwrap(), [5]);
                count += 1;
                cancel.store(true, Ordering::Relaxed);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(complete, Transfer::Cancelled);
        assert_eq!(count, 1);
    }
}
