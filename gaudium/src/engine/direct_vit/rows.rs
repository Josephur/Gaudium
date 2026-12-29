//! The host's work on rows beside the encoder, on several threads.
use super::load;
use crate::fp8::bf16_to_f32;
use crate::threads::{self, Parked};
use crate::vision::host_vit::host_vision_threads;
use std::ops::Range;

/// Threads for a pass over rows; more gain nothing on loops this short.
const THREADS: usize = 16;

/// Calls `job(i, row i)` for every `per` elements of `out`.
// TODO(rusty-bends-overhaul): every row of `out` goes to one call, with its own index.
pub(crate) fn par_rows<T: Send>(out: &mut [T], per: usize, job: impl Fn(usize, &mut [T]) + Sync) -> Result<(), Parked> {
    par_rows_with_threads(out, per, host_vision_threads().min(THREADS), job)
}

/// Calls `job(i, row i)` for every `per` elements of `out`, strictly bounded to at most
/// `threads.clamp(1, THREADS)` simultaneous threads (`threads == 1` executes inline with zero
/// spawned OS threads).
// TODO(rusty-bends-overhaul): every row of `out` goes to one call with its own index, using at
// most `threads.clamp(1, THREADS)` concurrent workers and zero spawned threads when `threads <= 1`.
pub(crate) fn par_rows_with_threads<T: Send>(
    out: &mut [T],
    per: usize,
    threads: usize,
    job: impl Fn(usize, &mut [T]) + Sync,
) -> Result<(), Parked> {
    if out.is_empty() || per == 0 {
        return Ok(());
    }
    let rows = out.len().div_ceil(per);
    let workers = threads.clamp(1, THREADS);
    let run = |first: usize, part: &mut [T]| {
        part.chunks_mut(per)
            .enumerate()
            .for_each(|(i, row)| job(first + i, row))
    };
    if workers == 1 || rows <= 1 {
        run(0, out);
        return Ok(());
    }
    let part = rows.div_ceil(workers).max(1);
    let mut parts = out.chunks_mut(part * per).enumerate();
    let mine = parts.next();
    threads::scope(|s| {
        for (i, rows) in parts {
            s.spawn(move || run(i * part, rows));
        }
        if let Some((_, rows)) = mine {
            run(0, rows);
        }
    })
}

/// BF16 rows of `per` values as F32.
pub(crate) fn wide(v: &[u16], per: usize) -> Result<Vec<f32>, Parked> {
    let mut out = vec![0f32; v.len()];
    par_rows(&mut out, per, |i, to| to.iter_mut().zip(&v[i * per..]).for_each(|(to, &v)| *to = bf16_to_f32(v)))?;
    Ok(out)
}

/// Rows of `width` values as the card reads them ([`load::lanes`]).
pub(super) fn to_lanes(rows: &[f32], width: usize) -> Result<Vec<u8>, Parked> {
    let mut out = vec![0u8; rows.len() * 4];
    par_rows(&mut out, width * 4, |i, to| load::lanes(&rows[i * width..][..width], to))?;
    Ok(out)
}

/// F32 rows of `width` values as the card wrote them, in channel order and BF16.
pub(super) fn from_lanes(raw: &[u16], width: usize) -> Result<Vec<u16>, Parked> {
    let mut out = vec![0u16; raw.len() / 2];
    par_rows(&mut out, width, |i, to| {
        let row: Vec<f32> = raw[2 * i * width..][..2 * width].as_chunks::<2>().0.iter().map(|&[lo, hi]| f32::from_bits(u32::from(hi) << 16 | u32::from(lo))).collect();
        load::channels(&row).zip(to).for_each(|(v, to)| *to = v);
    })?;
    Ok(out)
}

/// The bytes of the values of `parts`, one part after another.
pub(super) fn bytes(parts: &[Vec<u16>]) -> Vec<u8> {
    let mut out = vec![0u8; 2 * parts.iter().map(Vec::len).sum::<usize>()];
    let mut to = out.as_chunks_mut::<2>().0.iter_mut();
    for part in parts {
        to.by_ref().zip(part).for_each(|(to, v)| *to = v.to_le_bytes());
    }
    out
}

/// The values of a buffer that lie in some ranges of it, taken as the buffer arrives in pieces.
pub(super) struct Picked<'p, T> {
    parts: &'p [Range<usize>],
    out: Vec<Vec<T>>,
    at: usize,
}

impl<'p, T> Picked<'p, T> {
    pub(super) fn new(parts: &'p [Range<usize>]) -> Self {
        Self { parts, out: parts.iter().map(|p| Vec::with_capacity(p.len())).collect(), at: 0 }
    }

    /// The next piece, whole values of `N` bytes.
    // TODO(rusty-bends-overhaul): part i holds the values of its range that arrived, in order.
    pub(super) fn take<const N: usize>(&mut self, piece: &[u8], of: impl Fn([u8; N]) -> T) {
        let values = piece.as_chunks::<N>().0;
        for (part, out) in self.parts.iter().zip(&mut self.out) {
            let [from, to] = [part.start, part.end].map(|v| v.saturating_sub(self.at).min(values.len()));
            out.extend(values[from..to.max(from)].iter().map(|&v| of(v)));
        }
        self.at += values.len();
    }

    /// The parts, if all of them arrived whole.
    pub(super) fn finish(self) -> Option<Vec<Vec<T>>> {
        self.out.iter().zip(self.parts).all(|(out, part)| out.len() == part.len()).then_some(self.out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_gets_its_own_index() {
        for (rows, per) in [(0, 3), (1, 3), (15, 1), (16, 2), (17, 5), (1000, 7)] {
            let mut out = vec![usize::MAX; rows * per];
            par_rows(&mut out, per, |i, row| row.iter_mut().enumerate().for_each(|(c, v)| *v = i * per + c)).unwrap();
            assert!(out.iter().enumerate().all(|(i, &v)| v == i), "{rows} rows of {per}");
        }
        // a short last row is a row
        let mut out = vec![0; 5];
        par_rows(&mut out, 2, |i, row| row.fill(i + 1)).unwrap();
        assert_eq!(out, [1, 1, 2, 2, 3]);
    }

    #[test]
    fn rows_survive_the_lanes() {
        let rows: Vec<f32> = (0..3 * 256).map(|v| v as f32).collect();
        let bytes = to_lanes(&rows, 256).unwrap();
        let raw: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect();
        let want: Vec<u16> = rows.iter().map(|&v| crate::fp8::f32_to_bf16_rne(v)).collect();
        assert_eq!(from_lanes(&raw, 256).unwrap(), want);
    }

    #[test]
    fn parts_of_a_buffer_come_whole_from_any_pieces() {
        let all: Vec<u16> = (0..1000).collect();
        let raw = bytes(&[all[..7].to_vec(), vec![], all[7..].to_vec()]);
        assert_eq!(raw, all.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let parts = [0..3, 3..3, 5..700, 990..1000];
        for piece in [2, 6, 64, 1398, 2000, 4000] {
            let mut picked = Picked::new(&parts);
            raw.chunks(piece).for_each(|piece| picked.take(piece, u16::from_le_bytes));
            assert_eq!(picked.finish().unwrap(), parts.clone().map(|p| all[p].to_vec()), "pieces of {piece}");
        }
        let mut short = Picked::new(&parts);
        short.take(&raw[..1998], u16::from_le_bytes);
        assert!(short.finish().is_none());
    }

    #[test]
    fn par_rows_with_threads_enforces_thread_cap_including_one() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let caller = std::thread::current().id();
        for threads in [1usize, 2, 10] {
            let active = AtomicUsize::new(0);
            let peak = AtomicUsize::new(0);
            let mut out = vec![0usize; 64];
            par_rows_with_threads(&mut out, 1, threads, |i, row| {
                let now = active.fetch_add(1, Ordering::AcqRel) + 1;
                peak.fetch_max(now, Ordering::AcqRel);
                if threads == 1 {
                    assert_eq!(std::thread::current().id(), caller);
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
                row[0] = i + 1;
                active.fetch_sub(1, Ordering::AcqRel);
            }).unwrap();
            assert!(out.iter().enumerate().all(|(i, &v)| v == i + 1));
            assert_eq!(active.load(Ordering::Acquire), 0);
            assert!(
                peak.load(Ordering::Acquire) <= threads,
                "threads={threads}: peak {} exceeded cap",
                peak.load(Ordering::Acquire)
            );
            if threads == 1 {
                assert_eq!(peak.load(Ordering::Acquire), 1);
            }
        }
    }
}
