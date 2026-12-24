//! The frames of an MP4 video that a caller asks for, decoded in several places at once: on the cores
//! of a card, or in processes on the processor.
//!
//! A stream restarts at each key frame that nothing before it is needed for. The parts between such
//! frames are independent, so each goes to a decoder of its own, and a part without a wanted frame is
//! not decoded at all.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::Thread;
use std::time::Duration;

use super::vp9_header::starts_with_key;
use super::{NativeDecoder, NativeVdec};
use crate::media::mp4::{Mp4Error, Mp4VideoTrack};
use crate::media::MediaCodec;
use crate::vision::preprocess::RgbImage;

/// Position of every sample in the order of showing.
fn places(times: &[i64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by_key(|&i| times[i]);
    let mut at = vec![0; times.len()];
    for (place, i) in order.into_iter().enumerate() {
        at[i] = place;
    }
    at
}

/// How a sample's first picture unit lets a decoder start: at it alone, at it when no later one
/// leans on the part before (then the unit type of such later ones), or not at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Entry {
    Closed,
    Open,
    Leading,
    No,
}

/// `heads`: the first byte of each of the sample's units.
fn entry(codec: MediaCodec, mut heads: impl Iterator<Item = u8>) -> Entry {
    match codec {
        MediaCodec::H264 => match heads.find_map(|b| Some(b & 31).filter(|k| (1..=5).contains(k))) {
            Some(5) => Entry::Closed,
            _ => Entry::No,
        },
        MediaCodec::Hevc => match heads.find_map(|b| Some(b >> 1 & 63).filter(|k| *k < 32)) {
            Some(19 | 20) => Entry::Closed,
            Some(16..=18 | 21) => Entry::Open,
            Some(8 | 9) => Entry::Leading,
            _ => Entry::No,
        },
        MediaCodec::Jpeg => Entry::Closed,
        // (these have no units: `starts` asks the frame)
        MediaCodec::Vp9 => Entry::No,
    }
}

fn starts(track: &Mp4VideoTrack, i: usize, file: &[u8]) -> Result<Entry, Mp4Error> {
    if track.codec == MediaCodec::Vp9 {
        return Ok(if starts_with_key(track.sample(i, file)?) { Entry::Closed } else { Entry::No });
    }
    let heads = track.units(i, file)?.map(|u| Ok(u?.first().copied())).collect::<Result<Vec<_>, Mp4Error>>()?;
    Ok(entry(track.codec, heads.into_iter().flatten()))
}

/// The output unit writes whole pairs of samples: takes off what a picture with an odd side gets.
pub(in crate::media) fn trimmed(p: RgbImage, width: u32, height: u32) -> RgbImage {
    let side = |has: usize, want: u32| if want % 2 == 1 && has == want as usize + 1 { has - 1 } else { has };
    let (w, h) = (side(p.width, width), side(p.height, height));
    if (w, h) == (p.width, p.height) {
        return p;
    }
    let data = p.data.chunks_exact(3 * p.width).take(h).flat_map(|row| &row[..3 * w]).copied().collect();
    RgbImage { width: w, height: h, data }
}

/// Splits the samples into parts that can be decoded on their own.
// TODO(rusty-bends-overhaul): the parts cover all samples in order, and every part's frames are shown
// after all frames of the parts before it.
fn parts(entries: &[Entry], places: &[usize]) -> Vec<Range<usize>> {
    let n = entries.len();
    let mut starts = Vec::new();
    // Frames shown before place `i` are exactly the first `i` samples when this holds.
    let mut last = 0;
    for i in 0..n {
        let clean = i == 0 || last < i;
        last = last.max(places[i]);
        let able = match entries[i] {
            Entry::Closed => true,
            Entry::Open => !entries[i + 1..].iter().take_while(|e| !matches!(e, Entry::Closed | Entry::Open)).any(|e| *e == Entry::Leading),
            _ => false,
        };
        if i == 0 || clean && able {
            starts.push(i);
        }
    }
    let ends = starts.iter().skip(1).copied().chain([n]);
    starts.iter().copied().zip(ends).map(|(a, b)| a..b).collect()
}

/// Most memory for the reference frames of all the cores that decode one track.
const REFERENCE_ROOM: u64 = 2 << 30;

/// How many cores may decode pictures of this size at once: each stream can hold 17 frames of up to
/// two bytes a pixel. One always may.
// TODO(rusty-bends-overhaul): the streams of a track hold at most the room, or are one.
fn streams((width, height): (u32, u32)) -> usize {
    let one = (u64::from(width) * u64::from(height)).saturating_mul(2 * 17);
    (REFERENCE_ROOM / one.max(1)).clamp(1, 32) as usize
}

/// Counts a worker as finished, also when it panics, and tells the thread that waits.
struct Finished<'a>(&'a AtomicUsize, &'a Thread);

impl Drop for Finished<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
        self.1.unpark();
    }
}

/// How often `stop` is asked while the cores work.
const POLL: Duration = Duration::from_millis(50);

/// A decoder for the parts of one track, one after the other.
pub(in crate::media) trait Pictures {
    /// The next picture is the first of a part.
    fn start(&mut self) -> Result<(), String>;
    /// Decodes the next sample and gives its picture at once if it is wanted and the stream shows it.
    /// `gone`: nobody waits for the track any more.
    fn picture(&mut self, sample: &[u8], wanted: bool, gone: &dyn Fn() -> bool) -> Result<Option<RgbImage>, String>;
}

/// Opens a decoder for a worker, unless nobody waits any more.
type Open<'a> = &'a (dyn Fn(&dyn Fn() -> bool) -> Result<Box<dyn Pictures>, String> + Sync);

/// A stream on whichever core is free.
struct OnCores {
    dev: Arc<NativeVdec>,
    codec: MediaCodec,
    dec: Option<NativeDecoder>,
    largest: (u32, u32),
    size: (u32, u32),
}

impl Pictures for OnCores {
    fn start(&mut self) -> Result<(), String> {
        let dec = NativeDecoder::open(Arc::clone(&self.dev), self.codec).map_err(|e| e.to_string())?;
        self.dec = Some(dec.at_most(self.largest.0, self.largest.1));
        Ok(())
    }

    fn picture(&mut self, sample: &[u8], wanted: bool, _: &dyn Fn() -> bool) -> Result<Option<RgbImage>, String> {
        let Some(f) = self.dec.as_mut().ok_or("no decoder")?.picture(sample, wanted)? else { return Ok(None) };
        let (w, h) = (f.surface.width as usize, f.surface.height as usize);
        Ok(Some(trimmed(RgbImage::from_raw(w, h, f.into_rgb8()?)?, self.size.0, self.size.1)))
    }
}

/// [`decode_parts`] on the cores of a card.
pub fn decode_track<T: Clone + Send>(
    dev: &Arc<NativeVdec>,
    track: &Mp4VideoTrack,
    file: &[u8],
    kept: &[usize],
    take: &(dyn Fn(RgbImage) -> Result<T, String> + Sync),
    stop: &dyn Fn() -> Option<String>,
) -> Result<Vec<T>, String> {
    let (largest, size) = (track.largest_picture(), (track.width, track.height));
    let open = |_: &dyn Fn() -> bool| -> Result<Box<dyn Pictures>, String> {
        Ok(Box::new(OnCores { dev: Arc::clone(dev), codec: track.codec, dec: None, largest, size }))
    };
    decode_parts(dev.cores(), track, file, kept, take, stop, &open)
}

/// Decodes the frames at the places `kept`, counted in the order of showing, and gives each to
/// `take` as soon as it is there: only what `take` makes of them is held. `stop` is asked again and
/// again meanwhile, and ends the work with its reason. At most `workers` parts are decoded at once.
pub(in crate::media) fn decode_parts<T: Clone + Send>(
    workers: usize,
    track: &Mp4VideoTrack,
    file: &[u8],
    kept: &[usize],
    take: &(dyn Fn(RgbImage) -> Result<T, String> + Sync),
    stop: &dyn Fn() -> Option<String>,
    open: Open,
) -> Result<Vec<T>, String> {
    let n = track.samples.len();
    if let Some(k) = kept.iter().find(|&&k| k >= n) {
        return Err(format!("frame {k} of a video of {n}"));
    }
    let places = places(&track.samples.iter().map(|s| s.pts_ticks).collect::<Vec<_>>());
    let mut wanted = vec![false; n];
    kept.iter().for_each(|&k| wanted[k] = true);
    let mut entries = Vec::with_capacity(n);
    for i in 0..n {
        entries.push(starts(track, i, file).map_err(|e| e.to_string())?);
    }
    // Each part up to the last sample with a wanted frame.
    let work: Vec<Range<usize>> = parts(&entries, &places)
        .into_iter()
        .filter_map(|p| p.clone().rev().find(|&i| wanted[places[i]]).map(|last| p.start..last + 1))
        .collect();
    let next = AtomicUsize::new(0);
    let taken: Mutex<BTreeMap<usize, T>> = Mutex::new(BTreeMap::new());
    let failed: Mutex<Option<String>> = Mutex::new(None);
    let gone = || failed.lock().unwrap().is_some();
    let part = |dec: &mut dyn Pictures, p: Range<usize>| -> Result<(), String> {
        dec.start()?;
        for i in p {
            if gone() {
                return Ok(());
            }
            let look = wanted[places[i]];
            let sample = track.extract_annex_b_sample(i, file, true).map_err(|e| e.to_string())?;
            if let Some(f) = dec.picture(&sample, look, &gone).map_err(|e| format!("frame {i}: {e}"))? {
                let small = take(f)?;
                taken.lock().unwrap().insert(places[i], small);
            }
        }
        Ok(())
    };
    let workers = workers.min(work.len()).min(streams(track.largest_picture()));
    let (running, me) = (AtomicUsize::new(workers), std::thread::current());
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let _done = Finished(&running, &me);
                let run = || {
                    let mut dec = open(&gone)?;
                    while let Some(p) = work.get(next.fetch_add(1, Ordering::Relaxed)) {
                        part(dec.as_mut(), p.clone())?;
                    }
                    Ok(())
                };
                if let Err(e) = run() {
                    failed.lock().unwrap().get_or_insert(e);
                }
            });
        }
        while running.load(Ordering::Acquire) > 0 {
            std::thread::park_timeout(POLL);
            if let Some(why) = stop() {
                failed.lock().unwrap().get_or_insert(why);
            }
        }
    });
    if let Some(e) = failed.into_inner().unwrap() {
        return Err(e);
    }
    shown(taken.into_inner().unwrap(), kept).ok_or_else(|| "the video has no frame to show".into())
}

/// What stands at each of the places `kept`. A stream may hide a frame, or start with some that lean
/// on a part that was cut off: the nearest one that was decoded stands in. (`None`: there is none.)
// TODO(rusty-bends-overhaul): a frame is copied only when more than one place shows it.
fn shown<T: Clone>(mut taken: BTreeMap<usize, T>, kept: &[usize]) -> Option<Vec<T>> {
    let nearest = |k: usize| {
        let (before, after) = (taken.range(..=k).next_back(), taken.range(k..).next());
        [before, after].into_iter().flatten().map(|(&i, _)| i).min_by_key(|i| i.abs_diff(k))
    };
    let from: Vec<usize> = kept.iter().map(|&k| nearest(k)).collect::<Option<_>>()?;
    let mut uses: BTreeMap<usize, usize> = BTreeMap::new();
    from.iter().for_each(|&i| *uses.entry(i).or_default() += 1);
    from.iter()
        .map(|i| {
            let left = uses.get_mut(i)?;
            *left -= 1;
            if *left == 0 { taken.remove(i) } else { taken.get(i).cloned() }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use Entry::*;

    #[test]
    fn places_follow_the_time_of_showing() {
        assert_eq!(places(&[0, 40, 20, 10, 30]), [0, 4, 2, 1, 3]);
        assert_eq!(places(&[5, 5, 5]), [0, 1, 2]);
    }

    #[test]
    fn a_part_starts_only_where_nothing_before_it_is_needed() {
        let one = |e: &[Entry], t: &[i64]| parts(e, &places(t));
        assert_eq!(one(&[Closed, No, No, Closed, No], &[0, 2, 1, 3, 4]), [0..3, 3..5]);
        // leading pictures lean on the part before
        assert_eq!(one(&[Closed, No, Open, Leading, No], &[0, 1, 3, 2, 4]), [0..5]);
        assert_eq!(one(&[Closed, No, Open, No, No], &[0, 1, 2, 3, 4]), [0..2, 2..5]);
        // a key frame shown before an earlier sample
        assert_eq!(one(&[Closed, No, Closed, No], &[0, 3, 1, 2]), [0..4]);
        // no usable entry at the start: still one part, so that the decoder says why
        assert_eq!(one(&[No, No], &[0, 1]), [0..2]);
    }

    #[test]
    fn entries_come_from_the_first_picture_unit() {
        assert_eq!(entry(MediaCodec::H264, [0x67, 0x68, 0x65].into_iter()), Closed);
        assert_eq!(entry(MediaCodec::H264, [0x06, 0x41].into_iter()), No);
        assert_eq!(entry(MediaCodec::Hevc, [64, 66, 68, 19 << 1].into_iter()), Closed);
        assert_eq!(entry(MediaCodec::Hevc, [21 << 1].into_iter()), Open);
        assert_eq!(entry(MediaCodec::Hevc, [9 << 1].into_iter()), Leading);
        assert_eq!(entry(MediaCodec::Hevc, [1 << 1].into_iter()), No);
    }

    #[test]
    fn a_missing_frame_is_replaced_by_the_nearest_and_no_other_is_copied() {
        /// Counts its copies.
        struct Small(u32, Arc<AtomicUsize>);
        impl Clone for Small {
            fn clone(&self) -> Self {
                self.1.fetch_add(1, Ordering::Relaxed);
                Self(self.0, Arc::clone(&self.1))
            }
        }
        let copies = Arc::new(AtomicUsize::new(0));
        let taken = |at: &[usize]| at.iter().map(|&i| (i, Small(i as u32, Arc::clone(&copies)))).collect::<BTreeMap<_, _>>();
        let ids = |v: Option<Vec<Small>>| v.map(|v| v.iter().map(|s| s.0).collect::<Vec<_>>());
        assert_eq!(ids(shown(taken(&[0, 4, 8]), &[0, 4, 8])), Some(vec![0, 4, 8]));
        assert_eq!(copies.load(Ordering::Relaxed), 0);
        assert_eq!(ids(shown(taken(&[4, 8]), &[0, 4, 7, 8])), Some(vec![4, 4, 8, 8]));
        assert_eq!(copies.load(Ordering::Relaxed), 2);
        assert!(shown(taken(&[]), &[0]).is_none());
    }

    #[test]
    fn large_pictures_get_fewer_cores() {
        assert!(streams((1984, 1144)) >= 9);
        assert_eq!(streams((4160, 4160)), 3);
        assert_eq!(streams((u32::MAX, u32::MAX)), 1);
    }
}
