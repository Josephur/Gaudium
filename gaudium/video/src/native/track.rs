//! The frames of an MP4 video that a caller asks for, decoded in several places at once: on the cores
//! of a card, or in processes on the processor.
//!
//! A stream restarts at each key frame that nothing before it is needed for. The parts between such
//! frames are independent, so each goes to a decoder of its own, and a part without a wanted frame is
//! not decoded at all.
//!
//! In HEVC a few pictures behind a key frame may lean on the part before it (an open group). They are
//! shown before the key frame. The decoder of the part before goes on until it has them; the one that
//! starts at the key frame leaves them out.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::Thread;
use std::time::Duration;

use super::hevc::picture_head;
use super::vp9_header::starts_with_key;
use super::{NativeDecoder, NativeVdec};
use crate::mp4::{Mp4Error, Mp4VideoTrack};
use crate::MediaCodec;
use gaudium_pictures::image::RgbImage;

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

/// How a sample's first picture unit lets a decoder start: at it alone, at it without the later ones
/// that lean on the part before (then the unit type of such later ones), or not at all.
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

/// [`starts`] for every sample. In HEVC it comes from the bytes that the decoder gets, as odd units may
/// hide a picture or look like one. The parameter sets, which stand in front of many samples, are read once.
// TODO(rusty-bends-overhaul): this is the type by which the decoder starts, or leaves a picture out; the
// bytes read are at most those of the file and of the sets, however many samples there are.
fn entries(track: &Mp4VideoTrack, file: &[u8], stop: &dyn Fn() -> Option<String>) -> Result<Vec<Entry>, String> {
    let sets = [&track.params.vps, &track.params.sps, &track.params.pps].into_iter().flatten();
    let in_sets = picture_head(&sets.flat_map(|u| [&[0, 0, 1], &u[..]].concat()).collect::<Vec<_>>());
    let mut all = Vec::with_capacity(track.samples.len());
    for (i, s) in track.samples.iter().enumerate() {
        if let Some(why) = (i % 1024 == 0).then(stop).flatten() {
            return Err(why);
        }
        let e = if track.codec != MediaCodec::Hevc {
            starts(track, i, file)
        } else if let (true, Some(head)) = (s.is_keyframe, in_sets) {
            Ok(entry(track.codec, [head].into_iter()))
        } else {
            track.extract_annex_b_sample(i, file, false).map(|b| entry(track.codec, picture_head(&b).into_iter()))
        };
        all.push(e.map_err(|e| e.to_string())?);
    }
    Ok(all)
}

/// The output unit writes whole pairs of samples: takes off what a picture with an odd side gets.
pub(crate) fn trimmed(p: RgbImage, width: u32, height: u32) -> RgbImage {
    let side = |has: usize, want: u32| if want % 2 == 1 && has == want as usize + 1 { has - 1 } else { has };
    let (w, h) = (side(p.width, width), side(p.height, height));
    if (w, h) == (p.width, p.height) {
        return p;
    }
    let data = p.data.chunks_exact(3 * p.width).take(h).flat_map(|row| &row[..3 * w]).copied().collect();
    RgbImage { width: w, height: h, data }
}

/// The key frame of an open group and what follows it up to the last picture that leans on the part
/// before; empty when sample `i` starts no such group.
fn across(entries: &[Entry], i: usize) -> Range<usize> {
    if entries.get(i) != Some(&Entry::Open) {
        return i..i;
    }
    let own = entries[i + 1..].iter().take_while(|e| !matches!(e, Entry::Closed | Entry::Open));
    let last = own.enumerate().filter(|(_, e)| **e == Entry::Leading).last();
    last.map_or(i..i, |(k, _)| i..i + k + 2)
}

/// What the decoder of part `p` does: its samples, each with whether its picture is taken, up to the
/// last one that is. Pictures that lean on the part before are taken there, at its end.
// TODO(rusty-bends-overhaul): over all parts every wanted picture is taken exactly once, except those
// that lean on what comes before the first sample.
fn steps(entries: &[Entry], p: &Range<usize>, wanted: impl Fn(usize) -> bool) -> Vec<(usize, bool)> {
    let leads = |i: usize| entries[i] == Entry::Leading;
    let not_mine = across(entries, p.start);
    let mine = p.clone().map(|i| (i, wanted(i) && !(leads(i) && not_mine.contains(&i))));
    let mut all: Vec<_> = mine.chain(across(entries, p.end).map(|i| (i, wanted(i) && leads(i)))).collect();
    all.truncate(all.iter().rposition(|s| s.1).map_or(0, |last| last + 1));
    all
}

/// Splits the samples into parts that can be decoded on their own. `open`: whether also at sample `i`
/// when it starts an open group; its key frame is then decoded twice.
// TODO(rusty-bends-overhaul): the parts cover all samples in order, and every part's frames are shown
// after all frames of the parts before it, but for those that lean across.
fn parts(entries: &[Entry], places: &[usize], open: impl Fn(usize) -> bool) -> Vec<Range<usize>> {
    let n = entries.len();
    let mut starts = Vec::new();
    // Frames shown before place `i` are exactly the first `i` samples when this holds.
    let mut last = 0;
    for i in 0..n {
        let clean = i == 0 || last < i;
        last = last.max(places[i]);
        let able = match entries[i] {
            Entry::Closed => true,
            Entry::Open => open(i) || across(entries, i).is_empty(),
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
pub(crate) trait Pictures {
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
pub(crate) fn decode_parts<T: Clone + Send>(
    workers: usize,
    track: &Mp4VideoTrack,
    file: &[u8],
    kept: &[usize],
    take: &(dyn Fn(RgbImage) -> Result<T, String> + Sync),
    stop: &dyn Fn() -> Option<String>,
    open: Open,
) -> Result<Vec<T>, String> {
    decode_entries(&entries(track, file, stop)?, workers, track, file, kept, take, stop, open)
}

#[allow(clippy::too_many_arguments)]
fn decode_entries<T: Clone + Send>(
    entries: &[Entry],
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
    let workers = workers.min(streams(track.largest_picture()));
    // (only a sample that the file calls an entry point comes with the parameter sets)
    let open_group = |i: usize| workers > 1 && track.samples[i].is_keyframe;
    let mut work: Vec<_> = parts(entries, &places, open_group).iter().map(|p| steps(entries, p, |i| wanted[places[i]])).collect();
    work.retain(|w| !w.is_empty());
    let next = AtomicUsize::new(0);
    let taken: Mutex<BTreeMap<usize, T>> = Mutex::new(BTreeMap::new());
    let failed: Mutex<Option<String>> = Mutex::new(None);
    let gone = || failed.lock().unwrap().is_some();
    let part = |dec: &mut dyn Pictures, p: &[(usize, bool)]| -> Result<(), String> {
        dec.start()?;
        for &(i, look) in p {
            if gone() {
                return Ok(());
            }
            let sample = track.extract_annex_b_sample(i, file, true).map_err(|e| e.to_string())?;
            if let Some(f) = dec.picture(&sample, look, &gone).map_err(|e| format!("frame {i}: {e}"))? {
                let small = take(f)?;
                taken.lock().unwrap().insert(places[i], small);
            }
        }
        Ok(())
    };
    let workers = workers.min(work.len());
    let (running, me) = (AtomicUsize::new(workers), std::thread::current());
    gaudium_both::threads::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let _done = Finished(&running, &me);
                let run = || {
                    let mut dec = open(&gone)?;
                    while let Some(p) = work.get(next.fetch_add(1, Ordering::Relaxed)) {
                        part(dec.as_mut(), p)?;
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
            #[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
            if gaudium_both::panic_guard::hit().is_some() {
                failed.lock().unwrap().get_or_insert_with(|| "video decoding stopped during shutdown".into());
                break;
            }
        }
    })?;
    if let Some(e) = failed.into_inner().unwrap() {
        return Err(e);
    }
    shown(taken.into_inner().unwrap(), kept).ok_or_else(|| "the video has no frame to show".into())
}

/// [`decode_parts`], and once more with one worker when several could not decode a file with open groups:
/// a parameter set may stand before such a group and not again at its key frame. Not for the cores
/// of a card, which get no file again that was refused.
// TODO(rusty-bends-overhaul): at most two runs under one `stop`; the second has one worker, and starts
// when those of the first are gone.
pub(crate) fn decode_parts_or_in_order<T: Clone + Send>(
    workers: usize,
    track: &Mp4VideoTrack,
    file: &[u8],
    kept: &[usize],
    take: &(dyn Fn(RgbImage) -> Result<T, String> + Sync),
    stop: &dyn Fn() -> Option<String>,
    open: Open,
) -> Result<Vec<T>, String> {
    let entries = entries(track, file, stop)?;
    let several = workers.min(streams(track.largest_picture())) > 1;
    let shared = || several && (1..entries.len()).any(|i| track.samples[i].is_keyframe && !across(&entries, i).is_empty());
    match decode_entries(&entries, workers, track, file, kept, take, stop, open) {
        Err(_) if stop().is_none() && shared() => decode_entries(&entries, 1, track, file, kept, take, stop, open),
        done => done,
    }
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
        let one = |e: &[Entry], t: &[i64]| parts(e, &places(t), |_| false);
        assert_eq!(one(&[Closed, No, No, Closed, No], &[0, 2, 1, 3, 4]), [0..3, 3..5]);
        // leading pictures lean on the part before
        assert_eq!(one(&[Closed, No, Open, Leading, No], &[0, 1, 3, 2, 4]), [0..5]);
        assert_eq!(one(&[Closed, No, Open, No, No], &[0, 1, 2, 3, 4]), [0..2, 2..5]);
        // a key frame shown before an earlier sample
        assert_eq!(one(&[Closed, No, Closed, No], &[0, 3, 1, 2]), [0..4]);
        // unless their decoders may share the key frame
        assert_eq!(parts(&[Closed, No, Open, Leading, No], &places(&[0, 1, 3, 2, 4]), |i| i == 2), [0..2, 2..5]);
        // no usable entry at the start: still one part, so that the decoder says why
        assert_eq!(one(&[No, No], &[0, 1]), [0..2]);
    }

    #[test]
    fn a_picture_that_leans_across_is_taken_by_the_part_before() {
        // (a picture between them that leans on the key frame only)
        let e = [Open, Leading, No, No, Open, Leading, No, Leading, No, Closed, No, Open, No];
        let p = parts(&e, &places(&[1, 0, 2, 3, 7, 4, 5, 6, 8, 9, 10, 11, 12]), |_| true);
        assert_eq!(p, [0..4, 4..9, 9..11, 11..13]);
        let taken = |p, wanted: &[usize]| steps(&e, p, |i| wanted.contains(&i));
        let all: Vec<usize> = (0..13).collect();
        let yes = |v: Vec<(usize, bool)>| v.into_iter().filter(|s| s.1).map(|s| s.0).collect::<Vec<_>>();
        // The first part decodes on to sample 7; what leans on nothing in the file is not taken.
        assert_eq!(taken(&p[0], &all).iter().map(|s| s.0).collect::<Vec<_>>(), [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(yes(taken(&p[0], &all)), [0, 2, 3, 5, 7]);
        assert_eq!(yes(taken(&p[1], &all)), [4, 6, 8]);
        assert_eq!([yes(taken(&p[2], &all)), yes(taken(&p[3], &all))], [[9, 10], [11, 12]]);
        // Only as far as somebody looks.
        assert_eq!(taken(&p[0], &[2, 4]), [(0, false), (1, false), (2, true)]);
        assert_eq!(taken(&p[1], &[2, 4]), [(4, true)]);
        assert_eq!(taken(&p[0], &[5]).len(), 6);
        assert_eq!([taken(&p[1], &[5]), taken(&p[2], &[5])], [[], []]);
    }

    /// Stands in for a decoder: starts at a key frame, leaves out what leans on the part before it, and
    /// needs the sample `needs` for every one after it. Its pictures are one pixel, the sample's number.
    struct Fake {
        needs: Option<u8>,
        seen: Vec<u8>,
        leave_out: bool,
    }

    impl Pictures for Fake {
        fn start(&mut self) -> Result<(), String> {
            (self.seen, self.leave_out) = (Vec::new(), true);
            Ok(())
        }

        fn picture(&mut self, sample: &[u8], wanted: bool, _: &dyn Fn() -> bool) -> Result<Option<RgbImage>, String> {
            let id = *sample.last().unwrap();
            let kind = picture_head(sample).unwrap() >> 1;
            self.leave_out &= self.seen.is_empty() || kind != 21;
            self.seen.push(id);
            if self.needs.is_some_and(|n| id >= n && !self.seen.contains(&n)) {
                return Err("missing".into());
            }
            let shown = wanted && !(self.leave_out && matches!(kind, 8 | 9));
            Ok(shown.then(|| RgbImage { width: 1, height: 1, data: vec![id; 3] }))
        }
    }

    /// With a type: a unit of another layer.
    const LAYER: u8 = 64;

    /// A file whose samples have these types of units, in the order of showing given by `times`.
    fn file_of(samples: &[&[u8]], times: &[i64]) -> (Mp4VideoTrack, Vec<u8>) {
        let mut file = Vec::new();
        let samples = samples.iter().zip(times).enumerate().map(|(i, (kinds, &pts_ticks))| {
            let offset = file.len();
            kinds.iter().for_each(|k| file.extend([4, (k & 63) << 1, 1 + (k >> 6 << 3), 0x80, i as u8 + 10]));
            let (size, is_keyframe) = (file.len() - offset, kinds.iter().any(|k| (16..=21).contains(&(k & 63))));
            crate::mp4::Mp4Sample { offset, size, dts_ticks: i as u64, pts_ticks, duration_ticks: 1, is_keyframe }
        });
        let samples: Vec<_> = samples.collect();
        let params = crate::mp4::Mp4ParameterSets { nal_length_size: 1, ..Default::default() };
        let (codec, fourcc) = (MediaCodec::Hevc, *b"hvc1");
        let (width, height, timescale, duration_ticks, fps, orientation) = (64, 64, 1, 1, None, 1);
        (Mp4VideoTrack { codec, fourcc, width, height, timescale, duration_ticks, fps, params, samples, orientation }, file)
    }

    /// Decodes such a file. Gives the pictures and how many decoders were opened. `stopped`: nobody waits
    /// any more once two were.
    fn faked(again: bool, samples: &[&[u8]], times: &[i64], needs: Option<u8>, stopped: bool) -> (Result<Vec<u8>, String>, usize) {
        let (track, file) = file_of(samples, times);
        let kept: Vec<usize> = (0..samples.len()).collect();
        let opened = AtomicUsize::new(0);
        let open = |_: &dyn Fn() -> bool| -> Result<Box<dyn Pictures>, String> {
            opened.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(Fake { needs, seen: Vec::new(), leave_out: true }))
        };
        let stop = || (stopped && opened.load(Ordering::Relaxed) > 1).then(|| "stopped".to_string());
        let run = if again { decode_parts_or_in_order } else { decode_parts };
        let done = run(4, &track, &file, &kept, &|p| Ok(p.data[0] - 10), &stop, &open);
        (done, opened.into_inner())
    }

    #[test]
    fn one_decoder_tries_once_more_when_several_fail_at_an_open_group() {
        let (file, times): (&[&[u8]], _) = (&[&[19], &[1], &[21], &[9], &[1]], [0, 1, 3, 2, 4]);
        let all = Ok(vec![0, 1, 3, 2, 4]);
        assert_eq!(faked(true, file, &times, None, false), (all.clone(), 2));
        // what comes only before the group is not there for the second decoder: never again on a card
        assert_eq!(faked(false, file, &times, Some(11), false), (Err("frame 2: missing".into()), 2));
        assert_eq!(faked(true, file, &times, Some(11), false), (all, 3));
        // a file that one decoder cannot read either
        assert_eq!(faked(true, file, &times, Some(9), false).1, 3);
        // nobody waits any more
        assert_eq!(faked(true, file, &times, Some(11), true).1, 2);
        // without an open group the second run would be the first
        assert_eq!(faked(true, &[&[19], &[1], &[19], &[1]], &[0, 1, 2, 3], Some(11), false), (Err("frame 2: missing".into()), 2));
    }

    #[test]
    fn odd_units_hide_no_picture_from_the_splitter() {
        let same = |file: &[&[u8]], times: &[i64], shown: &[u8]| {
            for again in [false, true] {
                assert_eq!(faked(again, file, times, None, false).0, Ok(shown.to_vec()), "{file:?}");
            }
        };
        // (a reserved type, and another layer)
        same(&[&[19], &[21], &[9], &[10, 9], &[1]], &[0, 3, 1, 2, 4], &[0, 2, 3, 1, 4]);
        same(&[&[19], &[1], &[LAYER | 19, 21], &[9], &[1]], &[0, 1, 3, 2, 4], &[0, 1, 3, 2, 4]);
        same(&[&[21], &[LAYER | 9, 1]], &[0, 1], &[0, 1]);
        same(&[&[19], &[21], &[LAYER | 19, 9]], &[0, 2, 1], &[0, 2, 1]);
        // What leans on nothing in the file is not shown: the nearest stands in.
        same(&[&[21], &[9], &[1]], &[1, 0, 2], &[0, 0, 2]);
    }

    #[test]
    fn the_type_of_a_picture_is_the_one_its_decoder_finds() {
        let (mut track, file) = file_of(&[&[21], &[9], &[1, 9], &[LAYER | 9, 20], &[10, 21], &[33]], &[1, 0, 2, 3, 4, 5]);
        let same = |track: &Mp4VideoTrack| {
            let all = entries(track, &file, &|| None).unwrap();
            for (i, e) in all.iter().enumerate() {
                assert_eq!(*e, entry(track.codec, picture_head(&track.extract_annex_b_sample(i, &file, true).unwrap()).into_iter()));
            }
            all
        };
        assert_eq!(same(&track), [Open, Leading, No, Closed, Open, No]);
        // a picture among the parameter sets, and one behind a start code inside such a set
        for set in [vec![9 << 1, 1, 0x80], vec![34 << 1, 1, 7, 0, 0, 1, 9 << 1, 1, 0x80, 0]] {
            track.params.pps = vec![set];
            assert_eq!(same(&track), [Leading, Leading, No, Leading, Leading, No]);
        }
        assert_eq!(entries(&track, &file, &|| Some("stopped".into())), Err("stopped".into()));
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
