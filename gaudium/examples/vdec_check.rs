//! Decodes a JPEG or MP4 file on the Gaudi 2 decoder cores and writes the raw NV12 frames, so that
//! a software decoder's frames can be compared byte for byte.
//!
//! `vdec_check native <file> <out.raw>` decodes one picture after the other.
//! `vdec_check track <file.mp4> <out.rgb>` decodes every frame the way the server does, on all cores
//! of a card that a child process has open. Needs the card; one opener at a time. An error, or more than
//! `VDEC_LIMIT` seconds (60), ends it in order: the cores finish, then the card is closed.
//! `vdec_check damage <file> <rounds>` decodes copies with random damage, and checks after each that
//! the whole file still decodes to the same frames.
//! `vdec_check check <file>` reads the CABAC slices of an H.264 file as the check before a core does, and
//! says for an MP4 file whether the card or the processor would decode it.
//! `vdec_check fuzz <file> <rounds> <dir>` does so with damaged copies, and writes those that pass to
//! the folder. `vdec_check flips <file> <dir>` changes every bit once instead. None needs a card.
//! `VDEC_DAMAGE=cut|flip|length|swap` picks one kind of damage for `fuzz`, in the slices only.
//! `VDEC_SAMPLE=n` also writes one of n refused copies, as `.refused`.
//! `vdec_check soft <stream> <pictures.yuv>` decodes a file on the processor and compares every picture
//! with those of the file (planar, two bytes a sample above 8 bits). Needs no card.
//! `vdec_check soft-write <stream> <out.yuv>` writes them instead, with `VDEC_ORDER=stream` in the order
//! of the stream. Needs no card. A bare stream is HEVC when its name ends in `.265`.
//! `vdec_check soft-track <file.mp4> <out.rgb>` decodes frames there the way the server does, in
//! processes of their own (`VDEC_EVERY`). Needs no card.
//! `vdec_check soft-damage <stream> <rounds>` decodes damaged copies there. Needs no card.
//! `vdec_check both <file>` decodes a good file on the card and on the processor, and compares the
//! pictures, 8 bits a sample, in the order they are shown. Exit 1 when one differs.
//! `vdec_check stages <model folder> <file>` times each step of the host's work on a picture or a video
//! as a server for that model does it: reading, sizes, decoding, resizing, patches. Needs no card.
//! `vdec_check features` prints the words that say what a core was built with.
//! `VDEC_SEED` picks other damage; `VDEC_WARM=<file,file>` are good files that are decoded first.
//! `VDEC_CORES` is the mask of cores (default 1, or all nine for `track`), `VDEC_EVERY=n` keeps one
//! frame of n.

use std::collections::VecDeque;
use std::io::{BufRead, Read, Write};
use gaudium_base::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use gaudium::media::native::{check_h264, decode_track, loan, takes_h264, NativeDecoder, NativeVdec};
use gaudium::media::soft::{process, Decoder, Shown};
use gaudium::media::{demux_video, MediaCodec, MediaDecoder, MediaFrame, MediaRuntime};

fn mask(default: u32) -> u32 {
    std::env::var("VDEC_CORES").map_or(default, |v| v.parse().expect("VDEC_CORES is a mask"))
}

fn write_frame(out: &mut impl Write, f: &MediaFrame) -> std::io::Result<()> {
    let s = &f.surface;
    let raw = s.backing.as_host_slice().expect("frame in host memory");
    let (w, h, stride) = (s.width as usize, s.height as usize, s.stride as usize);
    for row in 0..h + h.div_ceil(2) {
        out.write_all(&raw[row * stride..row * stride + w.div_ceil(2) * 2])?;
    }
    Ok(())
}

/// The child of `track`: holds the card open until its input closes.
fn hold() {
    let card = NativeVdec::open_idle().expect("card");
    println!("open");
    let _ = std::io::stdin().read_line(&mut String::new());
    drop(card);
}

fn track(file: &str, out: &str) {
    let bytes = std::fs::read(file).expect("input file");
    let track = demux_video(&bytes).expect("MP4 video track");
    let every = std::env::var("VDEC_EVERY").map_or(1, |v| v.parse().expect("VDEC_EVERY is a number"));
    let kept: Vec<usize> = (0..track.samples.len()).step_by(every).collect();
    let mut child = Command::new("/proc/self/exe").arg("hold").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("child");
    std::io::BufReader::new(child.stdout.take().unwrap()).read_line(&mut String::new()).unwrap();
    loan::offer(child.id());
    let limit = std::env::var("VDEC_LIMIT").map_or(60, |v| v.parse().expect("VDEC_LIMIT is a number"));
    let started = Instant::now();
    let stop = || (started.elapsed().as_secs() >= limit).then(|| "the time is up".to_string());
    let mut failed = false;
    for round in 0..3 {
        let t = Instant::now();
        let b = loan::borrow(mask(0x1ff)).expect("cores");
        let open = t.elapsed();
        let images = match decode_track(b.device(), &track, &bytes, &kept, &Ok, &stop) {
            Ok(images) => images,
            Err(e) => {
                eprintln!("round {round}: {e}");
                failed = true;
                break;
            }
        };
        let all = t.elapsed();
        eprintln!(
            "round {round}: {} of {} frames of {:?} {}x{} in {:.1} ms on {} cores (borrowing {:.1} ms)",
            kept.len(), track.samples.len(), track.codec, track.width, track.height,
            all.as_secs_f64() * 1e3, b.device().cores(), open.as_secs_f64() * 1e3
        );
        if round == 0 {
            let mut f = std::io::BufWriter::new(std::fs::File::create(out).expect("output file"));
            images.iter().for_each(|i| f.write_all(&i.data).expect("write"));
        }
    }
    loan::withdraw(child.id());
    drop(child.stdin.take());
    assert!(child.wait().unwrap().success());
    if failed {
        std::process::exit(1);
    }
}

/// Decodes until the first error; returns the frames' hash and the error.
fn attempt(dev: &Arc<NativeVdec>, codec: MediaCodec, packets: &[Vec<u8>]) -> (u64, Option<String>) {
    use std::hash::{Hash, Hasher};
    let mut dec = NativeDecoder::open(Arc::clone(dev), codec).expect("decoder");
    let mut h = std::hash::DefaultHasher::new();
    for p in packets {
        if let Err(e) = dec.push_packet(p) {
            return (0, Some(e.to_string()));
        }
        while let Some(f) = dec.pull_frame().expect("pull") {
            f.surface.backing.as_host_slice().unwrap().hash(&mut h);
        }
    }
    (h.finish(), None)
}

/// Numbers below the one that is given, the same in each run with the same `VDEC_SEED`.
fn random() -> impl FnMut(usize) -> usize {
    let seed = std::env::var("VDEC_SEED").map_or(0, |v| v.parse::<u64>().expect("VDEC_SEED is a number"));
    let mut x = 0x9e37_79b9_7f4a_7c15u64 ^ (seed << 20);
    move |n| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % n as u64) as usize
    }
}

/// A copy with one to four damaged places, and what they are. HEVC also gets marks that end a sequence
/// or the stream, at its start or its end or in the place of a picture.
fn damaged(packets: &[Vec<u8>], hevc: bool, next: &mut impl FnMut(usize) -> usize) -> (Vec<Vec<u8>>, String) {
    let mut bad = packets.to_vec();
    let mut what = String::new();
    for _ in 0..1 + next(4) {
        let k = next(bad.len());
        // Half of the damage goes to the headers.
        let most = if next(2) == 0 { bad[k].len() } else { bad[k].len().min(120) };
        let at = next(most);
        if hevc && next(3) == 0 {
            let (unit, place) = ([0x48, 0x4a][next(2)], next(3));
            let mark = [0, 0, 1, unit, 1];
            what += &format!(" packet {k}: mark {unit:#x}, {};", ["before", "after", "instead"][place]);
            match place {
                0 => drop(bad[k].splice(..0, mark)),
                1 => bad[k].extend(mark),
                _ => bad[k] = mark.to_vec(),
            }
            continue;
        }
        let kind = next(4);
        what += &format!(" packet {k} of {} bytes, {} at {at};", packets[k].len(), ["cut", "ff"].get(kind).unwrap_or(&"bit"));
        match kind {
            0 => bad[k].truncate(at.max(5)),
            1 => bad[k][at..].iter_mut().take(8).for_each(|b| *b = 0xff),
            _ => bad[k][at] ^= 1 << next(8),
        }
    }
    (bad, what)
}

fn check(file: &str) {
    let (_, packets) = packets(file);
    let t = Instant::now();
    let r = check_h264(&packets);
    let (s, bytes) = (t.elapsed().as_secs_f64(), packets.iter().map(Vec::len).sum::<usize>());
    println!("{file}: {r:?}, {bytes} bytes in {:.1} ms, {:.0} Mbit/s", s * 1e3, bytes as f64 * 8e-6 / s);
    let whole = std::fs::read(file).expect("input file");
    if let Ok(track) = demux_video(&whole) {
        let t = Instant::now();
        let takes = takes_h264(&track, &whole);
        println!("{file}: for the {} ({:.2} ms)", if takes { "card" } else { "processor" }, t.elapsed().as_secs_f64() * 1e3);
    }
}

/// Luma, Cb and Cr one after the other, and the bytes of a sample.
fn planar(f: &Shown) -> (Vec<u8>, usize) {
    let luma = (f.width * f.height) as usize;
    let wide = f.samples.len() / (luma * 3 / 2);
    let mut out = f.samples[..luma * wide].to_vec();
    for c in 0..2 {
        out.extend(f.samples[luma * wide..].chunks_exact(2 * wide).flat_map(|p| &p[c * wide..][..wide]));
    }
    (out, wide)
}

fn soft_write(file: &str, out: &str) {
    let (codec, packets) = packets(file);
    let mut out = std::io::BufWriter::new(std::fs::File::create(out).expect("output file"));
    let mut dec = Decoder::new(codec, (16384, 16384)).expect("a format for the processor").full_depth();
    let as_sent = std::env::var("VDEC_ORDER").is_ok_and(|v| v == "stream");
    let (mut n, mut spent, mut error) = (0, 0.0, String::new());
    let mut write = |f: Shown| {
        out.write_all(&planar(&f).0).expect("write");
        n += 1;
    };
    for (i, p) in packets.iter().enumerate() {
        let t = Instant::now();
        let r = if as_sent { dec.picture(p, true) } else { dec.push(p, true).map(|()| None) };
        spent += t.elapsed().as_secs_f64();
        match r {
            Ok(f) => f.into_iter().for_each(&mut write),
            Err(e) => {
                error = format!(", packet {i}: {e}");
                break;
            }
        }
        while let Some(f) = dec.pull() {
            write(f);
        }
    }
    dec.flush();
    while let Some(f) = dec.pull() {
        write(f);
    }
    println!("{} {n} pictures{error}, {:.0} pictures/s", if error.is_empty() { "WRITTEN" } else { "REFUSED" }, n as f64 / spent);
}

fn soft(file: &str, want: &str) {
    let (codec, packets) = packets(file);
    let mut want = std::io::BufReader::new(std::fs::File::open(want).expect("pictures"));
    let mut dec = Decoder::new(codec, (4096, 4096)).expect("a format for the processor").full_depth();
    let (mut n, mut wrong, mut first) = (0, 0, String::new());
    let mut compare = |f: Shown| {
        let luma = (f.width * f.height) as usize;
        let (ours, wide) = planar(&f);
        let mut theirs = vec![0; ours.len()];
        let end = want.read_exact(&mut theirs).is_err();
        if end || ours != theirs {
            if wrong == 0 {
                let at = ours.iter().zip(&theirs).position(|(a, b)| a != b).unwrap_or(0) / wide;
                let (plane, at, w) = if at < luma { (0, at, f.width as usize) } else { (1 + (at - luma) / (luma / 4), (at - luma) % (luma / 4), f.width as usize / 2) };
                let bad = ours.iter().zip(&theirs).filter(|(a, b)| a != b).count();
                first = format!(", first in picture {n}: plane {plane}, x {} y {}, {bad} bytes{}", at % w, at / w, if end { ", no more pictures there" } else { "" });
            }
            wrong += 1;
        }
        n += 1;
    };
    let t = Instant::now();
    let mut spent = 0.0;
    let mut error = String::new();
    for (i, p) in packets.iter().enumerate() {
        let t = Instant::now();
        let r = dec.push(p, true);
        spent += t.elapsed().as_secs_f64();
        if let Err(e) = r {
            error = format!(", packet {i}: {e}");
            break;
        }
        while let Some(f) = dec.pull() {
            compare(f);
        }
    }
    dec.flush();
    while let Some(f) = dec.pull() {
        compare(f);
    }
    let left = want.fill_buf().map_or(0, |b| b.len());
    let verdict = if error.is_empty() && wrong == 0 && left == 0 { "SAME" } else if error.is_empty() { "DIFFERENT" } else { "REFUSED" };
    println!(
        "{verdict} {}: {n} pictures, {wrong} wrong{first}{error}{}, {:.0} pictures/s ({:.1} s in all)",
        file.rsplit('/').next().unwrap(),
        if left > 0 && error.is_empty() { ", more pictures there" } else { "" },
        n as f64 / spent,
        t.elapsed().as_secs_f64()
    );
}

fn soft_track(file: &str, out: &str) {
    let bytes = std::fs::read(file).expect("input file");
    let track = demux_video(&bytes).expect("video track");
    let every = std::env::var("VDEC_EVERY").map_or(1, |v| v.parse().expect("VDEC_EVERY is a number"));
    let kept: Vec<usize> = (0..track.samples.len()).step_by(every).collect();
    let t = Instant::now();
    let images = MediaRuntime::decode_on_processor(true, &bytes, &kept, &Ok, &|| false).unwrap_or_else(|e| panic!("{e}"));
    let s = t.elapsed().as_secs_f64();
    println!("{file}: {} of {} frames in {:.0} ms, {:.0} frames of the file a second", kept.len(), track.samples.len(), s * 1e3, track.samples.len() as f64 / s);
    let mut f = std::io::BufWriter::new(std::fs::File::create(out).expect("output file"));
    images.iter().for_each(|i| f.write_all(&i.data).expect("write"));
}

/// Seconds of processor time of this process and of its children that have ended.
fn processor_time() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").expect("/proc/self/stat");
    let after_name = stat.rsplit(')').next().unwrap();
    after_name.split_whitespace().skip(11).take(4).map(|v| v.parse::<f64>().unwrap()).sum::<f64>() / 100.0
}

/// Runs a step `rounds` times. Prints and gives the median of its time, and the processor time of one run.
fn step<T>(name: &str, rounds: usize, mut run: impl FnMut() -> T) -> T {
    let (mut times, cpu, mut last) = (Vec::new(), processor_time(), None);
    for _ in 0..rounds {
        let t = Instant::now();
        last = Some(run());
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let cpu = (processor_time() - cpu) * 1e3 / rounds as f64;
    times.sort_by(f64::total_cmp);
    println!("  {name:<44} {:>9.1} ms, processor time {cpu:>7.0} ms", times[rounds / 2]);
    last.unwrap()
}

fn stages(model: &str, file: &str) {
    use gaudium::core::vision::MediaLimits;
    use gaudium::vision::media::{inline_bytes, sample_frames, MediaItem, MediaRef, RequestMedia, VisionServe};
    use gaudium::vision::preprocess::{prepare_image, prepare_video, resize_rgb};
    let bytes = std::fs::read(file).expect("input file");
    let video = gaudium::media::is_video_file(&bytes);
    let url = format!("data:application/octet-stream;base64,{}", gaudium::base64::encode(&bytes));
    let spec = gaudium::vision::VisionSpec::from_model_dir(std::path::Path::new(model)).expect("a model with vision");
    let serve = VisionServe::new(spec, 4096, 65_536, MediaLimits::default()).expect("settings");
    let vs = &serve.spec;
    println!("{} with {}:", file.rsplit('/').next().unwrap(), model.rsplit('/').next().unwrap());
    let refs = [if video { MediaRef::Animation(url.as_str().into()) } else { MediaRef::Image(url.as_str().into()) }];
    step("base64", 3, || inline_bytes(&url, &serve.limits).expect("the file"));
    let sized = step("sizes (base64 and headers with it)", 3, || RequestMedia::prepare(&refs, &serve, false).expect("sizes"));
    if !video {
        let img = step("decoding", 3, || gaudium::vision::decode::decode_image_with(&bytes, &gaudium::vision::decode::DecodeLimits { max_pixels: 64_000_000 }, vs.processor.alpha_rule()).expect("picture"));
        let MediaItem::Image(p) = &sized.items[0] else { panic!("no picture") };
        println!("  {}x{} -> {}x{}, {} patches, {} tokens", img.width, img.height, p.width, p.height, p.n_patches(), p.n_tokens());
        step("resizing", 3, || resize_rgb(&img.data, img.width, img.height, p.width, p.height));
        step("resizing and patches", 3, || prepare_image(&img, vs).expect("patches"));
        step("everything", 3, || RequestMedia::prepare(&refs, &serve, true).expect("media"));
        return;
    }
    let MediaItem::Video(v) = &sized.items[0] else { panic!("no video") };
    let (w, h, groups) = (v.patches[0].width, v.patches[0].height, v.patches.len());
    let tokens: usize = v.patches.iter().map(|p| p.n_tokens()).sum();
    let track = step("reading the file's tables", 3, || demux_video(&bytes).expect("video track"));
    let kept = sample_frames(track.samples.len(), track.fps.unwrap_or(30.0), &vs.video.expect("a model for videos")).expect("frames");
    println!("  {:?} {}x{}, {} of {} frames -> {w}x{h}, {groups} tower inputs, {tokens} tokens", track.codec, track.width, track.height, kept.len(), track.samples.len());
    let small = |i: gaudium::vision::RgbImage| Ok(resize_rgb(&i.data, i.width, i.height, w, h));
    let soft = |some: &[usize]| MediaRuntime::decode_on_processor(true, &bytes, some, &Ok, &|| false).expect("frames");
    step("decoding on the processor, with colours", 3, || MediaRuntime::decode_on_processor(true, &bytes, &kept, &|_| Ok(()), &|| false).expect("frames"));
    let one = soft(&kept[..1]).remove(0);
    let nv12 = vec![90u8; one.width * one.height * 3 / 2];
    let colour = gaudium::media::Colour { matrix: gaudium::media::surface::YuvMatrix::Bt709, full: false };
    step("  of it: the colours of one frame", 9, || gaudium::media::surface::nv12_to_rgb8(&nv12, one.width, one.height, one.width, colour).expect("colours"));
    step("resizing one frame", 9, || small(one.clone()).expect("a picture"));
    let resized = step("decoding and resizing as the server does", 3, || MediaRuntime::decode_on_processor(true, &bytes, &kept, &small, &|| false).expect("frames"));
    let t = vs.temporal as usize;
    let n = kept.len();
    step("patches of all frames", 3, || prepare_video(&resized, w, h, (one.width, one.height), groups, |g, place| (g * t + place).min(n - 1), vs).expect("patches"));
}

/// Decodes damaged copies on the processor: each must end with pictures or a reason, never in a panic.
fn soft_damage(file: &str, rounds: u64) {
    let (codec, packets) = packets(file);
    let mut next = random();
    let (mut panics, mut decoded, mut longest) = (0, 0, 0.0f64);
    let mut seen = std::collections::BTreeMap::<String, usize>::new();
    for round in 0..rounds {
        let (bad, what) = damaged(&packets, codec == MediaCodec::Hevc, &mut next);
        let t = Instant::now();
        let r = std::panic::catch_unwind(|| {
            let mut dec = Decoder::new(codec, (4096, 4096)).expect("a format for the processor");
            // Every second copy goes through the order of showing.
            if round % 2 == 0 {
                return bad.iter().try_for_each(|p| dec.picture(p, true).map(|_| ()));
            }
            let r = bad.iter().try_for_each(|p| {
                dec.push(p, true)?;
                while dec.pull().is_some() {}
                Ok(())
            });
            dec.flush();
            while dec.pull().is_some() {}
            r
        });
        longest = longest.max(t.elapsed().as_secs_f64());
        match r {
            Ok(Ok(())) => decoded += 1,
            Ok(Err(e)) => *seen.entry(e.chars().filter(|c| !c.is_ascii_digit()).collect()).or_default() += 1,
            Err(_) => {
                panics += 1;
                println!("PANIC in round {round}:{what}");
            }
        }
    }
    println!("{file}: {rounds} damaged copies, {panics} panics, {decoded} decoded, longest {:.1} ms, refused: {seen:?}", longest * 1e3);
}

/// Compares the card's pictures with the processor's. For good files only: it opens the card.
fn both(file: &str) {
    let (codec, packets) = packets(file);
    let mut cpu = Decoder::new(codec, (4096, 4096)).expect("a format for the processor");
    let dev = Arc::new(NativeVdec::open(mask(1)).expect("card"));
    let mut card = NativeDecoder::open(dev, codec).expect("native decoder");
    let (mut ours, mut theirs) = (VecDeque::new(), VecDeque::new());
    let (mut n, mut wrong, mut most, mut first) = (0, 0, 0, None);
    let mut sizes = Vec::new();
    for i in 0..=packets.len() {
        if let Some(p) = packets.get(i) {
            card.push_packet(p).expect("card");
            cpu.push(p, true).expect("processor");
        } else {
            card.flush().expect("card");
            cpu.flush();
        }
        while let Some(f) = card.pull_frame().expect("card") {
            let mut raw = Vec::new();
            write_frame(&mut raw, &f).expect("memory");
            theirs.push_back(raw);
        }
        while let Some(f) = cpu.pull() {
            if sizes.last() != Some(&(f.width, f.height)) {
                sizes.push((f.width, f.height));
            }
            ours.push_back(f.samples);
        }
        while !ours.is_empty() && !theirs.is_empty() {
            let (a, b) = (ours.pop_front().unwrap(), theirs.pop_front().unwrap());
            if a != b {
                wrong += 1;
                first.get_or_insert(n);
                most = a.iter().zip(&b).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0).max(most);
            }
            n += 1;
        }
    }
    let same = wrong == 0 && n > 0 && ours.is_empty() && theirs.is_empty();
    println!(
        "{} {}: {} packets, {n} pictures compared {sizes:?}, {wrong} differ (first {first:?}, by at most {most}), {} only from the processor, {} only from the card",
        if same { "SAME" } else { "DIFFERENT" },
        file.rsplit('/').next().unwrap(),
        packets.len(),
        ours.len(),
        theirs.len()
    );
    drop(card);
    if !same {
        std::process::exit(1);
    }
}

/// Every single changed bit of a small file.
fn flips(file: &str, dir: &str) {
    let (_, packets) = packets(file);
    let (mut n, mut passed) = (0, 0);
    for k in 0..packets.len() {
        for bit in 0..8 * packets[k].len() {
            let mut bad = packets.clone();
            bad[k][bit / 8] ^= 0x80 >> (bit % 8);
            if check_h264(&bad).is_ok() {
                passed += 1;
                std::fs::write(format!("{dir}/{n}.264"), bad.concat()).expect("write");
                println!("passed {n}: packet {k} of {} bytes, bit {bit}", packets[k].len());
            }
            n += 1;
        }
    }
    println!("{file}: {n} damaged copies, {passed} passed, every bit once");
}

/// Where the units of a picture begin and end, without their start codes.
fn units(packet: &[u8]) -> Vec<std::ops::Range<usize>> {
    let starts: Vec<usize> = (0..packet.len().saturating_sub(2)).filter(|&i| packet[i..i + 3] == [0, 0, 1]).collect();
    let end = |i: usize| match starts.get(i + 1) {
        // (a start code of four bytes begins with the zero before it)
        Some(&next) => next - usize::from(packet[next - 1] == 0),
        None => packet.len(),
    };
    starts.iter().enumerate().map(|(i, &at)| at + 3..end(i)).collect()
}

/// A copy of an H.264 file with one kind of damage in its slices, and what it is: `cut` ends a slice
/// early, `flip` changes one to eight bits of a slice, `length` puts the border between two units at a wrong place, as a
/// wrong length in the file does, and `swap` exchanges, repeats or drops slices.
fn damaged_slices(packets: &[Vec<u8>], kind: &str, next: &mut impl FnMut(usize) -> usize) -> (Vec<Vec<u8>>, String) {
    // every unit with the number of its picture
    let mut all: Vec<(usize, Vec<u8>)> =
        packets.iter().enumerate().flat_map(|(k, p)| units(p).into_iter().map(move |r| (k, p[r].to_vec()))).collect();
    let slices: Vec<usize> = (0..all.len()).filter(|&i| matches!(all[i].1.first().map(|b| b & 31), Some(1 | 5))).collect();
    let i = slices[next(slices.len())];
    let len = all[i].1.len();
    let what = match kind {
        "cut" => {
            let to = 1 + next(len - 1);
            all[i].1.truncate(to);
            format!("unit {i} of {len} bytes, cut at {to}")
        }
        "flip" => {
            let bits: Vec<usize> = (0..1 + next(8)).map(|_| 8 + next(8 * (len - 1))).collect();
            bits.iter().for_each(|b| all[i].1[b / 8] ^= 0x80 >> (b % 8));
            format!("unit {i} of {len} bytes, bits {bits:?}")
        }
        "length" => {
            let by = 1 + next(16);
            if next(2) == 0 && i + 1 < all.len() && all[i + 1].1.len() > by + 1 {
                let more: Vec<u8> = all[i + 1].1.drain(..by).collect();
                all[i].1.extend(more);
                format!("unit {i} of {len} bytes, {by} bytes of the next one with it")
            } else {
                let by = by.min(len - 1);
                let rest = all[i].1.split_off(len - by);
                if let Some(after) = all.get_mut(i + 1) {
                    after.1.splice(..0, rest);
                }
                format!("unit {i} of {len} bytes, its last {by} bytes with the next one")
            }
        }
        "swap" => {
            let j = slices[next(slices.len())];
            match next(3) {
                0 if i != j => {
                    let (a, b) = (all[i].1.clone(), all[j].1.clone());
                    (all[i].1, all[j].1) = (b, a);
                    format!("units {i} and {j} exchanged")
                }
                1 => {
                    let (at, unit) = (all[j].0, all[i].1.clone());
                    all.insert(j + 1, (at, unit));
                    format!("unit {i} once more behind {j}")
                }
                _ => {
                    all.remove(i);
                    format!("unit {i} left out")
                }
            }
        }
        _ => panic!("VDEC_DAMAGE is cut, flip, length or swap"),
    };
    let mut bad = vec![Vec::new(); packets.len()];
    for (k, unit) in all {
        bad[k].extend([0, 0, 0, 1]);
        bad[k].extend(unit);
    }
    bad.retain(|p: &Vec<u8>| !p.is_empty());
    (bad, format!(" {what}"))
}

/// Gives damaged copies to the check of the CABAC slices. Those that pass are written to the folder, and with
/// `VDEC_SAMPLE=n` one of n of the refused ones as well.
fn fuzz(file: &str, rounds: u64, dir: &str) {
    let (_, packets) = packets(file);
    check_h264(&packets).expect("the good file");
    let kind = std::env::var("VDEC_DAMAGE").ok();
    let sample = std::env::var("VDEC_SAMPLE").map_or(0, |v| v.parse::<u64>().expect("VDEC_SAMPLE is a number"));
    let mut next = random();
    let (mut passed, mut same, mut longest) = (0, 0, 0.0f64);
    let mut seen = std::collections::BTreeMap::<String, usize>::new();
    for round in 0..rounds {
        let (bad, what) = match &kind {
            Some(kind) => damaged_slices(&packets, kind, &mut next),
            None => damaged(&packets, false, &mut next),
        };
        // (damage that takes itself back)
        if bad == packets {
            same += 1;
            continue;
        }
        let t = Instant::now();
        let r = check_h264(&bad);
        longest = longest.max(t.elapsed().as_secs_f64());
        if rounds <= 100 {
            println!("copy {round}:{what} -> {}", r.as_ref().map_or_else(|e| format!("REFUSED: {e}"), |n| format!("PASSED, {n} pictures")));
        }
        match r {
            Ok(_) => {
                passed += 1;
                std::fs::write(format!("{dir}/{round}.264"), bad.concat()).expect("write");
                println!("passed {round}:{what}");
            }
            Err(e) => {
                if sample > 0 && round % sample == 0 {
                    std::fs::write(format!("{dir}/{round}.refused"), bad.concat()).expect("write");
                }
                *seen.entry(e.split(['(', ':']).last().unwrap().trim().chars().filter(|c| !c.is_ascii_digit()).collect()).or_default() += 1;
            }
        }
    }
    println!("{file}: {rounds} damaged copies, {passed} passed, {same} as before the damage, longest check {:.1} ms, refused: {seen:?}", longest * 1e3);
}

fn damage(file: &str, rounds: u64) {
    let (codec, packets) = packets(file);
    let dev = Arc::new(NativeVdec::open(mask(1)).expect("card"));
    for f in std::env::var("VDEC_WARM").iter().flat_map(|v| v.split(',')).filter(|f| !f.is_empty()) {
        let (codec, packets) = self::packets(f);
        let e = attempt(&dev, codec, &packets).1;
        eprintln!("warm-up {f}: {}", e.as_deref().unwrap_or("decoded"));
    }
    let good = attempt(&dev, codec, &packets);
    assert_eq!(good.1, None);
    let mut seen = std::collections::BTreeMap::<String, usize>::new();
    let mut next = random();
    for round in 0..rounds {
        let (bad, what) = damaged(&packets, codec == MediaCodec::Hevc, &mut next);
        eprintln!("round {round}:{what}");
        let (_, e) = attempt(&dev, codec, &bad);
        let e = e.unwrap_or_else(|| "decoded".into());
        *seen.entry(e.split(['(', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']).next().unwrap().trim().to_string()).or_default() += 1;
        let again = attempt(&dev, codec, &packets);
        assert_eq!(again, good, "round {round}, after: {e}");
    }
    eprintln!("{file}: {rounds} damaged copies, the good one the same after each: {seen:?}");
}

/// Splits a bare H.264 or HEVC stream into pictures.
fn pictures(bytes: &[u8], hevc: bool) -> Vec<Vec<u8>> {
    let starts: Vec<usize> = (0..bytes.len().saturating_sub(3)).filter(|&i| bytes[i..i + 3] == [0, 0, 1]).collect();
    let mut all = vec![Vec::new()];
    let mut full = false;
    for (k, &from) in starts.iter().enumerate() {
        let u = &bytes[from..starts.get(k + 1).copied().unwrap_or(bytes.len())];
        let kind = if hevc { u[3] >> 1 & 63 } else { u[3] & 31 };
        let slice = if hevc { kind < 32 } else { matches!(kind, 1 | 5) };
        let first = u.get(if hevc { 5 } else { 4 }).is_some_and(|b| b & 0x80 != 0);
        // (the end of a sequence and what follows the slices of a picture belong to it)
        let after = hevc && matches!(kind, 36..=38 | 40 | 45..=47 | 56..=63);
        if full && !after && (!slice || first) {
            all.push(Vec::new());
            full = false;
        }
        full |= slice;
        all.last_mut().unwrap().extend([&[0], u].concat());
    }
    all
}

fn packets(file: &str) -> (MediaCodec, Vec<Vec<u8>>) {
    let bytes = std::fs::read(file).expect("input file");
    if file.ends_with(".265") {
        return (MediaCodec::Hevc, pictures(&bytes, true));
    }
    if bytes.starts_with(&[0xff, 0xd8]) {
        return (MediaCodec::Jpeg, vec![bytes]);
    }
    if bytes.starts_with(&[0, 0, 1]) || bytes.starts_with(&[0, 0, 0]) && bytes.get(4) != Some(&b'f') {
        return (MediaCodec::H264, pictures(&bytes, false));
    }
    let track = demux_video(&bytes).expect("MP4 video track");
    let p = (0..track.samples.len()).map(|i| track.extract_annex_b_sample(i, &bytes, true).unwrap()).collect();
    (track.codec, p)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == process::ARGUMENT) {
        process::serve();
    }
    // (the one child entry this program has work for is the decoder above)
    gaudium::child_program::serves_children();
    let (file, out) = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["hold"] => return hold(),
        ["features"] => {
            let dev = NativeVdec::open(mask(1)).expect("card");
            return println!("{:x?}", dev.features().expect("feature words"));
        }
        ["damage", file, rounds] => return damage(file, rounds.parse().expect("a number")),
        ["both", file] => return both(file),
        ["check", file] => return check(file),
        ["soft", file, pictures] => return soft(file, pictures),
        ["soft-write", file, out] => return soft_write(file, out),
        ["soft-track", file, out] => return soft_track(file, out),
        ["stages", model, file] => return stages(model, file),
        ["soft-damage", file, rounds] => return soft_damage(file, rounds.parse().expect("a number")),
        ["flips", file, dir] => return flips(file, dir),
        ["fuzz", file, rounds, dir] => return fuzz(file, rounds.parse().expect("a number"), dir),
        ["track", file, out] => return track(file, out),
        ["native", file, out] => (file, out),
        _ => {
            eprintln!("usage: vdec_check <native|track|damage> <file.jpg|file.mp4> <out.raw|rounds>");
            std::process::exit(2);
        }
    };
    let mut out = std::io::BufWriter::new(std::fs::File::create(out).expect("output file"));
    let (codec, packets) = packets(file);
    let dev = Arc::new(NativeVdec::open(mask(1)).expect("card"));
    eprintln!("cores that answered: {:?}", dev.check_cores().expect("empty command buffer"));
    let mut dec = NativeDecoder::open(dev, codec).expect("native decoder");
    let t = Instant::now();
    let mut n = 0usize;
    let mut drain = |dec: &mut dyn MediaDecoder| {
        while let Some(f) = dec.pull_frame().expect("pull") {
            write_frame(&mut out, &f).expect("write");
            n += 1;
        }
    };
    for p in &packets {
        dec.push_packet(p).expect("push");
        drain(&mut dec);
    }
    dec.flush().expect("flush");
    drain(&mut dec);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    eprintln!("{n} frames of {} packets in {ms:.1} ms ({:.2} ms per frame, copies and file writes included)", packets.len(), ms / n.max(1) as f64);
}
