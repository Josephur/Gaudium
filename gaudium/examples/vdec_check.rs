//! Decodes a JPEG or MP4 file on the Gaudi 2 decoder cores and writes the raw NV12 frames, so that
//! a software decoder's frames can be compared byte for byte.
//!
//! `vdec_check <lib|native> <file> <out.raw>` decodes one picture after the other.
//! `vdec_check track <file.mp4> <out.rgb>` decodes every frame the way the server does, on all cores
//! of a card that a child process has open. Needs the card; one opener at a time.
//! `vdec_check damage <file> <rounds>` decodes copies with random damage, and checks after each that
//! the whole file still decodes to the same frames.
//! `vdec_check features` prints the words that say what a core was built with.
//! `VDEC_CORES` is the mask of cores (default 1, or all nine for `track`), `VDEC_EVERY=n` keeps one
//! frame of n.

use std::io::{BufRead, Write};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use gaudium::media::native::{decode_track, loan, NativeDecoder, NativeVdec};
use gaudium::media::{
    demux_video, HvldecApi, HvldecDecoder, HvldecSessionOptions, MediaCodec, MediaDecoder, MediaFrame,
};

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
    for round in 0..3 {
        let t = Instant::now();
        let b = loan::borrow(mask(0x1ff)).expect("cores");
        let open = t.elapsed();
        let images = decode_track(b.device(), &track, &bytes, &kept, &Ok, &|| None).unwrap_or_else(|e| panic!("{e}"));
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

fn damage(file: &str, rounds: u64) {
    let (codec, packets) = packets(std::fs::read(file).expect("input file"));
    let dev = Arc::new(NativeVdec::open(mask(1)).expect("card"));
    let good = attempt(&dev, codec, &packets);
    assert_eq!(good.1, None);
    let mut seen = std::collections::BTreeMap::<String, usize>::new();
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % n as u64) as usize
    };
    for round in 0..rounds {
        let mut bad = packets.clone();
        for _ in 0..1 + next(4) {
            let k = next(bad.len());
            // Half of the damage goes to the headers.
            let most = if next(2) == 0 { bad[k].len() } else { bad[k].len().min(120) };
            let at = next(most);
            match next(4) {
                0 => bad[k].truncate(at.max(5)),
                1 => bad[k][at..].iter_mut().take(8).for_each(|b| *b = 0xff),
                _ => bad[k][at] ^= 1 << next(8),
            }
        }
        let (_, e) = attempt(&dev, codec, &bad);
        let e = e.unwrap_or_else(|| "decoded".into());
        *seen.entry(e.split(['(', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']).next().unwrap().trim().to_string()).or_default() += 1;
        let again = attempt(&dev, codec, &packets);
        assert_eq!(again, good, "round {round}, after: {e}");
    }
    eprintln!("{file}: {rounds} damaged copies, the good one the same after each: {seen:?}");
}

fn packets(bytes: Vec<u8>) -> (MediaCodec, Vec<Vec<u8>>) {
    if bytes.starts_with(&[0xff, 0xd8]) {
        return (MediaCodec::Jpeg, vec![bytes]);
    }
    let track = demux_video(&bytes).expect("MP4 video track");
    let p = (0..track.samples.len()).map(|i| track.extract_annex_b_sample(i, &bytes, true).unwrap()).collect();
    (track.codec, p)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (backend, file, out) = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["hold"] => return hold(),
        ["features"] => {
            let dev = NativeVdec::open(mask(1)).expect("card");
            return println!("{:x?}", dev.features().expect("feature words"));
        }
        ["damage", file, rounds] => return damage(file, rounds.parse().expect("a number")),
        ["track", file, out] => return track(file, out),
        [backend, file, out] => (backend, file, out),
        _ => {
            eprintln!("usage: vdec_check <lib|native|track|damage> <file.jpg|file.mp4> <out.raw|rounds>");
            std::process::exit(2);
        }
    };
    let bytes = std::fs::read(file).expect("input file");
    let mut out = std::io::BufWriter::new(std::fs::File::create(out).expect("output file"));
    let (codec, packets) = packets(bytes);
    let mut dec: Box<dyn MediaDecoder> = match backend {
        "lib" => {
            let api = HvldecApi::load().map(Arc::new);
            let opts = HvldecSessionOptions { use_host_ram: true, shared_syn_device_id: None, jpeg_output_rgb: false };
            Box::new(HvldecDecoder::open(codec, api, opts).expect("library decoder"))
        }
        "native" => {
            let dev = Arc::new(NativeVdec::open(mask(1)).expect("card"));
            eprintln!("cores that answered: {:?}", dev.check_cores().expect("empty command buffer"));
            Box::new(NativeDecoder::open(dev, codec).expect("native decoder"))
        }
        other => panic!("unknown backend {other}"),
    };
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
        drain(dec.as_mut());
    }
    dec.flush().expect("flush");
    drain(dec.as_mut());
    let ms = t.elapsed().as_secs_f64() * 1e3;
    eprintln!("{n} frames of {} packets in {ms:.1} ms ({:.2} ms per frame, copies and file writes included)", packets.len(), ms / n.max(1) as f64);
}
