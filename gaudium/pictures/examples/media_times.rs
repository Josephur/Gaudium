//! Times the decoders of media files as a request runs them, once with their heads read in Rust and once in Rattle:
//! `tools/rattle/cargo run --release -p gaudium-pictures --example media_times -- [FOLDER]` (without one: the pictures
//! the tests decode). The language is chosen once for a process, so each is timed in processes of its own, in turns.
use gaudium_pictures::image::decode::{decode_image, probe, scan_frames, DecodeLimits};
use gaudium_pictures::{audio::wav, media_both, pdf};
use std::hint::black_box;
use std::time::Instant;

/// A sound of `samples` 16-bit samples.
fn a_wav(samples: usize) -> Vec<u8> {
    let mut out = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0data".to_vec();
    out.extend((2 * samples as u32).to_le_bytes());
    out.extend((0..samples).flat_map(|i| ((i * 37 % 2000) as i16 - 1000).to_le_bytes()));
    let size = (out.len() - 8) as u32;
    out[4..8].copy_from_slice(&size.to_le_bytes());
    out
}

/// A PDF file of one page with `lines` lines of text, or of that many strokes of a drawing.
fn a_pdf(lines: usize, drawing: bool) -> Vec<u8> {
    let mut content = String::from("BT /F1 12 Tf 14 TL 72 720 Td\n");
    for line in 0..lines {
        if drawing {
            content += &format!("q 1 0 0 1 50.5 {line} cm 0.2 g 10 w 0 0 m 100 0 l 7.25 -3 l S Q\n");
        } else {
            content += &format!("(Line {line} of the page, with \\(some\\) words) Tj T* [(spaced) -120 (out) 30.5 (words)] TJ 0.5 0 Td\n");
        }
    }
    content += "(The end) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [4 0 R] /Count 1 /Resources << /Font << /F1 3 0 R >> >> >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let (mut out, mut at) = (String::from("%PDF-1.7\n"), Vec::new());
    for (number, object) in objects.iter().enumerate() {
        at.push(out.len());
        out += &format!("{} 0 obj\n{object}\nendobj\n", number + 1);
    }
    let table = out.len();
    out += &format!("xref\n0 {}\n0000000000 65535 f\r\n", at.len() + 1);
    at.iter().for_each(|at| out += &format!("{at:010} 00000 n\r\n"));
    out += &format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{table}\n%%EOF\n", at.len() + 1);
    out.into_bytes()
}

/// The best time of one call, in nanoseconds.
fn best(mut f: impl FnMut()) -> f64 {
    let mut turn = |calls: u32| {
        let t = Instant::now();
        (0..calls).for_each(|_| f());
        t.elapsed().as_nanos() as f64 / calls as f64
    };
    let calls = (200_000.0 / turn(1).max(1.0)).clamp(1.0, 20_000.0) as u32;
    let (start, mut best, mut turns) = (Instant::now(), f64::MAX, 0);
    while turns < 15 || (start.elapsed().as_millis() < 300 && turns < 400) {
        best = best.min(turn(calls));
        turns += 1;
    }
    best
}

/// A line for each decoder and input: its name, the bytes, the time.
fn times(files: &[(String, Vec<u8>)]) {
    let limits = DecodeLimits { max_pixels: 1 << 28 };
    let row = |name: String, bytes: usize, f: &mut dyn FnMut()| println!("{name}\t{bytes}\t{:.1}", best(f));
    for ending in ["png", "jpg", "bmp", "gif", "webp"] {
        let mut of: Vec<_> = files.iter().filter(|f| f.0.ends_with(ending)).collect();
        of.sort_by_key(|f| f.1.len());
        for (name, b) in [of.first(), of.last()].into_iter().flatten() {
            assert!(decode_image(b, &limits).is_ok(), "{name} is not decoded");
            row(format!("size of {name}"), b.len(), &mut || drop(black_box(probe(black_box(b)))));
            row(format!("decode {name}"), b.len(), &mut || drop(black_box(decode_image(black_box(b), &limits))));
        }
        if let Some((name, b)) = of.last().filter(|_| ending == "gif" || ending == "webp") {
            row(format!("frames of {name}"), b.len(), &mut || drop(black_box(scan_frames(black_box(b)))));
        }
    }
    for samples in [160, 16_000, 480_000] {
        let b = a_wav(samples);
        assert!(wav::decode(&b).is_ok());
        row(format!("decode WAV, {samples} samples"), b.len(), &mut || drop(black_box(wav::decode(black_box(&b)))));
    }
    for (lines, drawing) in [(1, false), (40, false), (2_000, false), (2_000, true)] {
        let b = a_pdf(lines, drawing);
        let read = pdf::extract_text(&b, &pdf::Limits::default());
        assert!(read.as_ref().is_ok_and(|e| e.pages.len() == 1), "{:?}", read.map(|e| e.pages.len()));
        let what = if drawing { "strokes of a drawing" } else { "lines" };
        row(format!("text of a PDF, {lines} {what}"), b.len(), &mut || drop(black_box(pdf::extract_text(black_box(&b), &pdf::Limits::default()))));
    }
}

fn main() {
    let mut args: Vec<_> = std::env::args_os().skip(1).collect();
    let one_language = args.first().is_some_and(|a| a == "--one-language");
    args.drain(..usize::from(one_language));
    let folder = args.first().map_or(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data/vision").into(), std::path::PathBuf::from);
    if one_language {
        return times(&media_both::files_in(&folder));
    }
    // the best of five processes of each language, which take turns
    let mut rows: Vec<(String, String, [f64; 2])> = Vec::new();
    for turn in 0..10 {
        let side = turn % 2;
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--one-language")
            .arg(&folder)
            .env("GAUDIUM_RATTLE", ["rust", "rattle"][side])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        for (at, line) in String::from_utf8_lossy(&out.stdout).lines().enumerate() {
            let mut fields = line.split('\t');
            let (name, bytes, ns) = (fields.next().unwrap(), fields.next().unwrap(), fields.next().unwrap().parse::<f64>().unwrap());
            if rows.len() <= at {
                rows.push((name.into(), bytes.into(), [f64::MAX; 2]));
            }
            rows[at].2[side] = rows[at].2[side].min(ns);
        }
    }
    let per = |ns: f64| if ns < 1e4 { format!("{ns:.0} ns") } else { format!("{:.3} ms", ns / 1e6) };
    println!("| Decoder | Bytes | Heads in Rust | Heads in Rattle | Rattle / Rust |\n|---|---|---|---|---|");
    for (name, bytes, [rust, rattle]) in rows {
        println!("| {name} | {bytes} | {} | {} | {:.2} |", per(rust), per(rattle), rattle / rust);
    }
}
