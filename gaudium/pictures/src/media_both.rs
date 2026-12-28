//! The heads of media files in Rust and in Rattle on the same inputs: WAV, the image formats and the words of a PDF
//! file. [`answers`] damages files and compares every answer of the two languages, [`races`] times them. The tests
//! here and `examples/rust_and_rattle.rs` run both.
use gaudium_both::both::{race, Dice};
use crate::image::decode::heads;
use std::fmt::Debug;
use std::hint::black_box;

/// What a comparison saw: the inputs, and those on which the two languages differ.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Seen {
    pub inputs: usize,
    pub differ: usize,
}

impl Seen {
    /// Both answers to one input. The first differences are written with the input: these are made here, not asked.
    fn check<T: PartialEq + Debug>(&mut self, name: &str, input: &[u8], answer: impl Fn(bool) -> T) {
        let (rust, rattle) = (answer(false), answer(true));
        self.inputs += 1;
        if rust != rattle {
            self.differ += 1;
            if self.differ <= 3 {
                eprintln!("Rust and Rattle differ in {name} on {} bytes\n  input  {input:02x?}\n  Rust   {rust:?}\n  Rattle {rattle:?}", input.len());
            }
        }
    }
}

/// A format: how its heads are compared, and how one language reads them for the race.
struct Format {
    name: &'static str,
    /// The files of this ending are its inputs.
    ending: &'static str,
    same: fn(&[u8], &mut Seen),
    run: fn(&[u8], bool),
}

macro_rules! a_format {
    ($name:literal, $ending:literal, $heads:expr) => {
        a_format!($name, $ending, $heads, $heads)
    };
    ($name:literal, $ending:literal, $heads:expr, $raced:expr) => {
        Format {
            name: $name,
            ending: $ending,
            same: |b, seen| seen.check($name, b, |rattle| $heads(b, rattle)),
            run: |b, rattle| {
                let _ = black_box($raced(black_box(b), rattle));
            },
        }
    };
}

/// The rooms that the names and strings of a PDF file are read with: none, a few bytes, and more than any has.
const ROOMS: [u64; 5] = [u64::MAX, 0, 1, 7, 300];

fn wav(b: &[u8], rattle: bool) -> Result<crate::audio::wav::Framing, String> {
    if rattle {
        crate::audio::wav::framing_in_rattle(b)
    } else {
        crate::audio::wav::framing_in_rust(b)
    }
}

const FORMATS: [Format; 9] = [
    a_format!("signature", "", heads::signature),
    a_format!("EXIF block", "tiff", heads::orientation),
    a_format!("WAV", "wav", wav),
    a_format!("PNG", "png", heads::png),
    a_format!("BMP", "bmp", heads::bmp),
    a_format!("GIF", "gif", heads::gif),
    a_format!("WebP", "webp", heads::webp),
    a_format!("JPEG", "jpg", |b, rattle| [false, true].map(|loose| heads::jpeg(b, rattle, loose)), |b, rattle| heads::jpeg(b, rattle, false)),
    a_format!("PDF words", "pdf", |b, rattle| ROOMS.map(|room| crate::pdf::leaves(b, rattle, room)), |b, rattle| crate::pdf::leaves(b, rattle, u64::MAX)),
];

/// Fewer than `n` bytes.
fn up_to(dice: &mut Dice, n: usize) -> Vec<u8> {
    let n = dice.below(n);
    dice.bytes(n)
}

/// A WAV file of one of the shapes the reader knows, and of some it refuses.
fn a_wav(dice: &mut Dice) -> Vec<u8> {
    let (tag, bits) = [(1u16, 8u16), (1, 16), (1, 24), (1, 32), (3, 32), (3, 64), (0xFFFE, 16), (0xFFFE, 32), (2, 4), (1, 12)][dice.below(10)];
    let channels = [1u16, 2, 2, 6, 0][dice.below(5)];
    let rate = [8_000u32, 16_000, 44_100, 48_000, 0][dice.below(5)];
    let width = bits.div_ceil(8);
    let mut fmt = Vec::new();
    fmt.extend(tag.to_le_bytes());
    fmt.extend(channels.to_le_bytes());
    fmt.extend(rate.to_le_bytes());
    fmt.extend((rate.wrapping_mul(u32::from(width * channels))).to_le_bytes());
    fmt.extend((width * channels).to_le_bytes());
    fmt.extend(bits.to_le_bytes());
    if tag == 0xFFFE {
        fmt.extend(22u16.to_le_bytes());
        fmt.extend(bits.to_le_bytes());
        fmt.extend(3u32.to_le_bytes());
        fmt.extend([[1u8, 0], [3, 0], [2, 0]][dice.below(3)]);
        fmt.extend(*b"\0\0\0\0\x10\0\x80\0\0\xaa\0\x38\x9b\x71");
    }
    let mut out = b"RIFF\0\0\0\0WAVE".to_vec();
    let mut chunk = |name: &[u8; 4], body: &[u8]| {
        out.extend(name);
        out.extend((body.len() as u32).to_le_bytes());
        out.extend(body);
        out.extend(&[0][..body.len() % 2]);
    };
    if dice.below(3) == 0 {
        chunk(b"LIST", &up_to(dice, 40));
    }
    chunk(b"fmt ", &fmt);
    if dice.below(3) == 0 {
        chunk(b"fact", &dice.bytes(4));
    }
    chunk(b"data", &up_to(dice, 400));
    if dice.below(4) == 0 {
        chunk(b"cue ", &up_to(dice, 9));
    }
    let size = (out.len() - 8) as u32;
    out[4..8].copy_from_slice(&size.to_le_bytes());
    out
}

/// An EXIF block: a TIFF directory in one of the two byte orders, in which the orientation is one entry or none.
fn a_tiff(dice: &mut Dice) -> Vec<u8> {
    let le = dice.below(2) == 0;
    let two = |v: u16| if le { v.to_le_bytes() } else { v.to_be_bytes() };
    let four = |v: u32| if le { v.to_le_bytes() } else { v.to_be_bytes() };
    let mut out = if le { b"II*\0".to_vec() } else { b"MM\0*".to_vec() };
    let gap = [0, 0, 4, 9][dice.below(4)];
    out.extend(four(8 + gap as u32));
    out.extend(std::iter::repeat_n(0, gap));
    let entries = 1 + dice.below(4);
    out.extend(two(entries as u16));
    let turned = dice.below(entries + 1);
    for entry in 0..entries {
        if entry != turned {
            out.extend(two([0x010e, 0x0110, 0x011a, 0x8769][dice.below(4)]));
            out.extend(two(4));
            out.extend(four(1));
            out.extend(four(dice.next() as u32));
            continue;
        }
        let kind = [3u16, 3, 3, 4, 1, 5][dice.below(6)];
        out.extend(two(0x0112));
        out.extend(two(kind));
        out.extend(four([1, 1, 1, 2, 0][dice.below(5)]));
        let value = [1u32, 2, 3, 4, 5, 6, 7, 8, 0, 9, 0x1_0006][dice.below(11)];
        if kind == 4 {
            out.extend(four(value));
        } else {
            out.extend(two(value as u16));
            out.extend(two(0));
        }
    }
    out.extend(four(0));
    out
}

/// Words as a PDF file and a content stream hold them, and some that are damaged: fewer than `most` parts.
pub(crate) fn pdf_words(dice: &mut Dice, most: usize) -> Vec<u8> {
    const PARTS: [&[u8]; 28] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"[1 2.5 -3 +.5 4. (str) <48656C6C6F>]",
        b"(a (nested) \\(paren\\) \\101\\12\\7 \\n\\r\\t\\b\\f \\\r\n line\r\n end\r)",
        b"/Name#20With#zz#4 /A#41#",
        b"% a comment\n",
        b"%\r",
        b"<</K1 (v)/K2 2/K3/K4>>",
        b"BT /F1 12 Tf 72 720 Td (Hello) Tj [(a) -120 (b)] TJ ET",
        b"<AbC de\nf>",
        b"<>",
        b"()",
        b"true false null obj endobj stream",
        b"1e5 --1 1.2.3 . + - 99999999999999999999 0.0001 -.5 +. 007",
        b") > ] } {",
        b"\0\t\x0c ",
        b"(not closed \\",
        b"(not ( closed )",
        b"<not closed 12",
        b"/",
        b"<<",
        b">>",
        b"/AVeryLongNameThatIsLongerThanTheFirstRoomOfTheBorder_0123456789_0123456789_0123456789",
        b"(a string that is longer than the first room of the border: 0123456789 0123456789 0123456789 0123456789)",
        b"<000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f30313>",
        b"\xff\xfe\x80",
        b"#",
        b"q 1 0 0 1 50.5 700 cm 0.2 g 10 w 0 0 m 100 0 l S Q",
        b"12 0 R 0 0 R 65536 65536 R",
    ];
    let mut out = Vec::new();
    for _ in 0..1 + dice.below(most) {
        out.extend(PARTS[dice.below(PARTS.len())]);
        out.extend([&b" "[..], b"\n", b"", b"\r\n"][dice.below(4)]);
    }
    out
}

/// A size no file has: all ones, the largest and the smallest of a sign, none, one.
fn a_size(dice: &mut Dice, at: &mut [u8]) {
    at.fill([0xff, 0x00, 0xff, 0x00, 0x00, 0x7f, 0x80][dice.below(7)]);
    match dice.below(5) {
        0 => at[0] = 0x7f,
        1 => *at.last_mut().unwrap() = 0x7f,
        2 => at[0] = 1,
        3 => *at.last_mut().unwrap() = 1,
        _ => {}
    }
}

/// `seed` as it is, cut, with other bytes, with a size no file has, joined to `other`, or longer or shorter inside.
pub(crate) fn damaged(dice: &mut Dice, seed: &[u8], other: &[u8]) -> Vec<u8> {
    let mut b = seed.to_vec();
    for _ in 0..1 + dice.below(4) / 3 {
        let head = b.len().min(96);
        match dice.below(9) {
            0 => {}
            1 => b.truncate(dice.below(b.len() + 1)),
            2 => b.truncate(dice.below(head + 1)),
            3 | 4 if !b.is_empty() => {
                let within = if dice.below(2) == 0 { head } else { b.len() };
                for _ in 0..1 + dice.below(4) {
                    b[dice.below(within)] = dice.next() as u8;
                }
            }
            5 | 6 if !b.is_empty() => {
                let within = if dice.below(4) == 0 { b.len() } else { head };
                let at = dice.below(within);
                let n = [1, 2, 3, 4, 4, 8][dice.below(6)].min(b.len() - at);
                a_size(dice, &mut b[at..at + n]);
            }
            7 => {
                b.truncate(dice.below(b.len() + 1));
                b.extend(&other[dice.below(other.len() + 1)..]);
            }
            _ => {
                let at = dice.below(b.len() + 1);
                if dice.below(2) == 0 {
                    let more = up_to(dice, 9);
                    b.splice(at..at, more);
                } else {
                    let end = (at + 1 + dice.below(8)).min(b.len());
                    b.drain(at..end);
                }
            }
        }
    }
    b
}

/// The files of `folder` and of the folders in it, each with its name.
pub fn files_in(folder: &std::path::Path) -> Vec<(String, Vec<u8>)> {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    let mut paths: Vec<_> = entries.filter_map(|e| Some(e.ok()?.path())).collect();
    paths.sort();
    let mut files = Vec::new();
    for path in paths {
        if path.is_dir() {
            files.extend(files_in(&path));
        } else if let (Some(name), Ok(bytes)) = (path.file_name(), std::fs::read(&path)) {
            files.push((name.to_string_lossy().into_owned(), bytes));
        }
    }
    files
}

/// The inputs of a format: the `files` of its ending, and those made here.
fn seeds(format: &Format, dice: &mut Dice, files: &[(String, Vec<u8>)]) -> Vec<Vec<u8>> {
    let mut seeds: Vec<Vec<u8>> = files.iter().filter(|f| f.0.rsplit('.').next() == Some(format.ending)).map(|f| f.1.clone()).collect();
    match format.ending {
        "wav" => seeds.extend((0..40).map(|_| a_wav(dice))),
        // short ones, and ones longer than what is read ahead in one call
        "pdf" => seeds.extend((0..90).map(|seed| pdf_words(dice, if seed % 3 == 0 { 80 } else { 12 }))),
        "tiff" => seeds.extend((0..200).map(|_| a_tiff(dice))),
        // every format's files
        "" => seeds.extend(files.iter().map(|f| f.1.clone())),
        _ => {}
    }
    if seeds.is_empty() {
        seeds.push(dice.bytes(64));
    }
    seeds
}

/// `rounds` damaged inputs for each format, each read by both languages. Every eighth is read as every format.
pub fn answers(dice: &mut Dice, rounds: usize, files: &[(String, Vec<u8>)]) -> Seen {
    let mut seen = Seen::default();
    for format in &FORMATS {
        let seeds = seeds(format, dice, files);
        for round in 0..rounds {
            let (seed, other) = (&seeds[dice.below(seeds.len())], &seeds[dice.below(seeds.len())]);
            let input = damaged(dice, seed, other);
            (format.same)(&input, &mut seen);
            if round % 8 == 0 {
                FORMATS.iter().for_each(|f| (f.same)(&input, &mut seen));
            }
        }
    }
    seen
}

/// A row of the table of [`race`] for each format: its smallest and its largest input.
pub fn races(dice: &mut Dice, files: &[(String, Vec<u8>)]) {
    for format in &FORMATS[1..] {
        let mut seeds = seeds(format, dice, files);
        seeds.sort_by_key(Vec::len);
        let chosen = [seeds.first(), seeds.last().filter(|_| seeds.len() > 1)];
        for input in chosen.into_iter().flatten() {
            race(&format!("media heads, {}", format.name), input.len(), || (format.run)(input, false), || (format.run)(input, true));
        }
    }
    let png = files.iter().find(|f| f.0.ends_with(".png")).map_or(&b"\x89PNG\r\n\x1a\n"[..], |f| &f.1);
    race("media heads, signature", png.len(), || (FORMATS[0].run)(png, false), || (FORMATS[0].run)(png, true));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixtures() -> Vec<(String, Vec<u8>)> {
        files_in(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data/vision")))
    }

    /// Cut, changed and oversized files of every format: the two languages give the same answer to each.
    #[test]
    fn damaged_files_are_read_the_same_in_both_languages() {
        let files = fixtures();
        for ending in ["png", "bmp", "gif", "webp", "jpg"] {
            assert!(files.iter().any(|f| f.0.ends_with(ending)), "no {ending} file among the fixtures");
        }
        let seen = answers(&mut Dice(1207), 1_500, &files);
        assert!(seen.inputs >= 20_000, "{seen:?}");
        assert_eq!(seen.differ, 0, "{seen:?}");
    }

    /// The files as they are: every one is read the same, and the two languages accept them.
    #[test]
    fn whole_files_are_read_the_same_in_both_languages() {
        let (files, mut seen) = (fixtures(), Seen::default());
        for (name, bytes) in &files {
            FORMATS.iter().filter(|f| f.ending.is_empty() || name.ends_with(f.ending)).for_each(|f| (f.same)(bytes, &mut seen));
        }
        assert!(seen.inputs >= 2 * 160, "{seen:?}");
        assert_eq!(seen.differ, 0, "{seen:?}");
    }

    /// The comparison sees a difference: an answer that depends on the language is counted.
    #[test]
    fn a_difference_is_counted() {
        let mut seen = Seen::default();
        seen.check("nothing", b"", |rattle| rattle);
        seen.check("nothing", b"", |_| 1);
        assert_eq!(seen, Seen { inputs: 2, differ: 1 });
    }
}
