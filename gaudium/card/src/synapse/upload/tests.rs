//! Tests of the direct reads and of the samples of an uploaded slice.

use super::direct_io::{mapped_backing, parse_maps_line, Backing};
use super::*;


#[test]
fn maps_lines_give_file_mappings_only() {
    let l = "7f10a0000000-7f10a4000000 r--p 00001000 103:02 5242881                   /data/model/L0_W_up.w8";
    assert_eq!(
        parse_maps_line(l),
        Some((
            0x7f10_a000_0000,
            0x7f10_a400_0000,
            0x1000,
            "/data/model/L0_W_up.w8",
            Backing {
                device: 0x10302,
                inode: 5242881
            },
        ))
    );
    // anonymous memory, special regions and malformed lines are not files
    for l in [
        "7f10a4000000-7f10a4021000 rw-p 00000000 00:00 0 ",
        "7ffc1a2b3000-7ffc1a2d4000 rw-p 00000000 00:00 0                          [stack]",
        "garbage",
        "7f10a0000000-7f10a4000000 r--p 00001000 103:02 99 /data/model (deleted)",
        "7f10a0000000-7f10a4000000 r--p 00001000 000:100000 99 /data/model",
        "7f10a0000000-7f10a4000000 r--p 00001000 1000:12 99 /data/model",
    ] {
        assert_eq!(parse_maps_line(l), None, "{l}");
    }
}

#[test]
fn a_mapped_file_slice_is_found_with_its_offset_and_read_back_in_parallel() {
    let dir = std::env::temp_dir().join(format!("gaudium-direct-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("blob.bin");
    let n = PAR_MIN_BYTES + 3 * BLOCK;
    let data: Vec<u8> = (0..n).map(|i| (i * 7 % 253) as u8).collect();
    std::fs::write(&path, &data).unwrap();
    let map = crate::safetensors::MappedShard::open(&path).unwrap();
    let bytes = map.as_bytes();
    // a slice that starts inside the file keeps its file offset
    let (found, off, _) = mapped_backing(&bytes[BLOCK + 5..]).expect("file-backed");
    assert_eq!(found.file_name(), path.file_name());
    assert_eq!(off, (BLOCK + 5) as u64);
    let (_, _, backing) = mapped_backing(bytes).expect("mapped file identity");
    let original = std::fs::File::open(&path).unwrap();
    assert!(backing.covers(&original, 0, bytes.len()));
    assert!(!backing.covers(&original, 1, bytes.len()));
    assert!(!backing.covers(&original, u64::MAX, 2));
    let other = dir.join("different");
    std::fs::write(&other, &data).unwrap();
    assert!(!backing.covers(&std::fs::File::open(&other).unwrap(), 0, bytes.len()));
    assert_eq!(
        Backing::parse("103:abcde", "11").unwrap().device,
        0xabc1_03de
    );
    // heap memory has no file behind it; touched pages are resident
    let heap = vec![1u8; 3 * BLOCK];
    assert!(mapped_backing(&heap).is_none());
    assert_eq!(resident_fraction(&heap), 1.0);
    // positional parallel reads return exactly the file's bytes (plain open: the test
    // directory may not support direct I/O)
    let file = std::fs::File::open(&path).unwrap();
    for threads in [1usize, 3, 4] {
        let mut out = vec![0u8; PAR_MIN_BYTES];
        assert!(read_file_parallel(&file, BLOCK as u64, &mut out, threads).unwrap());
        assert!(
            out == data[BLOCK..BLOCK + PAR_MIN_BYTES],
            "threads {threads}"
        );
    }
    // a read past the end of the file reports failure instead of leaving a hole
    let mut past = vec![0u8; 2 * BLOCK];
    assert!(!read_file_parallel(&file, (n - BLOCK) as u64, &mut past, 1).unwrap());
    std::fs::rename(&other, &path).unwrap();
    assert!(mapped_backing(bytes).is_none());
    assert!(!backing.covers(&std::fs::File::open(&path).unwrap(), 0, bytes.len()));
    drop(map);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The definition: the first `width` bytes of every `step`-byte chunk.
fn heads_read(bytes: &[u8], step: usize, width: usize) -> Vec<&[u8]> {
    bytes
        .chunks(step)
        .map(|c| &c[..c.len().min(width)])
        .collect()
}

fn pattern(n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| (i.wrapping_mul(2654435761) >> 7) as u8)
        .collect()
}

#[test]
fn a_short_final_sample_needs_only_the_remaining_bytes() {
    let data = [4, 5, 6];
    let mut tap = ChunkHeads::new(&data, usize::MAX, usize::MAX);
    tap.feed(data.as_ptr(), &data);
    assert!(tap.complete());
    assert_eq!(tap.heads, data);
    assert!(tap.agrees_with(&data, 1));
}

#[test]
fn chunk_heads_are_the_chunk_prefixes_however_the_slice_is_split() {
    let (step, width) = (64usize, 8usize);
    for n in [0usize, 1, 7, 8, 63, 64, 65, 71, 72, 640, 645, 4096 + 3] {
        let data = pattern(n);
        for piece in [1usize, 3, 8, 61, 64, 67, 200, 5000] {
            let mut t = ChunkHeads::new(&data, step, width);
            assert_eq!(t.complete(), n == 0);
            for (i, c) in data.chunks(piece).enumerate() {
                // (the staged copy lives elsewhere: only its bytes are read)
                t.feed(data[i * piece..].as_ptr(), &c.to_vec());
            }
            assert!(t.complete(), "n {n} piece {piece}");
            // its own grid and every grid it holds
            for (s2, w2) in [(64, 8), (64, 5), (128, 8), (256, 1), (64 * 7, 3)] {
                let got: Vec<&[u8]> = t.heads_of(&data, s2, w2).unwrap().collect();
                assert_eq!(
                    got,
                    heads_read(&data, s2, w2),
                    "n {n} piece {piece} grid {s2}/{w2}"
                );
            }
            assert!(t.agrees_with(&data, 4));
            // grids it does not hold
            for (s2, w2) in [(32, 8), (96, 8), (64, 9), (64, 0), (0, 8)] {
                assert!(t.heads_of(&data, s2, w2).is_none());
            }
            // the same bytes elsewhere, a part of the slice, a longer slice: not the slice
            let copy = data.clone();
            assert!(n == 0 || t.heads_of(&copy, step, width).is_none());
            if n > 1 {
                assert!(t.heads_of(&data[1..], step, width).is_none());
                assert!(t.heads_of(&data[..n - 1], step, width).is_none());
            }
        }
    }
    // the real grid: 64 bytes every 16 KiB serve 64 every 64 KiB and 32 every 16 KiB
    let data = pattern(5 * (1 << 16) + 12_345);
    let mut t = ChunkHeads::new(&data, 1 << 14, 64);
    for (i, c) in data.chunks(100_003).enumerate() {
        t.feed(data[i * 100_003..].as_ptr(), c);
    }
    for (s2, w2) in [(1usize << 16, 64usize), (1 << 14, 32)] {
        let got: Vec<&[u8]> = t.heads_of(&data, s2, w2).unwrap().collect();
        assert_eq!(got, heads_read(&data, s2, w2));
    }
}

#[test]
fn chunk_heads_of_a_slice_not_staged_once_in_order_are_refused() {
    let data = pattern(1000);
    let feed = |pieces: &[(usize, usize)]| {
        let mut t = ChunkHeads::new(&data, 64, 8);
        for &(at, n) in pieces {
            t.feed(data[at..].as_ptr(), &data[at..at + n]);
        }
        t
    };
    assert!(feed(&[(0, 400), (400, 600)]).complete());
    for bad in [
        &[(0, 400)][..],                 // short
        &[(0, 400), (500, 500)],         // a gap
        &[(0, 400), (300, 700)],         // an overlap
        &[(400, 600), (0, 400)],         // out of order
        &[(0, 400), (400, 600), (0, 0)], // a piece after the end, back at the start
        &[(0, 1000), (0, 1000)],         // twice
    ] {
        let t = feed(bad);
        assert!(!t.complete(), "{bad:?}");
        assert!(t.heads_of(&data, 64, 8).is_none(), "{bad:?}");
        assert!(!t.agrees_with(&data, 4), "{bad:?}");
    }
    // a piece that runs past the slice, a piece of other memory
    let mut t = ChunkHeads::new(&data[..500], 64, 8);
    t.feed(data.as_ptr(), &data[..600]);
    assert!(!t.complete());
    let other = pattern(1000);
    let mut t = ChunkHeads::new(&data, 64, 8);
    t.feed(other.as_ptr(), &other);
    assert!(!t.complete());
    // a width the chunks cannot hold
    for (s2, w2) in [(64usize, 0usize), (64, 65), (0, 0)] {
        let mut t = ChunkHeads::new(&data, s2, w2);
        t.feed(data.as_ptr(), &data);
        assert!(!t.complete());
    }
    // samples that do not read back from the slice are caught by the spot check
    let mut wrong = data.clone();
    wrong[960] ^= 1; // first byte of the last chunk
    let mut t = ChunkHeads::new(&data, 64, 8);
    t.feed(data.as_ptr(), &wrong);
    assert!(t.complete() && !t.agrees_with(&data, 1));
}
