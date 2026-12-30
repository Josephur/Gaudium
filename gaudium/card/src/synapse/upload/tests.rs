//! Tests of the upload pipeline and of the direct reads.

use std::sync::Arc;

use crate::synapse::ffi::SynapseError;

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
    let (found, off) = mapped_file_region(&bytes[BLOCK + 5..]).expect("file-backed");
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
    assert!(mapped_file_region(&heap).is_none());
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

#[test]
fn parallel_copy_equals_a_plain_copy_for_every_split() {
    let n = PAR_MIN_BYTES + 12_345;
    let src: Vec<u8> = (0..n).map(|i| (i * 31 % 251) as u8).collect();
    for threads in [1usize, 2, 3, 4, 7] {
        let mut dst = vec![0u8; n];
        copy_parallel(&src, &mut dst, threads).unwrap();
        assert!(dst == src, "threads {threads}");
    }
    // small pieces take the single-thread path
    let mut small = vec![0u8; 100];
    copy_parallel(&src[..100], &mut small, 4).unwrap();
    assert_eq!(small, &src[..100]);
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

#[test]
fn a_sampled_put_takes_the_heads_on_every_path_and_queues_the_same_transfers() {
    use crate::synapse::device::tests::{mock_api, mock_device, MockLog, MOCK};

    let dir = std::env::temp_dir().join(format!("gaudium-heads-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // the slice starts and ends inside a block, and spans several ring buffers
    let (lead, n) = (BLOCK + 123, 9 * BLOCK + 777);
    let data = pattern(lead + n + 55);
    let path = dir.join("blob.bin");
    std::fs::write(&path, &data).unwrap();
    // a file whose reads come up short part of the way through the slice
    let short = dir.join("short.bin");
    std::fs::write(&short, &data[..lead + 5 * BLOCK]).unwrap();
    let map = crate::safetensors::MappedShard::open(&path).unwrap();
    let src = &map.as_bytes()[lead..lead + n];
    let (step, width) = (BLOCK / 4, 64usize);
    let want = heads_read(&data[lead..lead + n], step, width);

    let api = mock_api();
    let fresh = || {
        MOCK.with(|m| *m.borrow_mut() = MockLog::default());
        mock_device(Arc::clone(&api), 0)
    };
    for threads in [1usize, 3] {
        // the copy path, plain and sampled: the same transfers
        let dev = fresh();
        let mut plain = H2dStreamer::new(&dev, 2, 2 * BLOCK, threads).unwrap();
        plain.put(src, 0x1000).unwrap();
        let plain = plain.finish().unwrap();
        drop(dev);
        let dev = fresh();
        let mut s = H2dStreamer::new(&dev, 2, 2 * BLOCK, threads).unwrap();
        s.put(&data[..77], 0x10).unwrap(); // (the ring is part-filled when the slice arrives)
        let heads = s
            .put_sampled(src, 0x1000, step, width)
            .unwrap()
            .expect("complete");
        assert!(s.tap.is_none());
        let got: Vec<&[u8]> = heads.heads_of(src, step, width).unwrap().collect();
        assert_eq!(got, want, "copy, threads {threads}");
        assert!(heads.agrees_with(src, 16));
        let st = s.finish().unwrap();
        assert_eq!((st.bytes, st.direct_bytes), (plain.bytes + 77, 0));
        drop(dev);

        // the direct path (a plain open: the test directory may not support direct I/O):
        // head and tail from the mapping, whole blocks from the file
        let dev = fresh();
        let mut plain = H2dStreamer::new(&dev, 2, 2 * BLOCK, threads).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        plain.direct = true;
        plain.put_direct(&file, lead as u64, src, 0x1000).unwrap();
        let plain = plain.finish().unwrap();
        drop(dev);
        let dev = fresh();
        let mut s = H2dStreamer::new(&dev, 2, 2 * BLOCK, threads).unwrap();
        s.direct = true;
        s.tap = Some(ChunkHeads::new(src, step, width));
        s.put_direct(&file, lead as u64, src, 0x1000).unwrap();
        assert!(s.direct);
        let heads = s.tap.take().unwrap();
        assert!(heads.complete());
        let got: Vec<&[u8]> = heads.heads_of(src, step, width).unwrap().collect();
        assert_eq!(got, want, "direct, threads {threads}");
        let st = s.finish().unwrap();
        assert_eq!(
            (st.bytes, st.transfers, st.direct_bytes),
            (plain.bytes, plain.transfers, plain.direct_bytes)
        );
        assert_eq!(st.direct_bytes, (8 * BLOCK) as u64);
        drop(dev);

        // a direct read that fails part of the way: the rest comes from the mapping
        let dev = fresh();
        let mut s = H2dStreamer::new(&dev, 2, 2 * BLOCK, threads).unwrap();
        s.direct = true;
        s.tap = Some(ChunkHeads::new(src, step, width));
        let file = std::fs::File::open(&short).unwrap();
        s.put_direct(&file, lead as u64, src, 0x1000).unwrap();
        assert!(!s.direct);
        let heads = s.tap.take().unwrap();
        assert!(heads.complete());
        let got: Vec<&[u8]> = heads.heads_of(src, step, width).unwrap().collect();
        assert_eq!(got, want, "fallback, threads {threads}");
        let st = s.finish().unwrap();
        assert_eq!(st.bytes, n as u64);
        assert!(st.direct_bytes > 0 && st.direct_bytes < (8 * BLOCK) as u64);
        drop(dev);
    }
    drop(map);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn upload_progress_follows_confirmed_markers_across_ring_wrap() {
    use crate::synapse::device::tests::{mock_api, mock_device, MockLog, MOCK};

    MOCK.with(|m| *m.borrow_mut() = MockLog::default());
    let dev = mock_device(mock_api(), 0);
    let mut s = H2dStreamer::new(&dev, 2, 4096, 1).unwrap();
    let mut submitted = 0;
    let mut confirmed = 0;
    for bytes in [11, 17, 4096, 23] {
        s.put(&vec![0xabu8; bytes], 0x1000).unwrap();
        assert_eq!(s.progress.confirmed_bytes(), confirmed);
        s.advance().unwrap();
        confirmed = submitted;
        submitted += bytes as u64;
        assert_eq!(s.progress.confirmed_bytes(), confirmed);
    }
    assert_eq!(s.finish().unwrap().bytes, submitted);
}

#[test]
fn streamer_drain_failure_leaks_busy_buffers_and_marks_undrained() {
    use crate::synapse::device::tests::{mock_api, mock_device, MockLog, MOCK};

    let api = mock_api();

    // Case 1: `finish()` fails H2D stream sync after queueing into buffer 0; buffer 0 is
    // preserved (`host_frees == 1` only for the idle buffer 1) and all events stay unfreed.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(3, -1)];
        *m.borrow_mut() = st;
    });
    let dev1 = mock_device(Arc::clone(&api), 0);
    let mut s1 = H2dStreamer::new(&dev1, 2, 4096, 1).unwrap();
    s1.put(&[0xABu8; 128], 0x1000).unwrap();
    assert!(s1.finish().is_err());
    assert!(dev1.is_undrained());
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.host_frees, 1);
        assert_eq!(st.event_destroys, 0);
    });
    drop(dev1);

    // Case 2: dropping an un-finished streamer whose H2D drain fails preserves busy buffers
    // and events and marks the device undrained.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(3, -1)];
        *m.borrow_mut() = st;
    });
    let dev2 = mock_device(Arc::clone(&api), 0);
    let mut s2 = H2dStreamer::new(&dev2, 2, 4096, 1).unwrap();
    s2.put(&[0xCDu8; 128], 0x2000).unwrap();
    drop(s2);
    assert!(dev2.is_undrained());
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.host_frees, 1);
        assert_eq!(st.event_destroys, 0);
    });
    drop(dev2);

    // Case 3: `advance()` failing `synEventSynchronize` poisons the streamer so retrying `put`
    // refuses instead of overwriting the busy buffer; if H2D drain also fails on drop, both
    // busy buffers stay preserved.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_event_sync = Some(-1);
        st.fail_stream_sync = vec![(3, -1)];
        *m.borrow_mut() = st;
    });
    let dev3 = mock_device(Arc::clone(&api), 0);
    let mut s3 = H2dStreamer::new(&dev3, 2, 4096, 1).unwrap();
    s3.put(&[0x11u8; 4096], 0x3000).unwrap();
    s3.put(&[0x22u8; 4096], 0x4000).unwrap();
    assert!(s3.put(&[0x33u8; 64], 0x5000).is_err());
    assert_eq!(s3.progress.confirmed_bytes(), 0);
    assert!(matches!(
        s3.put(&[0x44u8; 64], 0x6000),
        Err(SynapseError::Guard(_))
    ));
    drop(s3);
    assert!(dev3.is_undrained());
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.host_frees, 0);
        assert_eq!(st.event_destroys, 0);
    });
    drop(dev3);

    // Case 4: `advance()` failure keeps `H2dStreamer` stickily poisoned across `finish()`
    // even when the final H2D stream sync itself succeeds.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_event_sync = Some(-1);
        *m.borrow_mut() = st;
    });
    let dev4 = mock_device(api, 0);
    let mut s4 = H2dStreamer::new(&dev4, 2, 4096, 1).unwrap();
    s4.put(&[0x11u8; 4096], 0x3000).unwrap();
    s4.put(&[0x22u8; 4096], 0x4000).unwrap();
    assert!(s4.put(&[0x33u8; 64], 0x5000).is_err());
    assert!(matches!(s4.finish(), Err(SynapseError::Guard(_))));
    drop(dev4);
}
