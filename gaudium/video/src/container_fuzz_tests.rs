//! Randomized, truncated, corrupt, deeply-nested, and integer-overflow-bomb differential fuzz
//! tests (>=6,500 inputs) and release `both::race` speed benchmark for the video container
//! sniffing, MP4 box/sample-table, and WebM/EBML parsers.

use std::path::Path;

#[cfg(feature = "rattle")]
use gaudium_both::both::Dice;
use crate::mp4::demux_mp4_video;
use crate::probe::{control_beside, name_of, number_of};
use crate::{demux_video, is_video_file, webm};

#[cfg(not(feature = "rattle"))]
struct Dice(u64);

#[cfg(not(feature = "rattle"))]
impl Dice {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let v = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        v ^ (v >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

fn mk_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let len = (8 + payload.len()) as u32;
    let mut out = Vec::with_capacity(len as usize);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out
}

fn mk_box64(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let len = (16 + payload.len()) as u64;
    let mut out = Vec::with_capacity(len as usize);
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(payload);
    out
}

fn mk_full_box(kind: &[u8; 4], version: u8, flags: [u8; 3], body: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(4 + body.len());
    payload.push(version);
    payload.extend_from_slice(&flags);
    payload.extend_from_slice(body);
    mk_box(kind, &payload)
}

#[derive(Clone, Copy)]
struct Mp4Spec {
    fourcc: [u8; 4],
    mdhd_v1: bool,
    mdhd_zero_dur: bool,
    ctts_ver: Option<u8>,
    use_co64: bool,
    const_stsz: bool,
    use_stss: bool,
    unsorted_stss: bool,
    use_box64: bool,
    prepend_audio_track: bool,
    prepend_unsupported_track: bool,
    n_samples: usize,
    chunk_size: usize,
}

fn build_mp4(spec: Mp4Spec) -> Vec<u8> {
    let ftyp = mk_box(b"ftyp", b"isom\x00\x00\x02\x00isommp41");
    let mut mdat_body = Vec::new();
    let mut sample_sizes = Vec::with_capacity(spec.n_samples);
    for i in 0..spec.n_samples {
        let sz = if spec.const_stsz { 12 } else { 8 + (i % 9) };
        let body_len = sz - 4;
        mdat_body.extend_from_slice(&(body_len as u32).to_be_bytes());
        mdat_body.resize(mdat_body.len() + body_len, (i as u8).wrapping_mul(37).wrapping_add(1));
        sample_sizes.push(sz as u32);
    }

    let make_moov = |base_off: u64| -> Vec<u8> {
        let mut traks = Vec::new();

        if spec.prepend_audio_track {
            let mut hdlr_body = vec![0u8; 20];
            hdlr_body[4..8].copy_from_slice(b"soun");
            let mdia = mk_box(b"mdia", &mk_full_box(b"hdlr", 0, [0; 3], &hdlr_body));
            traks.extend_from_slice(&mk_box(b"trak", &mdia));
        }

        if spec.prepend_unsupported_track {
            let mut hdlr_body = vec![0u8; 20];
            hdlr_body[4..8].copy_from_slice(b"vide");
            let mut mdhd_body = vec![0u8; 20];
            mdhd_body[8..12].copy_from_slice(&90_000u32.to_be_bytes());
            let mut entry = vec![0u8; 78];
            entry[24..26].copy_from_slice(&320u16.to_be_bytes());
            entry[26..28].copy_from_slice(&240u16.to_be_bytes());
            let av01 = mk_box(b"av01", &entry);
            let mut stsd_body = Vec::new();
            stsd_body.extend_from_slice(&1u32.to_be_bytes());
            stsd_body.extend_from_slice(&av01);
            let stbl = mk_box(b"stbl", &mk_full_box(b"stsd", 0, [0; 3], &stsd_body));
            let minf = mk_box(b"minf", &stbl);
            let mdia = mk_box(
                b"mdia",
                &[
                    mk_full_box(b"mdhd", 0, [0; 3], &mdhd_body),
                    mk_full_box(b"hdlr", 0, [0; 3], &hdlr_body),
                    minf,
                ]
                .concat(),
            );
            traks.extend_from_slice(&mk_box(b"trak", &mdia));
        }

        let mdhd = if spec.mdhd_v1 {
            let mut body = vec![0u8; 32];
            body[16..20].copy_from_slice(&90_000u32.to_be_bytes());
            let dur = if spec.mdhd_zero_dur { 0u64 } else { (spec.n_samples as u64) * 3000 };
            body[20..28].copy_from_slice(&dur.to_be_bytes());
            mk_full_box(b"mdhd", 1, [0; 3], &body)
        } else {
            let mut body = vec![0u8; 20];
            body[8..12].copy_from_slice(&90_000u32.to_be_bytes());
            let dur = if spec.mdhd_zero_dur { 0u32 } else { (spec.n_samples as u32) * 3000 };
            body[12..16].copy_from_slice(&dur.to_be_bytes());
            mk_full_box(b"mdhd", 0, [0; 3], &body)
        };

        let mut hdlr_body = vec![0u8; 20];
        hdlr_body[4..8].copy_from_slice(b"vide");
        let hdlr = mk_full_box(b"hdlr", 0, [0; 3], &hdlr_body);

        let mut entry = vec![0u8; 78];
        entry[24..26].copy_from_slice(&1280u16.to_be_bytes());
        entry[26..28].copy_from_slice(&720u16.to_be_bytes());
        match &spec.fourcc {
            b"avc1" | b"avc3" => {
                let mut avcc = vec![1, 0x64, 0, 0x28, 0xFF, 0xE1];
                let sps = b"\x67\x64\x00\x28";
                let pps = b"\x68\xEE\x3C\x80";
                avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
                avcc.extend_from_slice(sps);
                avcc.push(1);
                avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
                avcc.extend_from_slice(pps);
                entry.extend_from_slice(&mk_box(b"avcC", &avcc));
            }
            b"hvc1" | b"hev1" => {
                let mut hvcc = vec![0u8; 23];
                hvcc[0] = 1;
                hvcc[21] = 0x03;
                hvcc[22] = 4;
                for (typ, nal) in [
                    (32u8, b"\x40\x01\x0c".as_slice()),
                    (33u8, b"\x42\x01\x01".as_slice()),
                    (34u8, b"\x44\x01\xc1".as_slice()),
                    (39u8, b"\x4E\x01".as_slice()), // SEI (ignored)
                ] {
                    hvcc.push(typ | 0x80);
                    hvcc.extend_from_slice(&1u16.to_be_bytes());
                    hvcc.extend_from_slice(&(nal.len() as u16).to_be_bytes());
                    hvcc.extend_from_slice(nal);
                }
                entry.extend_from_slice(&mk_box(b"hvcC", &hvcc));
            }
            _ => {}
        }
        let codec_box = mk_box(&spec.fourcc, &entry);
        let mut stsd_body = Vec::new();
        stsd_body.extend_from_slice(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&codec_box);
        let stsd = mk_full_box(b"stsd", 0, [0; 3], &stsd_body);

        let mut stts_body = Vec::new();
        stts_body.extend_from_slice(&2u32.to_be_bytes());
        stts_body.extend_from_slice(&0u32.to_be_bytes()); // 0-count entry
        stts_body.extend_from_slice(&1000u32.to_be_bytes());
        stts_body.extend_from_slice(&(spec.n_samples as u32).to_be_bytes());
        stts_body.extend_from_slice(&3000u32.to_be_bytes());
        let stts = mk_full_box(b"stts", 0, [0; 3], &stts_body);

        let mut stbl_payload = Vec::new();
        stbl_payload.extend_from_slice(&stsd);
        stbl_payload.extend_from_slice(&stts);

        if let Some(ver) = spec.ctts_ver {
            let mut ctts_body = Vec::new();
            let half = (spec.n_samples / 2) as u32;
            ctts_body.extend_from_slice(&1u32.to_be_bytes());
            ctts_body.extend_from_slice(&half.to_be_bytes());
            let off: u32 = if ver == 1 { (-1500i32) as u32 } else { 1500u32 };
            ctts_body.extend_from_slice(&off.to_be_bytes());
            stbl_payload.extend_from_slice(&mk_full_box(b"ctts", ver, [0; 3], &ctts_body));
        }

        if spec.use_stss {
            let mut stss_body = Vec::new();
            let mut syncs: Vec<u32> = (0..spec.n_samples).step_by(5).map(|i| (i + 1) as u32).collect();
            if spec.unsorted_stss {
                syncs.reverse();
            }
            stss_body.extend_from_slice(&(syncs.len() as u32).to_be_bytes());
            for s in syncs {
                stss_body.extend_from_slice(&s.to_be_bytes());
            }
            stbl_payload.extend_from_slice(&mk_full_box(b"stss", 0, [0; 3], &stss_body));
        }

        let spc = spec.chunk_size.max(1);
        let n_chunks = spec.n_samples.div_ceil(spc).max(1);
        let mut stsc_body = Vec::new();
        stsc_body.extend_from_slice(&1u32.to_be_bytes());
        stsc_body.extend_from_slice(&1u32.to_be_bytes());
        stsc_body.extend_from_slice(&(spc as u32).to_be_bytes());
        stsc_body.extend_from_slice(&1u32.to_be_bytes());
        stbl_payload.extend_from_slice(&mk_full_box(b"stsc", 0, [0; 3], &stsc_body));

        let mut stsz_body = Vec::new();
        if spec.const_stsz {
            stsz_body.extend_from_slice(&12u32.to_be_bytes());
            stsz_body.extend_from_slice(&(spec.n_samples as u32).to_be_bytes());
        } else {
            stsz_body.extend_from_slice(&0u32.to_be_bytes());
            stsz_body.extend_from_slice(&(spec.n_samples as u32).to_be_bytes());
            for sz in &sample_sizes {
                stsz_body.extend_from_slice(&sz.to_be_bytes());
            }
        }
        stbl_payload.extend_from_slice(&mk_full_box(b"stsz", 0, [0; 3], &stsz_body));

        let mut chunk_offs = Vec::with_capacity(n_chunks);
        let mut acc = 0u64;
        for c in 0..n_chunks {
            chunk_offs.push(base_off + acc);
            let start = c * spc;
            let end = (start + spc).min(spec.n_samples);
            for &sz in &sample_sizes[start..end] {
                acc += u64::from(sz);
            }
        }
        if spec.use_co64 {
            let mut co64_body = Vec::new();
            co64_body.extend_from_slice(&(chunk_offs.len() as u32).to_be_bytes());
            for off in chunk_offs {
                co64_body.extend_from_slice(&off.to_be_bytes());
            }
            stbl_payload.extend_from_slice(&mk_full_box(b"co64", 0, [0; 3], &co64_body));
        } else {
            let mut stco_body = Vec::new();
            stco_body.extend_from_slice(&(chunk_offs.len() as u32).to_be_bytes());
            for off in chunk_offs {
                stco_body.extend_from_slice(&(off as u32).to_be_bytes());
            }
            stbl_payload.extend_from_slice(&mk_full_box(b"stco", 0, [0; 3], &stco_body));
        }

        let stbl = if spec.use_box64 { mk_box64(b"stbl", &stbl_payload) } else { mk_box(b"stbl", &stbl_payload) };
        let minf = mk_box(b"minf", &stbl);
        let mdia = mk_box(b"mdia", &[mdhd, hdlr, minf].concat());
        let mut tkhd_body = vec![0u8; 36];
        for v in [0u32, 1 << 16, 0, (1u32 << 16).wrapping_neg(), 0, 0, 0, 0, 1 << 30] {
            tkhd_body.extend_from_slice(&v.to_be_bytes());
        }
        let tkhd = mk_full_box(b"tkhd", 0, [0, 0, 3], &tkhd_body);
        traks.extend_from_slice(&mk_box(b"trak", &[tkhd, mdia].concat()));
        if spec.use_box64 { mk_box64(b"moov", &traks) } else { mk_box(b"moov", &traks) }
    };

    let dummy = make_moov(0);
    let mdat = if spec.use_box64 { mk_box64(b"mdat", &mdat_body) } else { mk_box(b"mdat", &mdat_body) };
    let mdat_hdr = if spec.use_box64 { 16 } else { 8 };
    let moov = make_moov((ftyp.len() + dummy.len() + mdat_hdr) as u64);
    [ftyp, moov, mdat].concat()
}

fn ebml_id(id: u32) -> Vec<u8> {
    id.to_be_bytes().into_iter().skip_while(|&b| b == 0).collect()
}

fn ebml_el(id: u32, body: &[u8]) -> Vec<u8> {
    let mut v = ebml_id(id);
    if body.len() < 127 {
        v.push(0x80 | (body.len() as u8));
    } else {
        v.extend((body.len() as u64 | (1u64 << 56)).to_be_bytes());
    }
    v.extend_from_slice(body);
    v
}

fn ebml_open(id: u32, body: &[u8]) -> Vec<u8> {
    let mut v = ebml_id(id);
    v.push(0xff);
    v.extend_from_slice(body);
    v
}

fn build_webm(codec_id: &[u8], codec_private: &[u8], n_clusters: usize, per_cluster: usize, open_clusters: bool) -> Vec<u8> {
    let video = [ebml_el(0xb0, &640u16.to_be_bytes()), ebml_el(0xba, &360u16.to_be_bytes())].concat();
    let mut te = [
        ebml_el(0xd7, &[1]),
        ebml_el(0x83, &[1]),
        ebml_el(0x86, codec_id),
        ebml_el(0xe0, &video),
    ]
    .concat();
    if !codec_private.is_empty() {
        te.extend_from_slice(&ebml_el(0x63a2, codec_private));
    }
    let audio = ebml_el(
        0xae,
        &[ebml_el(0xd7, &[2]), ebml_el(0x83, &[2]), ebml_el(0x86, b"A_OPUS")].concat(),
    );
    let tracks = ebml_el(0x1654_ae6b, &[audio, ebml_el(0xae, &te)].concat());
    let info = ebml_el(0x1549_a966, &ebml_el(0x2a_d7b1, &1_000_000u32.to_be_bytes()));

    let mut seg = Vec::new();
    seg.extend_from_slice(&info);
    seg.extend_from_slice(&tracks);
    for c in 0..n_clusters {
        let mut body = ebml_el(0xe7, &((c as u32 * 400).to_be_bytes()));
        for f in 0..per_cluster {
            let rel = (f as i16) * 40;
            if f % 4 == 3 {
                let mut blk = vec![0x81];
                blk.extend_from_slice(&rel.to_be_bytes());
                blk.push(0);
                blk.extend_from_slice(&[0xaa, 0xbb, f as u8, c as u8]);
                let mut grp = ebml_el(0xa1, &blk);
                if f % 8 == 3 {
                    grp.extend_from_slice(&ebml_el(0xfb, &[0xd8]));
                }
                body.extend_from_slice(&ebml_el(0xa0, &grp));
            } else {
                let mut sb = vec![0x81];
                sb.extend_from_slice(&rel.to_be_bytes());
                sb.push(if f == 0 { 0x80 } else { 0x00 });
                if f == per_cluster - 1 && c % 3 == 2 {
                    // 0-byte block (must be counted in raw samples and filtered out)
                } else {
                    sb.extend_from_slice(&[0x11, 0x22, 0x33, (c ^ f) as u8]);
                }
                body.extend_from_slice(&ebml_el(0xa3, &sb));
            }
        }
        if open_clusters {
            seg.extend_from_slice(&ebml_open(0x1f43_b675, &body));
        } else {
            seg.extend_from_slice(&ebml_el(0x1f43_b675, &body));
        }
    }
    [ebml_el(0x1a45_dfa3, &[0x42, 0x86, 0x81, 0x01]), ebml_open(0x1853_8067, &seg)].concat()
}

fn mutate(dice: &mut Dice, src: &[u8]) -> Vec<u8> {
    let mut buf = src.to_vec();
    match dice.below(6) {
        0 if !buf.is_empty() => {
            let cut = dice.below(buf.len());
            buf.truncate(cut);
        }
        1 if !buf.is_empty() => {
            let flips = 1 + dice.below(4);
            for _ in 0..flips {
                let i = dice.below(buf.len());
                buf[i] ^= 1u8 << (dice.next() & 7);
            }
        }
        2 if !buf.is_empty() => {
            let i = dice.below(buf.len());
            let special = [0x00, 0x01, 0x04, 0x07, 0x08, 0x0f, 0x10, 0x7f, 0x80, 0xff];
            buf[i] = special[dice.below(special.len())];
        }
        3 if buf.len() >= 4 => {
            let i = dice.below(buf.len() - 3);
            let bomb = match dice.below(4) {
                0 => 0u32,
                1 => 1u32,
                2 => 2_000_005u32,
                _ => u32::MAX,
            };
            buf[i..i + 4].copy_from_slice(&bomb.to_be_bytes());
        }
        4 => {
            let extra = dice.below(16);
            buf.extend_from_slice(&dice.bytes(extra));
        }
        _ if buf.len() >= 8 => {
            let a = dice.below(buf.len() - 4);
            let b = dice.below(buf.len() - 4);
            for k in 0..4 {
                buf.swap(a + k, b + k);
            }
        }
        _ => {}
    }
    buf
}

#[test]
fn fuzz_sniff_and_probe_paths_differential() {
    let mut dice = Dice(0x51a7_c0de_0001);
    let brands: [&[u8; 4]; 10] = [
        b"isom", b"mp41", b"mp42", b"avc1", b"qt  ", b"avif", b"avis", b"heic", b"heix", b"mif1",
    ];
    for i in 0..1_000usize {
        let buf = match i % 5 {
            0 => {
                let n = dice.below(32);
                dice.bytes(n)
            }
            1 => {
                let mut v = dice.bytes(16);
                v[4..8].copy_from_slice(b"ftyp");
                v[8..12].copy_from_slice(brands[dice.below(brands.len())]);
                let cut = dice.below(17);
                v.truncate(cut);
                v
            }
            2 => {
                let mut v = vec![0x1a, 0x45, 0xdf, 0xa3];
                let extra = dice.below(16);
                v.extend_from_slice(&dice.bytes(extra));
                let cut = dice.below(v.len() + 1);
                v.truncate(cut);
                v
            }
            3 => {
                let mut v = vec![0, 0, 0, 20, b'f', b't', b'y', b'p'];
                v.extend_from_slice(&dice.bytes(8));
                v
            }
            _ => {
                let len = 4 + dice.below(12);
                let mut v = dice.bytes(len);
                if v.len() >= 4 && dice.below(2) == 0 {
                    v[0] = 0x1a;
                }
                v
            }
        };
        let _ = is_video_file(&buf);
    }

    let fixed_cards = [
        "",
        "/dev/accel/accel",
        "/dev/accel/accel0",
        "/dev/accel/accel12",
        "/dev/accel/accel999999999999",
        "/dev/accel/accel0a",
        "/dev/accel/accel_controlD0",
        "/dev/hl",
        "/dev/hl0",
        "/dev/hl7",
        "/dev/hl7x",
        "/dev/null",
    ];
    for c in fixed_cards {
        let _ = control_beside(c);
        let _ = number_of(Path::new(c));
    }

    let fixed_nums = [
        "",
        "0",
        "+0",
        "4294967295",
        "4294967296",
        " 7\n",
        "\t+12\r",
        "\x0b3\x0c",
        "\u{00a0}5",
        "-1",
        "12a",
        "+",
        "scan:/tmp/a",
    ];
    for s in fixed_nums {
        let _ = name_of(None, Some(s.to_string()));
        let _ = name_of(Some(s.to_string()), Some("3".to_string()));
    }

    let prefixes = ["/dev/accel/accel", "/dev/hl", "/dev/accel/accel_controlD", "/tmp/x_controlD", "foo_controlD1_controlD", ""];
    for i in 0..500usize {
        let p = prefixes[dice.below(prefixes.len())];
        let mut s = String::from(p);
        let tail_len = dice.below(14);
        for _ in 0..tail_len {
            let pool = b"0123456789+- \t\n\r\x0b\x0caZ_/D";
            s.push(pool[dice.below(pool.len())] as char);
        }
        let _ = control_beside(&s);
        let _ = number_of(Path::new(&s));
        let _ = name_of(None, Some(s));
        if i % 10 == 0 {
            let _ = number_of(Path::new(&format!("a_controlD{}", dice.next() as u32)));
        }
    }
}

#[test]
fn fuzz_mp4_containers_and_bombs_differential() {
    let corpus = vec![
        build_mp4(Mp4Spec {
            fourcc: *b"avc1",
            mdhd_v1: false,
            mdhd_zero_dur: false,
            ctts_ver: Some(0),
            use_co64: false,
            const_stsz: false,
            use_stss: true,
            unsorted_stss: false,
            use_box64: false,
            prepend_audio_track: true,
            prepend_unsupported_track: false,
            n_samples: 12,
            chunk_size: 4,
        }),
        build_mp4(Mp4Spec {
            fourcc: *b"avc3",
            mdhd_v1: true,
            mdhd_zero_dur: true,
            ctts_ver: Some(1),
            use_co64: true,
            const_stsz: true,
            use_stss: true,
            unsorted_stss: true,
            use_box64: true,
            prepend_audio_track: false,
            prepend_unsupported_track: true,
            n_samples: 9,
            chunk_size: 3,
        }),
        build_mp4(Mp4Spec {
            fourcc: *b"hvc1",
            mdhd_v1: false,
            mdhd_zero_dur: false,
            ctts_ver: None,
            use_co64: false,
            const_stsz: false,
            use_stss: false,
            unsorted_stss: false,
            use_box64: false,
            prepend_audio_track: false,
            prepend_unsupported_track: false,
            n_samples: 6,
            chunk_size: 2,
        }),
        build_mp4(Mp4Spec {
            fourcc: *b"hev1",
            mdhd_v1: true,
            mdhd_zero_dur: false,
            ctts_ver: Some(1),
            use_co64: true,
            const_stsz: false,
            use_stss: true,
            unsorted_stss: false,
            use_box64: false,
            prepend_audio_track: true,
            prepend_unsupported_track: false,
            n_samples: 0,
            chunk_size: 1,
        }),
        build_mp4(Mp4Spec {
            fourcc: *b"vp09",
            mdhd_v1: false,
            mdhd_zero_dur: false,
            ctts_ver: None,
            use_co64: false,
            const_stsz: true,
            use_stss: false,
            unsorted_stss: false,
            use_box64: false,
            prepend_audio_track: false,
            prepend_unsupported_track: false,
            n_samples: 5,
            chunk_size: 5,
        }),
        // Large sample table (> 8192 samples) to explicitly exercise two-pass `STATUS_NEED_ROOM`
        // buffer resizing in `run_demux_with`.
        build_mp4(Mp4Spec {
            fourcc: *b"avc1",
            mdhd_v1: false,
            mdhd_zero_dur: false,
            ctts_ver: Some(0),
            use_co64: false,
            const_stsz: true,
            use_stss: true,
            unsorted_stss: false,
            use_box64: false,
            prepend_audio_track: false,
            prepend_unsupported_track: false,
            n_samples: 9_000,
            chunk_size: 100,
        }),
    ];

    for c in &corpus {
        let track = demux_mp4_video(c).expect("valid synthetic corpus mp4");
        for i in 0..track.samples.len() {
            assert!(track.sample(i, c).is_ok());
        }
    }

    let mut dice = Dice(0x4d50_3400_0002);

    // 1,500 mutated / truncated / bit-flipped corpus files
    for _ in 0..1_500 {
        let base = &corpus[dice.below(corpus.len())];
        let mutated = mutate(&mut dice, base);
        if let Ok(t) = demux_mp4_video(&mutated) {
            for i in 0..t.samples.len() {
                assert!(t.sample(i, &mutated).is_ok());
            }
        }
    }

    // 500 deeply-nested and raw/random box streams
    let kinds = [b"ftyp", b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"stsz", b"stts", b"ctts", b"stss", b"stco", b"co64", b"stsc", b"mdat", b"free"];
    for i in 0..500usize {
        let mut buf = Vec::new();
        if i < 100 {
            // Deeply nested valid boxes (depth 1..64)
            let depth = 1 + (i % 64);
            let mut inner = mk_box(b"free", &[1, 2, 3, 4]);
            for d in 0..depth {
                let k = kinds[d % 6];
                inner = mk_box(k, &inner);
            }
            buf = inner;
        } else {
            let n_boxes = 1 + dice.below(5);
            for _ in 0..n_boxes {
                let k = kinds[dice.below(kinds.len())];
                let mode = dice.below(5);
                if mode == 0 {
                    buf.extend_from_slice(&0u32.to_be_bytes());
                    buf.extend_from_slice(k);
                    let extra = dice.below(24);
                    buf.extend_from_slice(&dice.bytes(extra));
                } else if mode == 1 {
                    let large = match dice.below(4) {
                        0 => 0u64,
                        1 => 15u64,
                        2 => 16u64,
                        _ => u64::MAX,
                    };
                    buf.extend_from_slice(&1u32.to_be_bytes());
                    buf.extend_from_slice(k);
                    buf.extend_from_slice(&large.to_be_bytes());
                    let extra = dice.below(16);
                    buf.extend_from_slice(&dice.bytes(extra));
                } else if mode == 2 {
                    let sz = dice.below(12) as u32;
                    buf.extend_from_slice(&sz.to_be_bytes());
                    buf.extend_from_slice(k);
                } else {
                    let plen = dice.below(40);
                    buf.extend_from_slice(&mk_box(k, &dice.bytes(plen)));
                }
            }
        }
        let _ = demux_mp4_video(&buf);
    }

    // 500 targeted integer-overflow & table-bomb inputs
    let base_avc = &corpus[0];
    let base_co64 = &corpus[1];
    for i in 0..500usize {
        let mut b = if i % 2 == 0 { base_avc.clone() } else { base_co64.clone() };
        match i % 10 {
            0 => {
                // stsz sample_count bomb
                if let Some(p) = b.windows(4).position(|w| w == b"stsz") {
                    if p + 16 <= b.len() {
                        b[p + 12..p + 16].copy_from_slice(&2_000_001u32.to_be_bytes());
                    }
                }
            }
            1 => {
                // stts count overflow bomb
                if let Some(p) = b.windows(4).position(|w| w == b"stts") {
                    if p + 20 <= b.len() {
                        b[p + 12..p + 16].copy_from_slice(&2_000_001u32.to_be_bytes());
                    }
                }
            }
            2 => {
                // stts DTS huge delta -> i64 overflow (and optionally combined with OOB chunk)
                if let Some(p) = b.windows(4).position(|w| w == b"stts") {
                    if p + 24 <= b.len() {
                        b[p + 16..p + 20].copy_from_slice(&u32::MAX.to_be_bytes());
                    }
                }
            }
            3 => {
                // ctts count overflow bomb
                if let Some(p) = b.windows(4).position(|w| w == b"ctts") {
                    if p + 16 <= b.len() {
                        b[p + 12..p + 16].copy_from_slice(&u32::MAX.to_be_bytes());
                    }
                }
            }
            4 => {
                // stsc first_chunk = 0 or spc = 0 or spc = u32::MAX
                if let Some(p) = b.windows(4).position(|w| w == b"stsc") {
                    if p + 24 <= b.len() {
                        let off = match i % 30 {
                            4 => p + 12,
                            14 => p + 16,
                            _ => p + 8,
                        };
                        let val: u32 = if i % 20 == 4 { 0 } else { u32::MAX };
                        b[off..off + 4].copy_from_slice(&val.to_be_bytes());
                    }
                }
            }
            5 => {
                // stco/co64 chunk offset overflow / OOB
                let tag = if i % 2 == 0 { b"stco" } else { b"co64" };
                if let Some(p) = b.windows(4).position(|w| w == tag) {
                    if p + 16 <= b.len() {
                        b[p + 12..p + 16].copy_from_slice(&u32::MAX.to_be_bytes());
                    }
                }
            }
            6 => {
                // stss count bomb or truncated
                if let Some(p) = b.windows(4).position(|w| w == b"stss") {
                    if p + 12 <= b.len() {
                        b[p + 8..p + 12].copy_from_slice(&2_000_005u32.to_be_bytes());
                    }
                }
            }
            7 => {
                // mdhd bad version / truncated
                if let Some(p) = b.windows(4).position(|w| w == b"mdhd") {
                    if p + 5 <= b.len() {
                        b[p + 4] = (i % 4) as u8;
                    }
                }
            }
            8 => {
                // avcC / hvcC corrupt parameter count
                if let Some(p) = b.windows(4).position(|w| w == b"avcC" || w == b"hvcC") {
                    let target = p + 4 + dice.below((b.len() - p - 4).clamp(1, 24));
                    if target < b.len() {
                        b[target] = 0xff;
                    }
                }
            }
            _ => {
                // Random byte splice into stbl region
                if let Some(p) = b.windows(4).position(|w| w == b"stbl") {
                    let target = p + dice.below((b.len() - p).max(1));
                    b[target] ^= 0xff;
                }
            }
        }
        let _ = demux_mp4_video(&b);
    }
}

#[test]
fn fuzz_webm_ebml_and_bombs_differential() {
    let mut avcc = vec![1, 0x64, 0, 0x28, 0xFF, 0xE1, 0, 4, 0x67, 0x64, 0x00, 0x28, 1, 0, 4, 0x68, 0xee, 0x3c, 0x80];
    let mut hvcc = vec![0u8; 23];
    hvcc[0] = 1;
    hvcc[21] = 0x03;
    hvcc[22] = 3;
    for (typ, nal) in [(32u8, b"\x40\x01".as_slice()), (33u8, b"\x42\x01".as_slice()), (34u8, b"\x44\x01".as_slice())] {
        hvcc.push(typ | 0x80);
        hvcc.extend_from_slice(&1u16.to_be_bytes());
        hvcc.extend_from_slice(&(nal.len() as u16).to_be_bytes());
        hvcc.extend_from_slice(nal);
    }

    let corpus = vec![
        build_webm(b"V_VP9", &[], 3, 5, false),
        build_webm(b"V_VP9\0\0", &[], 4, 6, true),
        build_webm(b"V_MPEG4/ISO/AVC", &avcc, 2, 4, false),
        build_webm(b"V_MPEGH/ISO/HEVC", &hvcc, 2, 4, true),
    ];
    avcc.clear();
    let _ = avcc;

    for c in &corpus {
        let track = demux_video(c).expect("valid synthetic corpus webm");
        for i in 0..track.samples.len() {
            assert!(track.sample(i, c).is_ok());
        }
    }

    // Exercise WebM two-pass `STATUS_NEED_ROOM` resize (> 8192 frames) directly.
    let big_webm = build_webm(b"V_VP9", &[], 100, 90, true);
    let big_track = webm::demux(&big_webm).expect("valid large webm");
    assert!(big_track.samples.len() > 8_500);

    let mut dice = Dice(0x5745_424d_0003);

    // 1,500 mutated / truncated / bit-flipped WebM files
    for _ in 0..1_500 {
        let base = &corpus[dice.below(corpus.len())];
        let mutated = mutate(&mut dice, base);
        if let Ok(t) = webm::demux(&mutated) {
            for i in 0..t.samples.len() {
                assert!(t.sample(i, &mutated).is_ok());
            }
        }
    }

    // 500 random & deeply nested EBML / vint streams
    for i in 0..500usize {
        let mut buf = ebml_el(0x1a45_dfa3, &[]);
        if i < 100 {
            // Deeply nested EBML elements inside segment (depth 1..48)
            let mut inner = ebml_el(0xa3, &[0x81, 0, 0, 0x80, 1, 2]);
            for d in 0..(1 + (i % 48)) {
                let id = match d % 4 {
                    0 => 0x1f43_b675,
                    1 => 0xa0,
                    2 => 0x1654_ae6b,
                    _ => 0xae,
                };
                inner = ebml_el(id, &inner);
            }
            buf.extend_from_slice(&ebml_open(0x1853_8067, &inner));
        } else {
            let n = dice.below(96);
            buf.extend_from_slice(&ebml_open(0x1853_8067, &dice.bytes(n)));
        }
        let _ = webm::demux(&buf);
    }

    // 500 targeted EBML vint / timestamp / codec / lacing / truncation bombs
    for i in 0..500usize {
        let seg = match i % 10 {
            0 => {
                // Unknown codec with invalid UTF-8 + NULs
                let mut cid = vec![0xff, 0xfe, b'V', b'_', b'X', 0x80, 0, 0];
                cid.extend(std::iter::repeat_n(b'A', i % 50));
                cid.push(0);
                let te = ebml_el(0xae, &[ebml_el(0xd7, &[1]), ebml_el(0x83, &[1]), ebml_el(0x86, &cid)].concat());
                ebml_el(0x1654_ae6b, &te)
            }
            1 => {
                // Huge tick_ns = u64::MAX + negative and positive relative timestamps
                let info = ebml_el(0x1549_a966, &ebml_el(0x2a_d7b1, &u64::MAX.to_be_bytes()));
                let te = ebml_el(0xae, &[ebml_el(0xd7, &[1]), ebml_el(0x83, &[1]), ebml_el(0x86, b"V_VP9")].concat());
                let tracks = ebml_el(0x1654_ae6b, &te);
                let ctime = ebml_el(0xe7, &u64::MAX.to_be_bytes());
                let sb1 = ebml_el(0xa3, &[0x81, 0x80, 0x00, 0x80, 1, 2]);
                let sb2 = ebml_el(0xa3, &[0x81, 0x7f, 0xff, 0x00, 3, 4]);
                [info, tracks, ebml_open(0x1f43_b675, &[ctime, sb1, sb2].concat())].concat()
            }
            2 => {
                // tick_ns = 0 (must clamp to 1) + zero-size block + truncated tail < 12 bytes
                let info = ebml_el(0x1549_a966, &ebml_el(0x2a_d7b1, &[0]));
                let te = ebml_el(0xae, &[ebml_el(0xd7, &[1]), ebml_el(0x83, &[1]), ebml_el(0x86, b"V_VP9")].concat());
                let tracks = ebml_el(0x1654_ae6b, &te);
                let sb0 = ebml_el(0xa3, &[0x81, 0, 0, 0x80]); // 0-byte payload
                let sb1 = ebml_el(0xa3, &[0x81, 0, 10, 0x80, 9]);
                let mut v = [info, tracks, ebml_open(0x1f43_b675, &[sb0, sb1].concat())].concat();
                v.extend_from_slice(&[0x1f, 0x43, 0xb6]); // broken head (< 12 bytes)
                v
            }
            3 => {
                // 9-byte uint (too wide)
                ebml_el(0x1549_a966, &ebml_el(0x2a_d7b1, &[1; 9]))
            }
            4 => {
                // ENCODINGS element on video track
                let te = ebml_el(0xae, &[ebml_el(0xd7, &[1]), ebml_el(0x83, &[1]), ebml_el(0x86, b"V_VP9"), ebml_el(0x6d80, &[0])].concat());
                ebml_el(0x1654_ae6b, &te)
            }
            5 => {
                // Frames before tracks
                ebml_open(0x1f43_b675, &ebml_el(0xa3, &[0x81, 0, 0, 0x80, 1]))
            }
            6 => {
                // Lacing bits set (0x02, 0x04, 0x06)
                let te = ebml_el(0xae, &[ebml_el(0xd7, &[1]), ebml_el(0x83, &[1]), ebml_el(0x86, b"V_VP9")].concat());
                let flags = ((i % 3) as u8 + 1) << 1;
                [ebml_el(0x1654_ae6b, &te), ebml_el(0x1f43_b675, &ebml_el(0xa3, &[0x81, 0, 0, flags, 1, 2]))].concat()
            }
            7 => {
                // Huge vint size (2^56 - 2) in element header
                let mut v = ebml_id(0x1f43_b675);
                v.extend_from_slice(&[0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xfe]);
                v.extend_from_slice(&[0xa3, 0x85, 0x81, 0, 0, 0x80, 7]);
                v
            }
            8 => {
                // First track refused (AV1), second track valid (VP9)
                let t1 = ebml_el(0xae, &[ebml_el(0xd7, &[1]), ebml_el(0x83, &[1]), ebml_el(0x86, b"V_AV1")].concat());
                let t2 = ebml_el(0xae, &[ebml_el(0xd7, &[2]), ebml_el(0x83, &[1]), ebml_el(0x86, b"V_VP9")].concat());
                let cl = ebml_el(0x1f43_b675, &ebml_el(0xa3, &[0x82, 0, 0, 0x80, 5, 6]));
                [ebml_el(0x1654_ae6b, &[t1, t2].concat()), cl].concat()
            }
            _ => {
                // Leading 0x00 vint / huge width & height > u32::MAX
                let video = [ebml_el(0xb0, &u64::MAX.to_be_bytes()), ebml_el(0xba, &u64::MAX.to_be_bytes())].concat();
                let te = ebml_el(0xae, &[ebml_el(0xd7, &[1]), ebml_el(0x83, &[1]), ebml_el(0x86, b"V_VP9"), ebml_el(0xe0, &video)].concat());
                let bad_blk = ebml_el(0xa3, &[0x00, 0x81, 0, 0, 0x80, 1]);
                [ebml_el(0x1654_ae6b, &te), ebml_el(0x1f43_b675, &bad_blk)].concat()
            }
        };
        let file = [ebml_el(0x1a45_dfa3, &[]), ebml_open(0x1853_8067, &seg)].concat();
        let _ = webm::demux(&file);
    }
}

#[cfg(feature = "rattle")]
#[test]
#[ignore = "speed benchmark"]
fn rattle_video_speed_race() {
    use std::hint::black_box;
    use gaudium_both::both::race;
    use crate::container_rattle::{demux_mp4_in_rattle, demux_webm_in_rattle};
    use gaudium_pictures::image::decode::video_file::is_video_file_in_rust;
    use crate::mp4::demux_mp4_video_in_rust;
    use crate::webm::demux_in_rust;
    use gaudium_rattle::video::probe as rprobe;

    let mp4_60 = build_mp4(Mp4Spec {
        fourcc: *b"avc1",
        mdhd_v1: false,
        mdhd_zero_dur: false,
        ctts_ver: Some(0),
        use_co64: false,
        const_stsz: false,
        use_stss: true,
        unsorted_stss: false,
        use_box64: false,
        prepend_audio_track: true,
        prepend_unsupported_track: false,
        n_samples: 60,
        chunk_size: 10,
    });
    let mp4_1000 = build_mp4(Mp4Spec {
        fourcc: *b"avc1",
        mdhd_v1: false,
        mdhd_zero_dur: false,
        ctts_ver: Some(1),
        use_co64: false,
        const_stsz: false,
        use_stss: true,
        unsorted_stss: false,
        use_box64: false,
        prepend_audio_track: true,
        prepend_unsupported_track: false,
        n_samples: 1_000,
        chunk_size: 25,
    });
    let mp4_hevc_500 = build_mp4(Mp4Spec {
        fourcc: *b"hvc1",
        mdhd_v1: true,
        mdhd_zero_dur: false,
        ctts_ver: Some(0),
        use_co64: true,
        const_stsz: false,
        use_stss: true,
        unsorted_stss: false,
        use_box64: false,
        prepend_audio_track: false,
        prepend_unsupported_track: false,
        n_samples: 500,
        chunk_size: 20,
    });
    let webm_200 = build_webm(b"V_VP9", &[], 10, 20, false);
    let avcc = vec![1, 0x64, 0, 0x28, 0xFF, 0xE1, 0, 4, 0x67, 0x64, 0x00, 0x28, 1, 0, 4, 0x68, 0xee, 0x3c, 0x80];
    let webm_1000 = build_webm(b"V_MPEG4/ISO/AVC", &avcc, 20, 50, true);

    println!("| benchmark | bytes | Rust | Rattle | Rattle/Rust |");
    println!("|---|---:|---:|---:|---:|");

    race(
        "sniff+demux mp4 60 frames",
        mp4_60.len(),
        || {
            assert!(is_video_file_in_rust(black_box(&mp4_60)));
            black_box(demux_mp4_video_in_rust(black_box(&mp4_60)).unwrap());
        },
        || {
            assert_eq!(rprobe::sniff(black_box(&mp4_60)), rprobe::ContainerKind::Mp4);
            black_box(demux_mp4_in_rattle(black_box(&mp4_60)).unwrap());
        },
    );
    race(
        "sniff+demux webm 200 frames",
        webm_200.len(),
        || {
            assert!(is_video_file_in_rust(black_box(&webm_200)));
            black_box(demux_in_rust(black_box(&webm_200)).unwrap());
        },
        || {
            assert_eq!(rprobe::sniff(black_box(&webm_200)), rprobe::ContainerKind::Webm);
            black_box(demux_webm_in_rattle(black_box(&webm_200)).unwrap());
        },
    );
    let card = "/dev/accel/accel12";
    let ctrl = "accel_controlD12";
    race(
        "probe control_beside+num",
        card.len() + ctrl.len(),
        || {
            black_box(crate::probe::control_beside_in_rust(black_box(card)));
            black_box(crate::probe::number_of_in_rust(black_box(ctrl)));
        },
        || {
            let b = rprobe::control_beside(black_box(card.as_bytes())).map(|(p, d)| {
                std::path::PathBuf::from(format!("{}_controlD{}", &card[..p], &card[p..p + d]))
            });
            black_box(b);
            black_box(rprobe::control_number(black_box(ctrl.as_bytes())));
        },
    );
    race(
        "mp4 h264 60 frames",
        mp4_60.len(),
        || { black_box(demux_mp4_video_in_rust(black_box(&mp4_60)).unwrap()); },
        || { black_box(demux_mp4_in_rattle(black_box(&mp4_60)).unwrap()); },
    );
    race(
        "mp4 h264 1000 frames",
        mp4_1000.len(),
        || { black_box(demux_mp4_video_in_rust(black_box(&mp4_1000)).unwrap()); },
        || { black_box(demux_mp4_in_rattle(black_box(&mp4_1000)).unwrap()); },
    );
    race(
        "mp4 hevc co64 500 frames",
        mp4_hevc_500.len(),
        || { black_box(demux_mp4_video_in_rust(black_box(&mp4_hevc_500)).unwrap()); },
        || { black_box(demux_mp4_in_rattle(black_box(&mp4_hevc_500)).unwrap()); },
    );
    race(
        "webm vp9 200 frames",
        webm_200.len(),
        || { black_box(demux_in_rust(black_box(&webm_200)).unwrap()); },
        || { black_box(demux_webm_in_rattle(black_box(&webm_200)).unwrap()); },
    );
    race(
        "webm h264 1000 frames",
        webm_1000.len(),
        || { black_box(demux_in_rust(black_box(&webm_1000)).unwrap()); },
        || { black_box(demux_webm_in_rattle(black_box(&webm_1000)).unwrap()); },
    );
}
