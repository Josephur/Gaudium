//! Host tests of the GGUF reader: synthetic files built here, truncated and hostile inputs,
//! split models, the store adapter.

use super::adapter::{self, Scale, ViewSpec};
use super::dequant;
use super::*;
use crate::safetensors::SafetensorsStore;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// Builds GGUF files in memory.
pub(crate) struct Builder {
    pub version: u32,
    pub alignment: Option<u64>,
    kv: Vec<u8>,
    nkv: u64,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

pub(crate) fn put_str(out: &mut Vec<u8>, s: &[u8]) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s);
}

impl Builder {
    pub fn new() -> Self {
        Self {
            version: 3,
            alignment: None,
            kv: Vec::new(),
            nkv: 0,
            tensors: Vec::new(),
        }
    }
    /// A key with a raw value of type `t`.
    pub fn kv_raw(&mut self, key: &str, t: u32, val: &[u8]) -> &mut Self {
        put_str(&mut self.kv, key.as_bytes());
        self.kv.extend_from_slice(&t.to_le_bytes());
        self.kv.extend_from_slice(val);
        self.nkv += 1;
        self
    }
    pub fn kv_u32(&mut self, key: &str, x: u32) -> &mut Self {
        self.kv_raw(key, 4, &x.to_le_bytes())
    }
    pub fn kv_str(&mut self, key: &str, s: &str) -> &mut Self {
        let mut v = Vec::new();
        put_str(&mut v, s.as_bytes());
        self.kv_raw(key, 8, &v)
    }
    pub fn kv_str_array(&mut self, key: &str, items: &[&str]) -> &mut Self {
        let mut v = 8u32.to_le_bytes().to_vec();
        v.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for s in items {
            put_str(&mut v, s.as_bytes());
        }
        self.kv_raw(key, 9, &v)
    }
    pub fn tensor(&mut self, name: &str, dims: &[u64], ty: GgmlType, data: Vec<u8>) -> &mut Self {
        self.tensors
            .push((name.to_owned(), dims.to_vec(), ty.id(), data));
        self
    }
    pub fn build(&self) -> Vec<u8> {
        let align = self.alignment.unwrap_or(32) as usize;
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        let extra = self.alignment.is_some() as u64;
        out.extend_from_slice(&(self.nkv + extra).to_le_bytes());
        out.extend_from_slice(&self.kv);
        if let Some(a) = self.alignment {
            put_str(&mut out, b"general.alignment");
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&(a as u32).to_le_bytes());
        }
        let mut off = 0usize;
        for (name, dims, ty, data) in &self.tensors {
            put_str(&mut out, name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&(off as u64).to_le_bytes());
            off = (off + data.len()).next_multiple_of(align);
        }
        if !self.tensors.is_empty() {
            out.resize(out.len().next_multiple_of(align), 0);
        }
        for (_, _, _, data) in &self.tensors {
            out.extend_from_slice(data);
            out.resize(out.len().next_multiple_of(align), 0);
        }
        out
    }
}

pub(crate) fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("gaudium_gguf_{tag}_{nanos}_{}", std::process::id()));
    fs::create_dir_all(&p).unwrap();
    p
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn sample() -> Builder {
    let mut b = Builder::new();
    b.kv_str("general.architecture", "toy")
        .kv_u32("toy.block_count", 2)
        .kv_raw("toy.u8", 0, &[7])
        .kv_raw("toy.i8", 1, &[0xFE])
        .kv_raw("toy.u16", 2, &513u16.to_le_bytes())
        .kv_raw("toy.i16", 3, &(-3i16).to_le_bytes())
        .kv_raw("toy.i32", 5, &(-70000i32).to_le_bytes())
        .kv_raw("toy.f32", 6, &1.5f32.to_le_bytes())
        .kv_raw("toy.bool", 7, &[1])
        .kv_raw("toy.u64", 10, &(1u64 << 40).to_le_bytes())
        .kv_raw("toy.i64", 11, &(-5i64).to_le_bytes())
        .kv_raw("toy.f64", 12, &0.25f64.to_le_bytes())
        .kv_str("toy.empty", "")
        .kv_str_array("tokenizer.ggml.tokens", &["a", "bc", "", "déf"]);
    // array of i32
    let mut arr = 5u32.to_le_bytes().to_vec();
    arr.extend_from_slice(&3u64.to_le_bytes());
    for x in [1i32, -2, 3] {
        arr.extend_from_slice(&x.to_le_bytes());
    }
    b.kv_raw("toy.sections", 9, &arr);
    // nested array: [[u8; 2]]
    let mut nest = 9u32.to_le_bytes().to_vec();
    nest.extend_from_slice(&1u64.to_le_bytes());
    nest.extend_from_slice(&0u32.to_le_bytes());
    nest.extend_from_slice(&2u64.to_le_bytes());
    nest.extend_from_slice(&[4, 5]);
    b.kv_raw("toy.nested", 9, &nest);
    let w: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
    b.tensor("w.f32", &[4, 3], GgmlType::F32, f32_bytes(&w));
    let bf: Vec<u8> = w
        .iter()
        .flat_map(|x| crate::fp8::f32_to_bf16_rne(*x).to_le_bytes())
        .collect();
    b.tensor("w.bf16", &[4, 3], GgmlType::BF16, bf);
    // one Q8_0 row: d = 0.5 (f16 0x3800), q = -16..16
    let mut q = vec![0x00, 0x38];
    q.extend((0..32).map(|i| (i as i8 - 16) as u8));
    b.tensor("w.q8", &[32], GgmlType::Q8_0, q);
    b
}

#[test]
fn reads_metadata_tensors_and_rows() {
    for align in [None, Some(64)] {
        let mut b = sample();
        b.alignment = align;
        let bytes = b.build();
        let (version, alignment, data_start, kvs, tensors) = parse(&bytes, "mem").unwrap();
        assert_eq!(version, 3);
        assert_eq!(alignment, align.unwrap_or(32));
        assert_eq!(data_start % alignment, 0);
        assert!(kvs.iter().any(|(k, _)| k == "toy.nested"));
        assert_eq!(tensors.len(), 3);
        assert_eq!(tensors[0].dims, vec![4, 3]);
        assert_eq!(tensors[0].nbytes, 48);
        assert_eq!(tensors[2].nbytes, 34);
        assert_eq!(tensors[1].offset % alignment, 0);
    }
    let dir = temp_dir("read");
    let p = dir.join("toy.gguf");
    fs::write(&p, sample().build()).unwrap();
    let g = Gguf::open(&p).unwrap();
    assert_eq!(g.arch(), "toy");
    assert_eq!(g.arch_kv("block_count").unwrap().as_u64(), Some(2));
    assert_eq!(g.kv("toy.u8").unwrap().as_u64(), Some(7));
    assert_eq!(g.kv("toy.i8").unwrap().as_i64(), Some(-2));
    assert_eq!(g.kv("toy.u16").unwrap().as_u64(), Some(513));
    assert_eq!(g.kv("toy.i16").unwrap().as_i64(), Some(-3));
    assert_eq!(g.kv("toy.i32").unwrap().as_i64(), Some(-70000));
    assert_eq!(g.kv("toy.f32").unwrap().as_f64(), Some(1.5));
    assert_eq!(g.kv("toy.bool").unwrap().as_bool(), Some(true));
    assert_eq!(g.kv("toy.u64").unwrap().as_u64(), Some(1 << 40));
    assert_eq!(g.kv("toy.i64").unwrap().as_i64(), Some(-5));
    assert_eq!(g.kv("toy.f64").unwrap().as_f64(), Some(0.25));
    assert_eq!(g.get_str("toy.empty"), Some(""));
    let toks = g.kv("tokenizer.ggml.tokens").unwrap().as_array().unwrap();
    assert_eq!(toks.len(), 4);
    let all: Vec<_> = toks.strings().collect();
    assert_eq!(all, vec![Some("a"), Some("bc"), Some(""), Some("déf")]);
    assert_eq!(toks.string_at(1), Some(&b"bc"[..]));
    assert_eq!(toks.string_at(4), None);
    let sec = g.kv("toy.sections").unwrap().as_array().unwrap();
    assert_eq!(sec.to_i64(), Some(vec![1, -2, 3]));
    assert_eq!(sec.get(3), None);
    assert_eq!(
        g.kv("toy.nested").unwrap().as_array().unwrap().elem_type(),
        ValueType::Array
    );

    let t = g.get("w.f32").unwrap();
    assert_eq!(t.shape_row_major(), vec![3, 4]);
    assert_eq!((t.rows(), t.row_len()), (3, 4));
    let mut out = vec![0f32; 8];
    dequant::rows_f32(&g, t, 1, 3, &mut out).unwrap();
    assert_eq!(
        out,
        (4..12).map(|i| i as f32 * 0.5 - 2.0).collect::<Vec<_>>()
    );
    assert!(dequant::rows_f32(&g, t, 2, 4, &mut vec![0f32; 8]).is_err());
    assert!(dequant::rows_f32(&g, t, 2, 1, &mut []).is_err());
    assert!(dequant::rows_f32(&g, t, 0, 1, &mut vec![0f32; 3]).is_err());
    let mut bf = vec![0u16; 12];
    dequant::rows_bf16(&g, g.get("w.bf16").unwrap(), 0, 3, None, &mut bf).unwrap();
    let mut bf2 = vec![0u16; 12];
    dequant::rows_bf16(&g, t, 0, 3, None, &mut bf2).unwrap();
    assert_eq!(bf, bf2);
    let mut q = vec![0f32; 32];
    dequant::rows_f32(&g, g.get("w.q8").unwrap(), 0, 1, &mut q).unwrap();
    assert_eq!(
        q,
        (0..32).map(|i| (i as f32 - 16.0) * 0.5).collect::<Vec<_>>()
    );
    assert_eq!(g.read_f32("w.f32").unwrap().len(), 12);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn every_truncation_is_refused() {
    let bytes = sample().build();
    // the data section ends with the last tensor's padding: every shorter prefix that cuts the
    // header, the index or a tensor's bytes must be refused
    let (_, _, data_start, _, tensors) = parse(&bytes, "mem").unwrap();
    let last_end = tensors
        .iter()
        .map(|t| data_start + t.offset + t.nbytes)
        .max()
        .unwrap();
    for n in 0..last_end as usize {
        assert!(
            parse(&bytes[..n], "mem").is_err(),
            "prefix of {n} bytes was accepted"
        );
    }
}

fn header(nt: u64, nkv: u64) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&nt.to_le_bytes());
    b.extend_from_slice(&nkv.to_le_bytes());
    b
}

fn tensor_entry(name: &str, dims: &[u64], ty: u32, off: u64) -> Vec<u8> {
    let mut b = Vec::new();
    put_str(&mut b, name.as_bytes());
    b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for d in dims {
        b.extend_from_slice(&d.to_le_bytes());
    }
    b.extend_from_slice(&ty.to_le_bytes());
    b.extend_from_slice(&off.to_le_bytes());
    b
}

fn refused(bytes: &[u8], needle: &str) {
    match parse(bytes, "mem") {
        Ok(_) => panic!("accepted a file that should name '{needle}'"),
        Err(e) => assert!(
            e.to_string().contains(needle),
            "{e} does not name '{needle}'"
        ),
    }
}

#[test]
fn hostile_inputs_are_refused_with_the_culprit_named() {
    refused(b"GGUX\x03\0\0\0", "magic");
    let mut v1 = header(0, 0);
    v1[4] = 1;
    refused(&v1, "version 1");
    let mut be = header(0, 0);
    be[4..8].copy_from_slice(&0x0300_0000u32.to_le_bytes());
    refused(&be, "big-endian");
    refused(&header(u64::MAX, 0), "cannot fit");
    refused(&header(0, u64::MAX / 2), "cannot fit");

    // a key whose string length runs past the end
    let mut b = header(0, 1);
    b.extend_from_slice(&u64::MAX.to_le_bytes());
    b.extend_from_slice(&[0u8; 32]);
    refused(&b, "key 0");
    // a string value whose length runs past the end
    let mut b = header(0, 1);
    put_str(&mut b, b"k.str");
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(&(u64::MAX - 3).to_le_bytes());
    refused(&b, "k.str");
    // a numeric array whose count times element size overflows
    let mut b = header(0, 1);
    put_str(&mut b, b"k.arr");
    b.extend_from_slice(&9u32.to_le_bytes());
    b.extend_from_slice(&10u32.to_le_bytes());
    b.extend_from_slice(&(u64::MAX / 4).to_le_bytes());
    refused(&b, "k.arr");
    // a string array with a huge count
    let mut b = header(0, 1);
    put_str(&mut b, b"k.toks");
    b.extend_from_slice(&9u32.to_le_bytes());
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(&u64::MAX.to_le_bytes());
    refused(&b, "k.toks");
    // nesting too deep
    let mut b = header(0, 1);
    put_str(&mut b, b"k.deep");
    b.extend_from_slice(&9u32.to_le_bytes());
    for _ in 0..8 {
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
    }
    b.extend_from_slice(&[0u8; 64]);
    refused(&b, "nested too deeply");
    // bad value type
    let mut b = header(0, 1);
    put_str(&mut b, b"k.bad");
    b.extend_from_slice(&13u32.to_le_bytes());
    b.extend_from_slice(&[0u8; 16]);
    refused(&b, "k.bad");
    // a duplicate key
    let mut d = Builder::new();
    d.kv_u32("k", 1).kv_u32("k", 2);
    refused(&d.build(), "appears twice");

    // bad alignments
    for a in [0u64, 3, 48] {
        let mut b = sample();
        b.alignment = Some(a.max(1));
        let mut bytes = b.build();
        if a == 0 {
            // the builder cannot lay out with 0: patch a valid file's value
            let mut ok = sample();
            ok.alignment = Some(32);
            bytes = ok.build();
            let pos = bytes
                .windows(17)
                .position(|w| w == b"general.alignment")
                .unwrap()
                + 17
                + 4;
            bytes[pos..pos + 4].copy_from_slice(&0u32.to_le_bytes());
        }
        refused(&bytes, "general.alignment");
    }

    let tail = |entry: Vec<u8>, data: usize| {
        let mut b = header(1, 0);
        b.extend_from_slice(&entry);
        b.resize(b.len().next_multiple_of(32) + data, 0);
        b
    };
    // dims whose product overflows
    refused(
        &tail(tensor_entry("t.big", &[1 << 32, 1 << 32, 4], 0, 0), 64),
        "t.big",
    );
    // a zero dim
    refused(&tail(tensor_entry("t.zero", &[4, 0], 0, 0), 64), "t.zero");
    // rank 5 and rank 0
    refused(
        &tail(tensor_entry("t.rank", &[1, 1, 1, 1, 1], 0, 0), 64),
        "rank 5",
    );
    refused(&tail(tensor_entry("t.rank0", &[], 0, 0), 64), "rank 0");
    // unknown type
    refused(
        &tail(tensor_entry("t.ty", &[4], 4, 0), 64),
        "unknown ggml type 4",
    );
    // innermost dim not a multiple of the block
    refused(
        &tail(tensor_entry("t.blk", &[33], 8, 0), 64),
        "not a multiple of the Q8_0 block",
    );
    // data past the end
    refused(&tail(tensor_entry("t.end", &[16], 0, 32), 64), "t.end");
    refused(
        &tail(tensor_entry("t.huge", &[16], 0, u64::MAX - 8), 64),
        "t.huge",
    );
    // data larger than the section
    refused(
        &tail(tensor_entry("t.size", &[1 << 40], 0, 0), 64),
        "t.size",
    );
    // misaligned offset
    refused(
        &tail(tensor_entry("t.mis", &[4], 0, 4), 64),
        "not a multiple of the alignment",
    );
}

#[test]
fn damaged_copies_never_panic() {
    let good = sample().build();
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for _ in 0..3000 {
        let mut b = good.clone();
        for _ in 0..1 + next() % 4 {
            let at = (next() % b.len() as u64) as usize;
            match next() % 3 {
                0 => b[at] = next() as u8,
                1 => b[at] ^= 0x80,
                _ => {
                    let end = (at + 8).min(b.len());
                    b[at..end].iter_mut().for_each(|x| *x = 0xFF);
                }
            }
        }
        let cut = if next() % 4 == 0 {
            (next() % b.len() as u64) as usize
        } else {
            b.len()
        };
        if let Ok((_, _, _, kvs, tensors)) = parse(&b[..cut], "mem") {
            // anything accepted must read back inside the buffer
            for t in &tensors {
                assert!(t.abs + t.nbytes <= cut as u64);
            }
            assert!(kvs.len() <= b.len());
        }
    }
}

#[test]
fn split_models_and_directories() {
    let dir = temp_dir("split");
    let mk = |no: u16, count: u16, total: i32, name: &str, arch: bool| {
        let mut b = Builder::new();
        if arch {
            b.kv_str("general.architecture", "toy");
        }
        b.kv_raw("split.no", 2, &no.to_le_bytes())
            .kv_raw("split.count", 2, &count.to_le_bytes())
            .kv_raw("split.tensors.count", 5, &total.to_le_bytes())
            .tensor(name, &[4], GgmlType::F32, f32_bytes(&[no as f32; 4]));
        b.build()
    };
    fs::write(dir.join("m-00001-of-00002.gguf"), mk(0, 2, 2, "a", true)).unwrap();
    fs::write(dir.join("m-00002-of-00002.gguf"), mk(1, 2, 2, "b", false)).unwrap();
    let g = Gguf::open(dir.join("m-00002-of-00002.gguf")).unwrap();
    assert_eq!(g.files.len(), 2);
    assert_eq!(g.arch(), "toy");
    assert_eq!(g.tensor_count(), 2);
    assert_eq!(g.read_f32("b").unwrap(), vec![1.0; 4]);
    assert_eq!(g.get("b").unwrap().shard, 1);
    // the directory: the same model; a projector beside it is set aside
    let mut proj = Builder::new();
    proj.kv_str("general.architecture", "clip");
    fs::write(dir.join("mmproj.gguf"), proj.build()).unwrap();
    let gd = Gguf::open(&dir).unwrap();
    assert_eq!(gd.tensor_count(), 2);
    assert_eq!(gd.side_files.len(), 1);
    // a block drafter beside it is set aside too (its model's loader finds it there)
    let mut drafter = Builder::new();
    drafter.kv_str("general.architecture", "dflash");
    fs::write(dir.join("drafter.gguf"), drafter.build()).unwrap();
    let gd = Gguf::open(&dir).unwrap();
    assert_eq!(gd.tensor_count(), 2);
    assert_eq!(gd.side_files.len(), 2);
    fs::remove_file(dir.join("drafter.gguf")).unwrap();
    assert!(looks_like_gguf(&dir));
    // a wrong total, a missing shard, a duplicate name, two unrelated models
    fs::write(dir.join("m-00001-of-00002.gguf"), mk(0, 2, 3, "a", true)).unwrap();
    assert!(Gguf::open(dir.join("m-00001-of-00002.gguf"))
        .unwrap_err()
        .msg
        .contains("split.tensors.count"));
    fs::write(dir.join("m-00001-of-00002.gguf"), mk(0, 2, 2, "a", true)).unwrap();
    fs::write(dir.join("m-00002-of-00002.gguf"), mk(1, 2, 2, "a", false)).unwrap();
    assert!(Gguf::open(dir.join("m-00001-of-00002.gguf"))
        .unwrap_err()
        .msg
        .contains("appears twice"));
    fs::write(dir.join("m-00002-of-00002.gguf"), mk(0, 2, 2, "b", false)).unwrap();
    assert!(Gguf::open(dir.join("m-00001-of-00002.gguf"))
        .unwrap_err()
        .msg
        .contains("one set"));
    fs::remove_file(dir.join("m-00002-of-00002.gguf")).unwrap();
    assert!(Gguf::open(dir.join("m-00001-of-00002.gguf")).is_err());
    assert!(Gguf::open(&dir).unwrap_err().msg.contains("1 of 2 shards"));
    fs::remove_file(dir.join("m-00001-of-00002.gguf")).unwrap();
    fs::write(dir.join("x.gguf"), sample().build()).unwrap();
    fs::write(dir.join("y.gguf"), sample().build()).unwrap();
    assert!(Gguf::open(&dir).unwrap_err().msg.contains("unrelated"));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_split_model_must_declare_its_tensor_count_on_its_first_shard() {
    // `gg_split_total_ok`: a first shard without `split.tensors.count` is refused (nothing would
    // say tensors are missing), and a declared count must match the shards' total
    let dir = temp_dir("split-undeclared");
    let mk = |no: u16, name: &str, declared: Option<i32>| {
        let mut b = Builder::new();
        if no == 0 {
            b.kv_str("general.architecture", "toy");
        }
        b.kv_raw("split.no", 2, &no.to_le_bytes())
            .kv_raw("split.count", 2, &2u16.to_le_bytes());
        if let Some(n) = declared {
            b.kv_raw("split.tensors.count", 5, &n.to_le_bytes());
        }
        b.tensor(name, &[4], GgmlType::F32, f32_bytes(&[no as f32; 4]));
        b.build()
    };
    fs::write(dir.join("m-00001-of-00002.gguf"), mk(0, "a", None)).unwrap();
    fs::write(dir.join("m-00002-of-00002.gguf"), mk(1, "b", None)).unwrap();
    let e = Gguf::open(dir.join("m-00001-of-00002.gguf"))
        .unwrap_err()
        .msg;
    assert!(
        e.contains("the first shard has no split.tensors.count, the shards hold 2"),
        "{e}"
    );
    // only the first shard's key is read: a count in a later shard does not stand in for it
    fs::write(dir.join("m-00002-of-00002.gguf"), mk(1, "b", Some(2))).unwrap();
    assert!(Gguf::open(dir.join("m-00001-of-00002.gguf")).is_err());
    // nor does a wrong count there matter once the first shard declares the right one
    fs::write(dir.join("m-00001-of-00002.gguf"), mk(0, "a", Some(2))).unwrap();
    fs::write(dir.join("m-00002-of-00002.gguf"), mk(1, "b", Some(7))).unwrap();
    assert_eq!(
        Gguf::open(dir.join("m-00001-of-00002.gguf"))
            .unwrap()
            .tensor_count(),
        2
    );
    // a declared count on the first shard is held to the shards' total
    fs::write(dir.join("m-00001-of-00002.gguf"), mk(0, "a", Some(1))).unwrap();
    let e = Gguf::open(dir.join("m-00001-of-00002.gguf"))
        .unwrap_err()
        .msg;
    assert!(
        e.contains("split.tensors.count is 1, the shards hold 2"),
        "{e}"
    );
    // and a key there that is not a tensor count is no declared count
    fs::write(dir.join("m-00001-of-00002.gguf"), mk(0, "a", Some(-1))).unwrap();
    let e = Gguf::open(dir.join("m-00001-of-00002.gguf"))
        .unwrap_err()
        .msg;
    assert!(
        e.contains(
            "the first shard's split.tensors.count is not a tensor count, the shards hold 2"
        ),
        "{e}"
    );
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn adapter_registers_views_by_checkpoint_name() {
    let dir = temp_dir("adapter");
    let p = dir.join("m.gguf");
    // stacked [E=2, R=3, C=4] F32 experts, its per-expert scale, a 2x2 norm stored as 1 + w
    let w: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let mut b = Builder::new();
    b.kv_str("general.architecture", "toy")
        .tensor(
            "blk.0.ffn_up_exps.weight",
            &[4, 3, 2],
            GgmlType::F32,
            f32_bytes(&w),
        )
        .tensor(
            "blk.0.ffn_up_exps.scale",
            &[2],
            GgmlType::F32,
            f32_bytes(&[0.5, 2.0]),
        )
        .tensor(
            "norm",
            &[2, 2],
            GgmlType::F32,
            f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
        )
        .tensor(
            "emb",
            &[4, 3],
            GgmlType::BF16,
            (0..12u16)
                .flat_map(|x| (0x3F80 + x).to_le_bytes())
                .collect(),
        );
    fs::write(&p, b.build()).unwrap();
    let g = Arc::new(Gguf::open(&p).unwrap());
    let scale = adapter::companion_scale(&g, "blk.0.ffn_up_exps.weight")
        .unwrap()
        .unwrap();
    assert_eq!(&scale[..], &[0.5, 2.0]);
    assert!(adapter::companion_scale(&g, "norm").unwrap().is_none());

    let mut store = SafetensorsStore::empty();
    let sc = scale.clone();
    let done = adapter::register(&mut store, &g, |_, t| {
        Ok(match t.name.as_str() {
            "blk.0.ffn_up_exps.weight" => vec![
                (
                    "experts.up".into(),
                    ViewSpec::whole().per_outer_scale(sc.clone()),
                ),
                (
                    "experts.1.up".into(),
                    ViewSpec::expert(1, 3).scaled(sc[1]).f32(),
                ),
            ],
            "norm" => vec![
                (
                    "norm.w".into(),
                    ViewSpec::whole().map_values(Arc::new(|r: &mut [f32]| {
                        r.iter_mut().for_each(|x| *x -= 1.0)
                    })),
                ),
                (
                    "norm.t".into(),
                    ViewSpec {
                        transpose: true,
                        out: adapter::OutType::F32,
                        ..ViewSpec::whole()
                    },
                ),
                (
                    "norm.cols".into(),
                    ViewSpec {
                        col_map: Some(Arc::from(vec![1u32, 0])),
                        row_map: Some(Arc::from(vec![1u64, 0])),
                        ..ViewSpec::whole().f32()
                    },
                ),
            ],
            "emb" => vec![("emb".into(), ViewSpec::whole())],
            _ => vec![],
        })
    })
    .unwrap();
    assert_eq!(done.skipped, vec!["blk.0.ffn_up_exps.scale".to_owned()]);
    let m = store.get("experts.up").unwrap();
    assert_eq!((m.dtype.as_str(), m.shape.clone()), ("BF16", vec![2, 3, 4]));
    let all = store.tensor_data("experts.up").unwrap();
    let vals: Vec<f32> = all
        .chunks_exact(2)
        .map(|c| crate::fp8::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    let want: Vec<f32> = (0..24)
        .map(|i| i as f32 * if i < 12 { 0.5 } else { 2.0 })
        .collect();
    assert_eq!(vals, want);
    let e1 = store.get("experts.1.up").unwrap();
    assert_eq!((e1.dtype.as_str(), e1.shape.clone()), ("F32", vec![3, 4]));
    let mut row = vec![0f32; 4];
    e1.lazy
        .as_ref()
        .unwrap()
        .try_rows_f32(2, 3, &mut row)
        .unwrap();
    assert_eq!(row, vec![40.0, 42.0, 44.0, 46.0]);
    assert!(e1
        .lazy
        .as_ref()
        .unwrap()
        .try_rows_f32(2, 4, &mut vec![0f32; 8])
        .is_err());
    let f = |n: &str| -> Vec<f32> {
        store
            .tensor_data(n)
            .unwrap()
            .chunks_exact(if store.get(n).unwrap().dtype == "F32" {
                4
            } else {
                2
            })
            .map(|c| {
                if c.len() == 4 {
                    f32::from_le_bytes(c.try_into().unwrap())
                } else {
                    crate::fp8::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))
                }
            })
            .collect()
    };
    assert_eq!(f("norm.w"), vec![0.0, 1.0, 2.0, 3.0]);
    assert_eq!(f("norm.t"), vec![1.0, 3.0, 2.0, 4.0]);
    assert_eq!(f("norm.cols"), vec![4.0, 3.0, 2.0, 1.0]);
    // a plain BF16 tensor is served in place, without decoding
    assert!(matches!(
        store.tensor_data("emb").unwrap(),
        std::borrow::Cow::Borrowed(_)
    ));
    assert!(matches!(
        store.tensor_data("norm.w").unwrap(),
        std::borrow::Cow::Owned(_)
    ));

    // views that do not fit are refused when they are registered
    let t = g.get("blk.0.ffn_up_exps.weight").unwrap();
    assert!(adapter::GgufView::new(g.clone(), t, ViewSpec::expert(2, 3)).is_err());
    assert!(
        adapter::GgufView::new(g.clone(), t, ViewSpec::whole().with_shape(vec![5, 4])).is_err()
    );
    // registered rows need not be whole GGUF rows: [4, 6] over rows of 4
    let odd = adapter::GgufView::new(g.clone(), t, ViewSpec::whole().with_shape(vec![4, 6]).f32())
        .unwrap();
    let mut r = vec![0f32; 6];
    odd.try_f32(1, 2, &mut r).unwrap();
    assert_eq!(r, (6..12).map(|i| i as f32).collect::<Vec<_>>());
    assert!(adapter::GgufView::new(
        g.clone(),
        t,
        ViewSpec {
            scale: Scale::PerOuter(Arc::from(vec![1.0f32; 3])),
            ..ViewSpec::whole()
        }
    )
    .is_err());
    assert!(adapter::GgufView::new(g.clone(), t, ViewSpec::rows(u64::MAX, 2)).is_err());
    let mut s2 = SafetensorsStore::empty();
    assert!(adapter::register(&mut s2, &g, |_, t| Ok(vec![
        (
            "same".into(),
            ViewSpec::whole()
        );
        (t.name == "norm") as usize * 2
    ]))
    .is_err());
    let idn = adapter::register_identity(&mut SafetensorsStore::empty(), &g).unwrap();
    assert_eq!(idn.names.len(), 4);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn parallel_decode_matches_single_thread() {
    let dir = temp_dir("par");
    let p = dir.join("m.gguf");
    let mut q = Vec::new();
    for r in 0..37u32 {
        q.extend_from_slice(&[0x00, 0x3C]); // d = 1.0
        q.extend((0..32).map(|i| ((r * 7 + i) % 251) as u8));
    }
    let mut b = Builder::new();
    b.tensor("q", &[32, 37], GgmlType::Q8_0, q);
    fs::write(&p, b.build()).unwrap();
    let g = Gguf::open(&p).unwrap();
    let t = g.get("q").unwrap();
    let mut one = vec![0u16; 32 * 35];
    dequant::rows_bf16(&g, t, 1, 36, Some(0.25), &mut one).unwrap();
    for threads in [1, 2, 3, 8, 64] {
        let mut par = vec![0u16; 32 * 35];
        dequant::rows_bf16_par(&g, t, 1, 36, Some(0.25), threads, &mut par).unwrap();
        assert_eq!(par, one, "threads={threads}");
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn verified_padding_lands_on_the_alignment() {
    // pins the padding formula the reader uses (the law only bounds it)
    for a in [1u64, 2, 8, 32, 64, 4096] {
        for x in 0..300u64 {
            let p = v::gg_pad(x, a);
            assert!(p < a);
            assert_eq!((x + p) % a, 0, "x={x} a={a}");
        }
    }
    assert!(v::gg_alignment_ok(32, MAX_ALIGNMENT));
    assert!(!v::gg_alignment_ok(48, MAX_ALIGNMENT));
    assert!(!v::gg_alignment_ok(MAX_ALIGNMENT * 2, MAX_ALIGNMENT));
    assert_eq!(v::gg_part_chunk(10, 3), 4);
    assert_eq!(
        (0..4).map(|i| v::gg_part_lo(i, 10, 4)).collect::<Vec<_>>(),
        vec![0, 4, 8, 10]
    );
}

/// The published Inkling 2 Mini GGUF build, when present (`GAUDIUM_GGUF_REF_DIR` = its
/// directory; run with `--ignored`): every file there opens, the main model has the expected
/// tensor table, every NVFP4 tensor has its per-expert scale, and the first row of one tensor
/// of every type decodes to finite numbers.
#[test]
#[ignore]
fn reference_gguf_files_open_and_decode() {
    let Some(dir) = std::env::var_os("GAUDIUM_GGUF_REF_DIR").map(PathBuf::from) else {
        eprintln!("GAUDIUM_GGUF_REF_DIR is not set: nothing to check");
        return;
    };
    let mut files = list_gguf(&dir).unwrap();
    if dir.join("dspark").is_dir() {
        files.extend(list_gguf(&dir.join("dspark")).unwrap());
    }
    assert!(!files.is_empty(), "no .gguf file in {}", dir.display());
    for p in files {
        let g = Gguf::open(&p).unwrap_or_else(|e| panic!("{e}"));
        let counts = super::inspect::type_counts(&g);
        eprintln!(
            "{}: arch {:?}, {} tensors, {counts:?}",
            p.display(),
            g.arch(),
            g.tensor_count()
        );
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        if name.starts_with("Inkling-2-Mini-") && !name.starts_with("mmproj") {
            assert_eq!(g.arch(), "inkling2_loop");
            assert_eq!(g.tensor_count(), 744);
            assert!(counts.get("NVFP4").is_some_and(|c| c.params > 0));
        }
        let mut done = std::collections::BTreeSet::new();
        for t in g.tensors() {
            if t.ty == GgmlType::NVFP4 {
                let s = adapter::companion_scale(&g, &t.name).unwrap();
                let s = s.unwrap_or_else(|| panic!("{}: no .scale", t.name));
                assert_eq!(s.len() as u64, *t.dims.last().unwrap(), "{}", t.name);
                assert!(s.iter().all(|x| x.is_finite() && *x > 0.0), "{}", t.name);
                if t.name.starts_with("blk.0.") {
                    let mut row = vec![0f32; t.row_len() as usize];
                    dequant::rows_f32(&g, t, 0, 1, &mut row).unwrap();
                    let amax = row.iter().fold(0f32, |m, x| m.max(x.abs()));
                    eprintln!(
                        "  {} dims {:?}: scale[0..3] {:?}, row 0 |max| {amax} before the scale",
                        t.name,
                        t.dims,
                        &s[..3]
                    );
                }
            }
            if t.ty.info().decodable && done.insert(t.ty) {
                let mut row = vec![0f32; t.row_len() as usize];
                dequant::rows_f32(&g, t, 0, 1, &mut row).unwrap();
                assert!(
                    row.iter().all(|x| x.is_finite()),
                    "{} ({})",
                    t.name,
                    t.ty.name()
                );
            }
        }
    }
}

#[test]
fn inspect_reports_and_refuses() {
    let dir = temp_dir("inspect");
    let p = dir.join("toy.gguf");
    fs::write(&p, sample().build()).unwrap();
    let r = super::inspect::inspect(&p).unwrap();
    assert!(r.contains("architecture: \"toy\""), "{r}");
    assert!(r.contains("toy.block_count = 2"), "{r}");
    assert!(r.contains("tokenizer: ? (4 tokens)"), "{r}");
    assert!(
        r.contains("Q8_0") && r.contains("total         3 tensors"),
        "{r}"
    );
    let mut bad = sample().build();
    bad.truncate(bad.len() - 40);
    fs::write(&p, &bad).unwrap();
    let e = super::inspect::inspect(&p).unwrap_err().to_string();
    assert!(e.contains("w.q8") || e.contains("w.bf16"), "{e}");
    fs::remove_dir_all(&dir).unwrap();
}

/// A tiny synthetic `qwen35` GGUF maps to every name the Qwen BF16 packer reads, with the
/// converter's transforms undone.
#[test]
fn qwen35_map_gives_the_packer_names() {
    use super::qwen35;
    let dir = temp_dir("qwen35");
    let p = dir.join("q.gguf");
    // H = 4, 2 key heads, 4 value heads (r = 2) of dim 1, key dim 1: qk = 4, qkv rows = 8
    let (h, hk, hv) = (4u64, 2u64, 4u64);
    let seq = |n: u64, k: f32| f32_bytes(&(0..n).map(|i| i as f32 + k).collect::<Vec<_>>());
    let mut b = Builder::new();
    b.kv_str("general.architecture", "qwen35")
        .kv_u32("qwen35.block_count", 3)
        .kv_u32("qwen35.nextn_predict_layers", 1)
        .kv_u32("qwen35.embedding_length", h as u32)
        .kv_u32("qwen35.ssm.group_count", hk as u32)
        .kv_u32("qwen35.ssm.time_step_rank", hv as u32)
        .kv_u32("qwen35.ssm.state_size", 1)
        .kv_u32("qwen35.ssm.inner_size", hv as u32);
    let m = |b: &mut Builder, name: &str, cols: u64, rows: u64| {
        b.tensor(name, &[cols, rows], GgmlType::F32, seq(cols * rows, 0.0));
    };
    let v = |b: &mut Builder, name: &str, n: u64| {
        b.tensor(name, &[n], GgmlType::F32, seq(n, 1.0));
    };
    m(&mut b, "token_embd.weight", h, 16);
    m(&mut b, "output.weight", h, 16);
    v(&mut b, "output_norm.weight", h);
    for l in 0..3 {
        let x = |r: &str| format!("blk.{l}.{r}");
        v(&mut b, &x("attn_norm.weight"), h);
        v(&mut b, &x("post_attention_norm.weight"), h);
        m(&mut b, &x("ffn_gate.weight"), h, 8);
        m(&mut b, &x("ffn_up.weight"), h, 8);
        m(&mut b, &x("ffn_down.weight"), 8, h);
        if l == 0 {
            m(&mut b, &x("attn_qkv.weight"), h, 8);
            m(&mut b, &x("attn_gate.weight"), h, hv);
            m(&mut b, &x("ssm_beta.weight"), h, hv);
            m(&mut b, &x("ssm_alpha.weight"), h, hv);
            m(&mut b, &x("ssm_out.weight"), hv, h);
            m(&mut b, &x("ssm_conv1d.weight"), 4, 8);
            // A_log stored as -exp(A_log)
            let a: Vec<f32> = (0..hv).map(|i| -((i as f32 * 0.5).exp())).collect();
            b.tensor(&x("ssm_a"), &[hv], GgmlType::F32, f32_bytes(&a));
            v(&mut b, &x("ssm_dt.bias"), hv);
            v(&mut b, &x("ssm_norm.weight"), 1);
        } else {
            m(&mut b, &x("attn_q.weight"), h, 8);
            m(&mut b, &x("attn_k.weight"), h, 4);
            m(&mut b, &x("attn_v.weight"), h, 4);
            m(&mut b, &x("attn_output.weight"), 4, h);
            v(&mut b, &x("attn_q_norm.weight"), 4);
            v(&mut b, &x("attn_k_norm.weight"), 4);
        }
        if l == 2 {
            m(&mut b, &x("nextn.eh_proj.weight"), 2 * h, h);
            v(&mut b, &x("nextn.enorm.weight"), h);
            v(&mut b, &x("nextn.hnorm.weight"), h);
            v(&mut b, &x("nextn.shared_head_norm.weight"), h);
        }
    }
    fs::write(&p, b.build()).unwrap();
    let g = Arc::new(Gguf::open(&p).unwrap());
    let mut store = SafetensorsStore::empty();
    let done = qwen35::register_qwen35(&mut store, &g).unwrap();
    assert!(done.skipped.is_empty(), "{:?}", done.skipped);
    let lp = "model.language_model.";
    let mut want = vec![
        format!("{lp}embed_tokens.weight"),
        "lm_head.weight".into(),
        format!("{lp}norm.weight"),
        "mtp.fc.weight".into(),
        "mtp.pre_fc_norm_embedding.weight".into(),
        "mtp.pre_fc_norm_hidden.weight".into(),
        "mtp.norm.weight".into(),
    ];
    for (pre, lin) in [
        (format!("{lp}layers.0."), true),
        (format!("{lp}layers.1."), false),
        ("mtp.layers.0.".to_owned(), false),
    ] {
        for r in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            want.push(format!("{pre}{r}"));
        }
        let roles: &[&str] = if lin {
            &[
                "linear_attn.in_proj_qkv.weight",
                "linear_attn.in_proj_z.weight",
                "linear_attn.in_proj_b.weight",
                "linear_attn.in_proj_a.weight",
                "linear_attn.conv1d.weight",
                "linear_attn.A_log",
                "linear_attn.dt_bias",
                "linear_attn.norm.weight",
                "linear_attn.out_proj.weight",
            ]
        } else {
            &[
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            ]
        };
        want.extend(roles.iter().map(|r| format!("{pre}{r}")));
    }
    for n in &want {
        let t = store.get(n).unwrap_or_else(|_| panic!("missing {n}"));
        assert_eq!(t.dtype, "BF16", "{n}");
    }
    assert_eq!(store.len(), want.len());
    let vals = |n: &str| -> Vec<f32> {
        store
            .tensor_data(n)
            .unwrap()
            .chunks_exact(2)
            .map(|c| crate::fp8::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()
    };
    // norms come back as w (stored 1 + w = 1, 2, 3, 4)
    assert_eq!(vals(&format!("{lp}norm.weight")), vec![0.0, 1.0, 2.0, 3.0]);
    assert_eq!(
        vals(&format!("{lp}layers.0.linear_attn.norm.weight")),
        vec![1.0]
    );
    // A_log = ln(-x)
    let a = vals(&format!("{lp}layers.0.linear_attn.A_log"));
    let want_a: Vec<f32> = [0.0f32, 2.0, 1.0, 3.0]
        .iter()
        .map(|i| crate::fp8::bf16_to_f32(crate::fp8::f32_to_bf16_rne(i * 0.5)))
        .collect();
    assert_eq!(a, want_a);
    // value heads: checkpoint (k, r) -> stored (r, k): with 2 x 2 heads of dim 1, entries 1 and 2 swap
    assert_eq!(
        vals(&format!("{lp}layers.0.linear_attn.dt_bias")),
        vec![1.0, 3.0, 2.0, 4.0]
    );
    let qkv = vals(&format!("{lp}layers.0.linear_attn.in_proj_qkv.weight"));
    let row = |k: usize| qkv[4 * k];
    assert_eq!(
        (0..8).map(row).collect::<Vec<_>>(),
        vec![0.0, 4.0, 8.0, 12.0, 16.0, 24.0, 20.0, 28.0]
    );
    let out = vals(&format!("{lp}layers.0.linear_attn.out_proj.weight"));
    assert_eq!(&out[..4], &[0.0, 2.0, 1.0, 3.0]);
    assert_eq!(
        store
            .get(&format!("{lp}layers.0.linear_attn.conv1d.weight"))
            .unwrap()
            .shape,
        vec![8, 1, 4]
    );
    // a model of another family, or inconsistent metadata, is refused
    let mut o = Builder::new();
    o.kv_str("general.architecture", "llama");
    fs::write(&p, o.build()).unwrap();
    assert!(qwen35::dims(&Gguf::open(&p).unwrap()).is_err());
    // an inner size of 0, or none, leaves the value heads empty, so it is refused up front
    for inner in [Some(0u32), None] {
        let mut z = Builder::new();
        z.kv_str("general.architecture", "qwen35")
            .kv_u32("qwen35.block_count", 3)
            .kv_u32("qwen35.nextn_predict_layers", 1)
            .kv_u32("qwen35.embedding_length", h as u32)
            .kv_u32("qwen35.ssm.group_count", hk as u32)
            .kv_u32("qwen35.ssm.time_step_rank", hv as u32)
            .kv_u32("qwen35.ssm.state_size", 1);
        if let Some(i) = inner {
            z.kv_u32("qwen35.ssm.inner_size", i);
        }
        fs::write(&p, z.build()).unwrap();
        assert!(
            qwen35::dims(&Gguf::open(&p).unwrap()).is_err(),
            "inner size {inner:?}"
        );
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn split_names_are_read_on_bytes() {
    // a shard name, and names that only look like one
    let p = |s: &str| split_name(Path::new(s));
    assert_eq!(p("m-00002-of-00003.gguf"), Some(("m".to_string(), 2, 3)));
    assert_eq!(p("dir/é-00001-of-00001.gguf"), Some(("dir/é".to_string(), 1, 1)));
    assert_eq!(p("m-0000x-of-00003.gguf"), None);
    assert_eq!(p("m-+0001-of-00003.gguf"), None);
    // the last 20 bytes start with '-' but cut the 'é' characters: an unsplit file, no panic
    assert_eq!(p("-aaaaééabcdef.gguf"), None);
    assert_eq!(p("short.gguf"), None);
}

/// A tiny Qwen3.5-family file: `trunk` blocks (block 0 linear attention, the others full
/// attention), `mtp` MTP blocks after them, hidden size `h`; `with_trunk = false` writes only the
/// MTP blocks (a converter's head-only file).
fn tiny_qwen35(trunk: u32, mtp: u32, h: u64, with_trunk: bool) -> Builder {
    let seq = |n: u64| f32_bytes(&(0..n).map(|i| i as f32 * 0.25 + 1.0).collect::<Vec<_>>());
    let mut b = Builder::new();
    let mut rec = 9u32.to_le_bytes().to_vec(); // an array of bools, one per block
    rec.extend_from_slice(&7u32.to_le_bytes());
    rec.extend_from_slice(&((trunk + mtp) as u64).to_le_bytes());
    rec.extend((0..trunk + mtp).map(|l| (l == 0) as u8));
    b.kv_str("general.architecture", "qwen35")
        .kv_u32("qwen35.block_count", trunk + mtp)
        .kv_u32("qwen35.nextn_predict_layers", mtp)
        .kv_u32("qwen35.embedding_length", h as u32)
        .kv_u32("qwen35.feed_forward_length", 8)
        .kv_u32("qwen35.context_length", 4096)
        .kv_u32("qwen35.attention.head_count", 2)
        .kv_u32("qwen35.attention.head_count_kv", 1)
        .kv_u32("qwen35.attention.key_length", 4)
        .kv_u32("qwen35.attention.value_length", 4)
        .kv_u32("qwen35.rope.dimension_count", 1)
        .kv_raw("qwen35.rope.freq_base", 6, &1.0e7f32.to_le_bytes())
        .kv_raw("qwen35.attention.layer_norm_rms_epsilon", 6, &1.0e-6f32.to_le_bytes())
        .kv_raw("qwen35.attention.recurrent_layers", 9, &rec[4..])
        .kv_u32("qwen35.ssm.conv_kernel", 4)
        .kv_u32("qwen35.ssm.group_count", 2)
        .kv_u32("qwen35.ssm.time_step_rank", 4)
        .kv_u32("qwen35.ssm.state_size", 1)
        .kv_u32("qwen35.ssm.inner_size", 4)
        .kv_u32("tokenizer.ggml.eos_token_id", 15)
        .kv_u32("tokenizer.ggml.padding_token_id", 14);
    let m = |b: &mut Builder, name: &str, cols: u64, rows: u64| {
        b.tensor(name, &[cols, rows], GgmlType::F32, seq(cols * rows));
    };
    let v = |b: &mut Builder, name: &str, n: u64| {
        b.tensor(name, &[n], GgmlType::F32, seq(n));
    };
    m(&mut b, "token_embd.weight", h, 16);
    m(&mut b, "output.weight", h, 16);
    v(&mut b, "output_norm.weight", h);
    let first = if with_trunk { 0 } else { trunk };
    for l in first..trunk + mtp {
        let x = |r: &str| format!("blk.{l}.{r}");
        v(&mut b, &x("attn_norm.weight"), h);
        v(&mut b, &x("post_attention_norm.weight"), h);
        m(&mut b, &x("ffn_gate.weight"), h, 8);
        m(&mut b, &x("ffn_up.weight"), h, 8);
        m(&mut b, &x("ffn_down.weight"), 8, h);
        if l == 0 {
            m(&mut b, &x("attn_qkv.weight"), h, 8);
            m(&mut b, &x("attn_gate.weight"), h, 4);
            m(&mut b, &x("ssm_beta.weight"), h, 4);
            m(&mut b, &x("ssm_alpha.weight"), h, 4);
            m(&mut b, &x("ssm_out.weight"), 4, h);
            m(&mut b, &x("ssm_conv1d.weight"), 4, 8);
            let a: Vec<f32> = (0..4).map(|i| -((i as f32 * 0.5).exp())).collect();
            b.tensor(&x("ssm_a"), &[4], GgmlType::F32, f32_bytes(&a));
            v(&mut b, &x("ssm_dt.bias"), 4);
            v(&mut b, &x("ssm_norm.weight"), 1);
        } else {
            m(&mut b, &x("attn_q.weight"), h, 16);
            m(&mut b, &x("attn_k.weight"), h, 4);
            m(&mut b, &x("attn_v.weight"), h, 4);
            m(&mut b, &x("attn_output.weight"), 8, h);
            v(&mut b, &x("attn_q_norm.weight"), 4);
            v(&mut b, &x("attn_k_norm.weight"), 4);
        }
        if l >= trunk {
            m(&mut b, &x("nextn.eh_proj.weight"), 2 * h, h);
            v(&mut b, &x("nextn.enorm.weight"), h);
            v(&mut b, &x("nextn.hnorm.weight"), h);
            v(&mut b, &x("nextn.shared_head_norm.weight"), h);
        }
    }
    b
}

#[test]
fn the_count_of_blocks_is_bounded() {
    use crate::model_spec::MAX_LAYERS;
    let dir = temp_dir("qwen35blocks");
    let p = dir.join("m.gguf");
    let read = |blocks: u64| {
        let mut b = Builder::new();
        b.kv_str("general.architecture", "qwen35")
            .kv_raw("qwen35.block_count", 10, &blocks.to_le_bytes())
            .kv_u32("qwen35.embedding_length", 4)
            .kv_u32("qwen35.ssm.group_count", 2)
            .kv_u32("qwen35.ssm.time_step_rank", 4)
            .kv_u32("qwen35.ssm.state_size", 1)
            .kv_u32("qwen35.ssm.inner_size", 4);
        b.tensor("token_embd.weight", &[4, 1], GgmlType::F32, f32_bytes(&[0.0; 4]));
        fs::write(&p, b.build()).unwrap();
        let read = super::qwen35::dims(&Gguf::open(&p).unwrap());
        read.map(|d| d.n_layers).map_err(|e| e.to_string())
    };
    for n in [MAX_LAYERS + 1, 100_000_000_000_000, 1 << 63, u64::MAX] {
        let e = read(n).unwrap_err();
        assert!(e.contains(&format!("block_count={n} (at most {MAX_LAYERS} layers)")), "{e}");
    }
    for n in [1, 27, 200, 1_024, MAX_LAYERS] {
        assert_eq!(read(n), Ok(n));
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn qwen35_metadata_gives_the_model_description() {
    use super::qwen35;
    let dir = temp_dir("qwen35cfg");
    let p = dir.join("m.gguf");
    fs::write(&p, tiny_qwen35(2, 1, 4, true).build()).unwrap();
    let g = Gguf::open(&p).unwrap();
    let text = qwen35::config_json(&g).unwrap();
    let s = crate::model_spec::ModelSpec::from_config_json(&text).unwrap();
    assert_eq!(s.family, crate::model_spec::ModelFamily::Qwen35Dense);
    assert_eq!(s.text_prefix, "model.language_model.");
    assert_eq!((s.hidden, s.intermediate, s.tokens, s.vocab, s.n_layers), (4, 8, 16, 128, 2));
    assert_eq!((s.n_heads, s.n_kv_heads, s.head_dim), (2, 1, 4));
    assert_eq!(s.layer_types, vec!["linear_attention", "full_attention"]);
    assert_eq!((s.gdn_k_heads, s.gdn_v_heads, s.gdn_k_dim, s.gdn_v_dim), (2, 4, 1, 1));
    // the f32 keys come back as the decimal they were written from
    assert_eq!(s.rms_eps, 1e-6);
    assert_eq!(s.rope_theta, 1e7);
    assert_eq!(s.rotary_dim, 1);
    assert!(!s.tie_word_embeddings);
    // end-of-sequence, then the padding token
    assert_eq!(s.eos_token_ids, vec![15, 14]);
    assert!(!s.has_vision);
    // the same text through the model's resources
    let t = crate::model_text::ModelText::open(&p).unwrap();
    assert_eq!(t.config_json().unwrap(), text);
    assert_eq!(t.max_positions(), Some(4096));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_file_set_up_for_longer_texts_says_so_in_the_model_description() {
    use super::qwen35;
    use crate::engine::rope::Yarn;
    let dir = temp_dir("qwen35yarn");
    let read = |scaling: Option<&str>| {
        let mut b = tiny_qwen35(2, 1, 4, true);
        if let Some(kind) = scaling {
            b.kv_str("qwen35.rope.scaling.type", kind)
                .kv_raw("qwen35.rope.scaling.factor", 6, &4.0f32.to_le_bytes())
                .kv_u32("qwen35.rope.scaling.original_context_length", 1024);
        }
        let p = dir.join("m.gguf");
        fs::write(&p, b.build()).unwrap();
        crate::model_spec::ModelSpec::from_config_json(&qwen35::config_json(&Gguf::open(&p).unwrap()).unwrap())
    };
    assert_eq!(read(None).unwrap().rope_yarn, None);
    assert_eq!(read(Some("none")).unwrap().rope_yarn, None);
    assert_eq!(read(Some("yarn")).unwrap().rope_yarn, Some(Yarn::new(4.0, 1024)));
    // a form without positions here is refused, not run with the wrong ones
    assert!(read(Some("linear")).unwrap_err().to_string().contains("linear"));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn qwen35_mtp_head_comes_from_the_model_or_a_matching_file_beside_it() {
    use super::qwen35;
    use crate::decisions::QgHead;
    let dir = temp_dir("qwen35mtp");
    let full = dir.join("model-full.gguf");
    let bare = dir.join("model-bare.gguf");
    fs::write(&full, tiny_qwen35(2, 1, 4, true).build()).unwrap();
    fs::write(&bare, tiny_qwen35(2, 0, 4, true).build()).unwrap();
    // a model carrying its own head keeps it, whatever lies beside it
    fs::write(dir.join("mtp-other.gguf"), tiny_qwen35(2, 1, 8, false).build()).unwrap();
    let (head, file, _) = qwen35::find_head(&full, &Gguf::open(&full).unwrap()).unwrap();
    assert_eq!(head, QgHead::QgOwn);
    assert!(file.is_none());
    // a head file of another hidden size is passed over, with the reason
    let (head, _, why) = qwen35::find_head(&bare, &Gguf::open(&bare).unwrap()).unwrap();
    assert_eq!(head, QgHead::QgNone);
    assert!(why[0].contains("hidden size 8"), "{why:?}");
    // a matching head file is used, under the checkpoint's mtp.* names only
    fs::write(dir.join("mtp-same.gguf"), tiny_qwen35(2, 1, 4, false).build()).unwrap();
    let (store, head) = qwen35::open_store(&bare, false).unwrap();
    assert_eq!(head, QgHead::QgFile(1));
    for n in ["mtp.fc.weight", "mtp.norm.weight", "mtp.layers.0.self_attn.q_proj.weight"] {
        assert!(store.find(n).is_some(), "{n}");
    }
    assert!(store.find("model.language_model.layers.1.self_attn.q_proj.weight").is_some());
    // the head of a full model, read through the file beside a bare one: the same tensors
    let (own, _) = qwen35::open_store(&full, false).unwrap();
    let mut a: Vec<&str> = own.names();
    let mut b: Vec<&str> = store.names();
    a.sort();
    b.sort();
    assert_eq!(a, b);
    // a directory with the bare model and head files opens as one model; the head files are
    // set aside
    fs::remove_file(&full).unwrap();
    let g = Gguf::open(&dir).unwrap();
    assert_eq!(g.files.len(), 1);
    assert_eq!(g.side_files.len(), 2);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn qwen35_fp8_requantisation_reads_gguf_tensors_like_checkpoint_ones() {
    use super::qwen35;
    use crate::engine::fp8_pack::ExtPacker;
    let dir = temp_dir("qwen35fp8");
    let p = dir.join("m.gguf");
    // every stored value i / 4 + 1 is exact in BF16, so the checkpoint built from the decoded
    // tensors holds the same numbers
    fs::write(&p, tiny_qwen35(2, 1, 4, true).build()).unwrap();
    let (gg, _) = qwen35::open_store(&p, false).unwrap();
    let mut spec =
        crate::model_spec::ModelSpec::from_config_json(&qwen35::config_json(&Gguf::open(&p).unwrap()).unwrap())
            .unwrap();
    // the same tensors as a safetensors checkpoint
    let mut header = String::from("{");
    let mut payload = Vec::new();
    for (k, name) in gg.names().iter().enumerate() {
        let t = gg.get(name).unwrap();
        let data = gg.tensor_data(name).unwrap();
        let b = payload.len();
        payload.extend_from_slice(&data);
        if k > 0 {
            header.push(',');
        }
        header.push_str(&format!(
            r#""{name}":{{"dtype":"{}","shape":{:?},"data_offsets":[{b},{}]}}"#,
            t.dtype,
            t.shape,
            payload.len()
        ));
    }
    header.push('}');
    let mut st = (header.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(header.as_bytes());
    st.extend_from_slice(&payload);
    let ck = dir.join("ckpt");
    fs::create_dir_all(&ck).unwrap();
    fs::write(ck.join("model.safetensors"), st).unwrap();
    let ckpt = SafetensorsStore::open(&ck).unwrap();
    // BF16 device weights, as a load packs them: the extension asked first, then the BF16 packer
    {
        let ea = ExtPacker::new(&gg, &spec, Default::default(), None);
        let eb = ExtPacker::new(&ckpt, &spec, Default::default(), None);
        let mut pa = crate::engine::packer::WeightPacker::new(&gg, &spec);
        let mut pb = crate::engine::packer::WeightPacker::new(&ckpt, &spec);
        // (no lane order: the tiny head dimension is not one the attention kernels take)
        pa.chunked_attn = false;
        pb.chunked_attn = false;
        pa.ext = Some(&ea);
        pb.ext = Some(&eb);
        for name in [
            "embed_table", "W_lm", "w_final", "L0_w_in", "L0_w_post", "L0_W_gate", "L0_W_up",
            "L0_W_down", "L0_W_qkvz", "L0_W_ba", "L0_A_log", "L0_dt_bias", "L0_W_o",
            "L1_W_qg", "L1_W_k", "L1_W_v", "L1_W_o", "L1_W_gate",
        ] {
            let x = pa.pack_weight(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            let y = pb.pack_weight(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(x.as_ref(), y.as_ref(), "{name}");
        }
    }
    // FP8 device weights: per-channel requantisation of the linear and the full-attention layer
    spec.fp8_weights = true;
    let a = ExtPacker::new(&gg, &spec, Default::default(), None);
    let b = ExtPacker::new(&ckpt, &spec, Default::default(), None);
    let mut packed = 0;
    for name in ["L0_W_gate", "L0_W_up", "L0_W_down", "L1_W_gate", "L1_W_qg", "L1_W_k", "L1_W_v", "L1_W_o", "L0_W_qkvz", "L0_W_o"] {
        // (no lane order: the tiny head dimension is not one the attention kernels take)
        let (Some(x), Some(y)) = (a.pack(name, false), b.pack(name, false)) else {
            continue;
        };
        assert_eq!(x.unwrap().as_ref(), y.unwrap().as_ref(), "{name}");
        let s = format!("{name}_scale");
        if let (Some(x), Some(y)) = (a.pack(&s, false), b.pack(&s, false)) {
            assert_eq!(x.unwrap().as_ref(), y.unwrap().as_ref(), "{s}");
        }
        packed += 1;
    }
    assert!(packed >= 5, "{packed} matrices packed");
    fs::remove_dir_all(&dir).unwrap();
}

/// Set `GAUDIUM_QWEN_GGUF` to a BF16 Qwen3.5 / 3.8 GGUF file with a BF16 or F32 projector file
/// beside it, and `GAUDIUM_QWEN_DIR` to the checkpoint directory of the same model: the model
/// description, the image spec and every vision-tower tensor must equal the checkpoint's.
#[test]
#[ignore = "needs GAUDIUM_QWEN_GGUF and GAUDIUM_QWEN_DIR"]
fn qwen35_gguf_and_projector_match_the_checkpoint() {
    use super::qwen35;
    let gguf = PathBuf::from(std::env::var("GAUDIUM_QWEN_GGUF").expect("GAUDIUM_QWEN_GGUF"));
    let dir = PathBuf::from(std::env::var("GAUDIUM_QWEN_DIR").expect("GAUDIUM_QWEN_DIR"));
    let a = crate::model_text::ModelText::open(&gguf).unwrap().spec().unwrap();
    let b = crate::model_spec::ModelSpec::from_config_file(dir.join("config.json")).unwrap();
    assert_eq!(
        (a.family, a.hidden, a.intermediate, a.vocab, a.n_layers, a.n_heads, a.n_kv_heads),
        (b.family, b.hidden, b.intermediate, b.vocab, b.n_layers, b.n_heads, b.n_kv_heads)
    );
    assert_eq!((a.head_dim, a.rotary_dim, a.rms_eps, a.rope_theta), (b.head_dim, b.rotary_dim, b.rms_eps, b.rope_theta));
    assert_eq!(a.layer_types, b.layer_types);
    assert_eq!((a.gdn_k_heads, a.gdn_v_heads, a.gdn_k_dim, a.gdn_v_dim, a.gdn_conv_k), (b.gdn_k_heads, b.gdn_v_heads, b.gdn_k_dim, b.gdn_v_dim, b.gdn_conv_k));
    assert_eq!((a.has_vision, a.text_prefix.as_str()), (b.has_vision, b.text_prefix.as_str()));
    // the image spec (the GGUF form takes no video: the file carries no video processor)
    let mut va = crate::vision::VisionSpec::from_model_dir(&gguf).unwrap();
    let mut vb = crate::vision::VisionSpec::from_model_dir(&dir).unwrap();
    va.video = None;
    vb.video = None;
    assert_eq!(va, vb);
    // every tower tensor, byte for byte
    let (gs, _) = qwen35::open_store(&gguf, false).unwrap();
    let cs = SafetensorsStore::open(&dir).unwrap();
    let mut n = 0;
    for name in cs.names().into_iter().filter(|n| n.starts_with("model.visual.")) {
        let x = gs.get(name).unwrap_or_else(|_| panic!("GGUF store has no {name}"));
        let y = cs.get(name).unwrap();
        assert_eq!((&x.dtype, &x.shape), (&y.dtype, &y.shape), "{name}");
        assert!(gs.tensor_data(name).unwrap() == cs.tensor_data(name).unwrap(), "{name}");
        n += 1;
    }
    assert!(n > 0);
}

/// Set `GAUDIUM_DFLASH2_GGUF` to a BF16 GGUF file of a DFlash2 drafter and
/// `GAUDIUM_DFLASH2_DIR` to the safetensors checkpoint of the same drafter: the drafter
/// configuration read from the file's metadata must equal the checkpoint's, and every tensor
/// of the checkpoint must come out of the GGUF store under its name, shape and dtype, byte for
/// byte, with nothing left over.
#[test]
#[ignore = "needs GAUDIUM_DFLASH2_GGUF and GAUDIUM_DFLASH2_DIR"]
fn dflash2_gguf_matches_the_checkpoint() {
    use crate::engine::qwen3::spec::dflash2::DFlash2Cfg;
    let gguf = PathBuf::from(std::env::var("GAUDIUM_DFLASH2_GGUF").expect("GAUDIUM_DFLASH2_GGUF"));
    let dir = PathBuf::from(std::env::var("GAUDIUM_DFLASH2_DIR").expect("GAUDIUM_DFLASH2_DIR"));
    assert!(super::dflash2::is_dflash_gguf(&gguf));
    assert!(!super::dflash2::is_dflash_gguf(&dir));
    let (text, gs) = super::dflash2::open(&gguf).unwrap();
    let a = DFlash2Cfg::from_json(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let b = DFlash2Cfg::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap())
        .unwrap();
    assert_eq!(a, b);
    let cs = SafetensorsStore::open(&dir).unwrap();
    let mut names: Vec<&str> = cs.names();
    names.sort();
    let mut got: Vec<&str> = gs.names();
    got.sort();
    assert_eq!(got, names);
    for name in names {
        let (x, y) = (gs.get(name).unwrap(), cs.get(name).unwrap());
        assert_eq!((&x.dtype, &x.shape), (&y.dtype, &y.shape), "{name}");
        assert!(gs.tensor_data(name).unwrap() == cs.tensor_data(name).unwrap(), "{name}");
    }
}

#[test]
fn dflash2_names_map_every_drafter_tensor_and_nothing_else() {
    use super::dflash2::checkpoint_name as n;
    assert_eq!(n("fc.weight").as_deref(), Some("fc.weight"));
    assert_eq!(n("enc.output_norm.weight").as_deref(), Some("hidden_norm.weight"));
    assert_eq!(n("output_norm.weight").as_deref(), Some("norm.weight"));
    assert_eq!(
        n("selector_successor.weight").as_deref(),
        Some("candidate_selector.successor_codebook")
    );
    assert_eq!(
        n("blk.4.ffn_conv_base").as_deref(),
        Some("layers.4.mlp_conv.base_kernel")
    );
    assert_eq!(
        n("blk.0.attn_output.weight").as_deref(),
        Some("layers.0.self_attn.o_proj.weight")
    );
    assert_eq!(n("blk.x.attn_q.weight"), None);
    assert_eq!(n("blk.0.attn_qkv.weight"), None);
    assert_eq!(n("token_embd.weight"), None);
}

#[test]
fn a_dflash2_drafter_directory_of_one_file_is_found_and_a_huge_layer_count_refused() {
    let dir = temp_dir("dflash_dir");
    let mut d = Builder::new();
    d.kv_str("general.architecture", "dflash")
        .kv_raw("dflash.block_count", 10, &(1u64 << 40).to_le_bytes())
        .tensor("fc.weight", &[4], GgmlType::F32, f32_bytes(&[0.0; 4]));
    let file = dir.join("drafter.gguf");
    fs::write(&file, d.build()).unwrap();
    // the file, and a directory holding only it
    assert!(super::dflash2::is_dflash_gguf(&file));
    assert!(super::dflash2::is_dflash_gguf(&dir));
    // a layer count from the file larger than its tensors is refused, never allocated
    let e = match super::dflash2::open(&dir) {
        Ok(_) => panic!("a block_count of 2^40 was accepted"),
        Err(e) => e,
    };
    assert!(e.contains("block_count"), "{e}");
    // a directory with another file beside the drafter is not a directory of one
    fs::write(dir.join("x.gguf"), sample().build()).unwrap();
    assert!(!super::dflash2::is_dflash_gguf(&dir));
    fs::remove_dir_all(&dir).unwrap();
}

/// Set `GAUDIUM_QWEN_MOE_GGUF` to a BF16 GGUF file of a Qwen3.5 / 3.6 mixture-of-experts model
/// and `GAUDIUM_QWEN_MOE_DIR` to a checkpoint directory of the same model (BF16, or block-FP8
/// with `weight_scale_inv`): the model description must equal the checkpoint's (precision and
/// vision tower aside), and every text tensor of the checkpoint must be in the GGUF store under
/// its name and shape, with the same values (BF16) or within block-FP8 rounding of them (an
/// FP8 checkpoint, dequantised per 128 x 128 block). The routed experts are compared for three
/// experts of every layer (the first, the second and the last); the other experts are views of
/// the same stacked tensors.
#[test]
#[ignore = "needs GAUDIUM_QWEN_MOE_GGUF and GAUDIUM_QWEN_MOE_DIR"]
fn qwen35_moe_gguf_matches_the_checkpoint() {
    use super::dequant::e4m3fn_to_f32;
    use super::qwen35;
    let gguf =
        PathBuf::from(std::env::var("GAUDIUM_QWEN_MOE_GGUF").expect("GAUDIUM_QWEN_MOE_GGUF"));
    let dir = PathBuf::from(std::env::var("GAUDIUM_QWEN_MOE_DIR").expect("GAUDIUM_QWEN_MOE_DIR"));
    let a = crate::model_text::ModelText::open(&gguf).unwrap().spec().unwrap();
    let b = crate::model_spec::ModelSpec::from_config_file(dir.join("config.json")).unwrap();
    assert!(b.is_moe());
    assert_eq!(
        (a.family, a.hidden, a.vocab, a.n_layers, a.n_heads, a.n_kv_heads, a.head_dim),
        (b.family, b.hidden, b.vocab, b.n_layers, b.n_heads, b.n_kv_heads, b.head_dim)
    );
    assert_eq!(
        (a.n_experts, a.experts_per_tok, a.moe_intermediate, a.intermediate),
        (b.n_experts, b.experts_per_tok, b.moe_intermediate, b.intermediate)
    );
    assert_eq!(
        (a.rotary_dim, a.rms_eps, a.rope_theta, a.attn_gate, a.norm_plus1),
        (b.rotary_dim, b.rms_eps, b.rope_theta, b.attn_gate, b.norm_plus1)
    );
    assert_eq!((&a.architecture, &a.model_type), (&b.architecture, &b.model_type));
    assert_eq!(a.layer_types, b.layer_types);
    assert_eq!(
        (a.gdn_k_heads, a.gdn_v_heads, a.gdn_k_dim, a.gdn_v_dim, a.gdn_conv_k),
        (b.gdn_k_heads, b.gdn_v_heads, b.gdn_k_dim, b.gdn_v_dim, b.gdn_conv_k)
    );
    assert_eq!((a.tie_word_embeddings, &a.text_prefix), (b.tie_word_embeddings, &b.text_prefix));
    // the file's end tokens are those of `generation_config.json` (end of turn as well):
    // `config.json`'s are among them
    assert!(
        b.eos_token_ids.iter().all(|t| a.eos_token_ids.contains(t)),
        "{:?} / {:?}",
        a.eos_token_ids,
        b.eos_token_ids
    );

    let (gs, head) = qwen35::open_store(&gguf, false).unwrap();
    assert!(crate::decisions::qgm_has_head(head), "the GGUF carries its MTP block");
    let cs = SafetensorsStore::open(&dir).unwrap();
    let last = b.n_experts - 1;
    let sampled = |n: &str| match n.split_once(".mlp.experts.") {
        Some((_, rest)) => {
            let e: u64 = rest.split('.').next().unwrap().parse().unwrap();
            e == 0 || e == 1 || e == last
        }
        None => true,
    };
    let (mut exact, mut fp8, mut worst) = (0, 0, 0f64);
    for name in cs.names() {
        if name.contains(".visual.") || name.ends_with("_scale_inv") || !sampled(name) {
            continue;
        }
        let y = cs.get(name).unwrap();
        let x = gs.get(name).unwrap_or_else(|_| panic!("the GGUF store has no {name}"));
        assert_eq!(x.shape, y.shape, "{name}");
        let n = y.shape.iter().product::<u64>() as usize;
        let mut got = vec![0f32; n];
        match &x.lazy {
            Some(l) => l
                .try_rows_f32(0, x.shape[0], &mut got)
                .unwrap_or_else(|e| panic!("{name}: {e}")),
            None => {
                assert_eq!(x.dtype, "BF16", "{name}");
                let raw = gs.tensor_data(name).unwrap();
                for (g, c) in got.iter_mut().zip(raw.chunks_exact(2)) {
                    *g = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
                }
            }
        }
        match y.dtype.as_str() {
            "BF16" => {
                let raw = cs.tensor_data(name).unwrap();
                let want: Vec<f32> = raw
                    .chunks_exact(2)
                    .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                    .collect();
                // a norm the file holds in F32 (`1 + w` form) differs from the BF16 value by
                // its own rounding only
                let bad = got
                    .iter()
                    .zip(&want)
                    .filter(|(g, w)| (*g - *w).abs() > 1e-6 * w.abs().max(1.0))
                    .count();
                assert_eq!(bad, 0, "{name}: {bad} of {n} values differ");
                exact += 1;
            }
            "F8_E4M3" => {
                let codes = cs.tensor_data(name).unwrap();
                let sname = format!("{name}_scale_inv");
                let st = cs.get(&sname).unwrap();
                let sraw = cs.tensor_data(&sname).unwrap();
                assert_eq!(st.dtype, "BF16", "{sname}");
                let (rows, cols) = (y.shape[0] as usize, y.shape[1] as usize);
                let sc = st.shape[1] as usize;
                let scale = |r: usize, c: usize| {
                    let k = 2 * ((r / 128) * sc + c / 128);
                    f32::from_bits((u16::from_le_bytes([sraw[k], sraw[k + 1]]) as u32) << 16)
                };
                let (mut num, mut den) = (0f64, 0f64);
                for r in 0..rows {
                    for c in 0..cols {
                        let w = e4m3fn_to_f32(codes[r * cols + c]) * scale(r, c);
                        let d = (got[r * cols + c] - w) as f64;
                        num += d * d;
                        den += (got[r * cols + c] as f64).powi(2);
                    }
                }
                // E4M3 keeps 3 mantissa bits: a few percent of relative error; a wrong row
                // order or expert would be of the order of the values themselves
                let rel = (num / den.max(f64::MIN_POSITIVE)).sqrt();
                assert!(rel < 0.08, "{name}: relative RMS {rel:.4} against the FP8 checkpoint");
                worst = worst.max(rel);
                fp8 += 1;
            }
            other => panic!("{name}: checkpoint dtype {other}"),
        }
    }
    eprintln!("{exact} tensors equal, {fp8} FP8 tensors within block-FP8 rounding (worst relative RMS {worst:.4})");
    // a BF16 checkpoint has no FP8 tensors; either form has exact (norm, BF16) ones
    assert!(exact > 0, "no tensor compared exactly ({fp8} FP8 ones)");
}

/// The block a server plans a GGUF drafter's lookup step with is the file's own, read as the load
/// reads it (not a guess from a missing `config.json`).
#[test]
fn a_gguf_drafter_gives_the_server_its_block_width() {
    use crate::engine::qwen3::spec::dflash2::DFlash2Cfg;
    let dir = temp_dir("dflash_block");
    let i32_array = |v: &[i32]| {
        let mut b = 5u32.to_le_bytes().to_vec();
        b.extend_from_slice(&(v.len() as u64).to_le_bytes());
        v.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
        b
    };
    let mut d = Builder::new();
    d.kv_str("general.architecture", "dflash")
        .kv_u32("dflash.block_count", 5)
        .kv_u32("dflash.block_size", 8)
        .kv_u32("dflash.conv_group_size", 16)
        .kv_u32("dflash.conv_kernel_size", 2)
        .kv_u32("dflash.selector_rank", 256)
        .kv_u32("dflash.selector_top_k", 16)
        .kv_raw("dflash.target_layers", 9, &i32_array(&[6, 20, 34, 48, 62]))
        .kv_u32("dflash.attention.head_count", 32)
        .kv_u32("dflash.attention.head_count_kv", 8)
        .kv_u32("dflash.attention.key_length", 128)
        .kv_raw("dflash.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes())
        .kv_u32("dflash.attention.sliding_window", 2048)
        .kv_raw("dflash.rope.freq_base", 6, &1e7f32.to_le_bytes())
        .kv_u32("dflash.embedding_length", 5120)
        .kv_u32("dflash.feed_forward_length", 17408)
        .kv_u32("tokenizer.ggml.mask_token_id", 248070)
        .kv_str_array("tokenizer.ggml.tokens", &["a"; 8]);
    for i in 0..5 {
        d.tensor(&format!("blk.{i}.attn_norm.weight"), &[4], GgmlType::F32, f32_bytes(&[0.0; 4]));
    }
    fs::write(dir.join("drafter.gguf"), d.build()).unwrap();
    // no config.json here: the block is the file's metadata
    let c = DFlash2Cfg::of_drafter(&dir).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(c.block, 8);
    // a checkpoint directory: its config.json
    let ck = temp_dir("dflash_block_ck");
    fs::write(ck.join("config.json"), crate::engine::qwen3::spec::dflash2::tests::CFG_27B).unwrap();
    assert_eq!(DFlash2Cfg::of_drafter(&ck).unwrap().block, 8);
    // neither: an error, which the server's plan reads as "no block known"
    let none = temp_dir("dflash_block_none");
    assert!(DFlash2Cfg::of_drafter(&none).is_err());
    for p in [dir, ck, none] {
        fs::remove_dir_all(&p).unwrap();
    }
}

#[test]
fn zero_shard_split_filename_returns_loader_error() {
    let dir = temp_dir("zero_shard_split");
    let mut b = Builder::new();
    b.kv_str("general.architecture", "qwen3");
    let bytes = b.build();

    for name in ["model-00001-of-00000.gguf", "model-00000-of-00000.gguf"] {
        let p = dir.join(name);
        fs::write(&p, &bytes).unwrap();
        let e = Gguf::open(&p).unwrap_err();
        assert!(
            e.to_string().contains("0 shards"),
            "expected zero-shard loader error for {name}, got: {e}"
        );
    }

    fs::remove_dir_all(&dir).unwrap();
}
