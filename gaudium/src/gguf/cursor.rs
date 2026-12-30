//! Bounds-checked binary cursor and header / KV / tensor-index parser for GGUF v2/v3 files.

use crate::decisions as v;

use super::file::TensorInfo;
use super::types::{GgmlType, ValueType};
use super::values::{decode_scalar, Span, Stored, Value};
use super::{err, GgufError, DEFAULT_ALIGNMENT, MAX_ALIGNMENT, MAX_ELEMS, MAX_NESTING, MAX_RANK};

/// Smallest tensor info record: name length, rank, type, offset.
const MIN_TENSOR_INFO: u64 = 8 + 4 + 4 + 8;
/// Smallest key/value record: key length, value type, a one-byte value.
const MIN_KV: u64 = 8 + 4 + 1;

pub(super) type Parsed = (u32, u64, u64, Vec<(String, Stored)>, Vec<TensorInfo>);

struct Cursor<'a> {
    b: &'a [u8],
    p: u64,
    file: &'a str,
}

impl<'a> Cursor<'a> {
    fn size(&self) -> u64 {
        self.b.len() as u64
    }
    fn left(&self) -> u64 {
        self.size().saturating_sub(self.p)
    }
    fn take(&mut self, n: u64, what: &dyn Fn() -> String) -> Result<&'a [u8], GgufError> {
        if !v::gg_span_ok(self.p, n, self.size()) {
            return Err(err(
                self.file,
                format!(
                    "truncated: {} needs {n} bytes at offset {}, the file has {}",
                    what(),
                    self.p,
                    self.size()
                ),
            ));
        }
        let s = self.p as usize;
        self.p = v::gg_pos_add(self.p, n);
        Ok(&self.b[s..self.p as usize])
    }
    fn u32(&mut self, what: &dyn Fn() -> String) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.take(4, what)?.try_into().unwrap()))
    }
    fn u64(&mut self, what: &dyn Fn() -> String) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.take(8, what)?.try_into().unwrap()))
    }
    fn str_span(&mut self, what: &dyn Fn() -> String) -> Result<Span, GgufError> {
        let n = self.u64(what)?;
        let start = self.p as usize;
        let b = self.take(n, what)?;
        Ok(Span {
            start,
            len: b.len(),
        })
    }
    fn string(&mut self, what: &dyn Fn() -> String) -> Result<String, GgufError> {
        let sp = self.str_span(what)?;
        std::str::from_utf8(&self.b[sp.start..sp.start + sp.len])
            .map(str::to_owned)
            .map_err(|_| err(self.file, format!("{} is not UTF-8", what())))
    }
    /// Advances over `n` elements of type `et`, checking every length.
    fn skip_array(
        &mut self,
        et: ValueType,
        n: u64,
        depth: u64,
        key: &str,
    ) -> Result<(), GgufError> {
        let what = || format!("array {key}");
        match et {
            ValueType::Str => {
                // every element carries at least its 8-byte length
                if !v::gg_count_fits(n, 8, self.left()) {
                    return Err(err(
                        self.file,
                        format!(
                            "array {key}: {n} strings cannot fit in the {} bytes left",
                            self.left()
                        ),
                    ));
                }
                for _ in 0..n {
                    let len = self.u64(&what)?;
                    self.take(len, &what)?;
                }
            }
            ValueType::Array => {
                if !v::gg_limit_ok(depth, MAX_NESTING) {
                    return Err(err(self.file, format!("array {key}: nested too deeply")));
                }
                // every element carries at least its type and count
                if !v::gg_count_fits(n, 12, self.left()) {
                    return Err(err(
                        self.file,
                        format!(
                            "array {key}: {n} nested arrays cannot fit in the {} bytes left",
                            self.left()
                        ),
                    ));
                }
                for _ in 0..n {
                    let et2 = self.u32(&what)?;
                    let et2 = ValueType::from_id(et2).ok_or_else(|| {
                        err(
                            self.file,
                            format!("array {key}: bad nested element type {et2}"),
                        )
                    })?;
                    let n2 = self.u64(&what)?;
                    let next_depth = v::gg_count_add(depth, 1)
                        .ok_or_else(|| err(self.file, format!("array {key}: nesting depth overflow")))?;
                    self.skip_array(et2, n2, next_depth, key)?;
                }
            }
            _ => {
                let sz = et.fixed_size().unwrap_or(0);
                if !v::gg_count_fits(n, sz, self.left()) {
                    return Err(err(
                        self.file,
                        format!(
                            "truncated: array {key} of {n} {} elements does not fit in the {} bytes left",
                            et.name(),
                            self.left()
                        ),
                    ));
                }
                self.take(v::gg_elem_offset(n, sz), &what)?;
            }
        }
        Ok(())
    }
}

pub(super) fn bad_version(version: u32) -> String {
    if version == 1 {
        "GGUF version 1 is not supported (32-bit lengths)".to_owned()
    } else if version & 0xFFFF == 0 {
        "big-endian GGUF is not supported".to_owned()
    } else {
        format!("unsupported GGUF version {version}")
    }
}

pub(super) fn bad_alignment(s: &Stored) -> String {
    format!("general.alignment {s:?} is not a power of two up to {MAX_ALIGNMENT}")
}

pub(super) fn parse(b: &[u8], file: &str) -> Result<Parsed, GgufError> {
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    return gaudium_base::both::run(
        gaudium_base::both::Part::Gguf,
        b.len(),
        || super::rattle::in_rust(b, file),
        || super::rattle::in_rattle(b, file),
    )
    .0;
    #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
    parse_in_rust(b, file)
}

pub(super) fn parse_in_rust(b: &[u8], file: &str) -> Result<Parsed, GgufError> {
    let mut c = Cursor { b, p: 0, file };
    let magic = c.take(4, &|| "magic".into())?;
    if magic != b"GGUF" {
        return Err(err(file, "not a GGUF file (magic)"));
    }
    let version = c.u32(&|| "version".into())?;
    if version != 2 && version != 3 {
        return Err(err(file, bad_version(version)));
    }
    let nt = c.u64(&|| "tensor count".into())?;
    let nkv = c.u64(&|| "key count".into())?;
    if !v::gg_count_fits(nt, MIN_TENSOR_INFO, c.left()) || !v::gg_count_fits(nkv, MIN_KV, c.left())
    {
        return Err(err(
            file,
            format!(
                "{nt} tensors and {nkv} keys cannot fit in a file of {} bytes",
                c.size()
            ),
        ));
    }

    let mut kvs: Vec<(String, Stored)> = Vec::with_capacity(nkv as usize);
    for k in 0..nkv {
        let key = c.string(&|| format!("key {k}"))?;
        if key.is_empty() {
            return Err(err(file, format!("key {k} is empty")));
        }
        if kvs.iter().any(|(e, _)| *e == key) {
            return Err(err(file, format!("key {key} appears twice")));
        }
        let what = || format!("value of {key}");
        let t = c.u32(&what)?;
        let vt = ValueType::from_id(t)
            .ok_or_else(|| err(file, format!("bad value type {t} for {key}")))?;
        let stored = match vt {
            ValueType::Str => {
                let sp = c.str_span(&what)?;
                if std::str::from_utf8(&b[sp.start..sp.start + sp.len]).is_err() {
                    return Err(err(file, format!("value of {key} is not UTF-8")));
                }
                Stored::Str(sp)
            }
            ValueType::Array => {
                let et = c.u32(&what)?;
                let elem = ValueType::from_id(et)
                    .ok_or_else(|| err(file, format!("bad array element type {et} for {key}")))?;
                let count = c.u64(&what)?;
                let start = c.p as usize;
                c.skip_array(elem, count, 0, &key)?;
                Stored::Array {
                    elem,
                    count,
                    body: Span {
                        start,
                        len: c.p as usize - start,
                    },
                }
            }
            _ => {
                let sz = vt.fixed_size().unwrap_or(0);
                let raw = c.take(sz, &what)?;
                match decode_scalar(vt, raw) {
                    Value::UInt(u, t) => Stored::U64(u, t),
                    Value::Int(i, t) => Stored::I64(i, t),
                    Value::Float(f, t) => Stored::F64(f, t),
                    Value::Bool(x) => Stored::Bool(x),
                    _ => unreachable!("fixed-size types decode to scalars"),
                }
            }
        };
        kvs.push((key, stored));
    }

    let mut alignment = DEFAULT_ALIGNMENT;
    if let Some((_, s)) = kvs.iter().find(|(k, _)| k == "general.alignment") {
        let a = match *s {
            Stored::U64(u, _) => Some(u),
            Stored::I64(i, _) => u64::try_from(i).ok(),
            _ => None,
        };
        match a {
            Some(a) if v::gg_alignment_ok(a, MAX_ALIGNMENT) => alignment = a,
            _ => return Err(err(file, bad_alignment(s))),
        }
    }

    let mut infos = Vec::with_capacity(nt as usize);
    for k in 0..nt {
        let name = c.string(&|| format!("name of tensor {k}"))?;
        let what = || format!("tensor {name}");
        let nd = c.u32(&what)? as u64;
        if !v::gg_limit_ok(nd, MAX_RANK) || !v::gg_limit_ok(1, nd) {
            return Err(err(
                file,
                format!("tensor {name}: rank {nd} (1 to {MAX_RANK} allowed)"),
            ));
        }
        let mut dims = Vec::with_capacity(nd as usize);
        let mut n: u64 = 1;
        for _ in 0..nd {
            let d = c.u64(&what)?;
            if !v::gg_dim_ok(n, d, MAX_ELEMS) {
                return Err(err(
                    file,
                    format!(
                        "tensor {name}: dimension {d} (dims so far {dims:?}) gives a zero or too large element count"
                    ),
                ));
            }
            n = v::gg_dim_step(n, d);
            dims.push(d);
        }
        let t = c.u32(&what)?;
        let offset = c.u64(&what)?;
        infos.push((name, dims, n, t, offset));
    }

    let pad = v::gg_pad(c.p, alignment);
    let data_start = if nt > 0 {
        if !v::gg_span_ok(c.p, pad, c.size()) {
            return Err(err(file, "no tensor data after the index"));
        }
        v::gg_pos_add(c.p, pad)
    } else {
        c.p
    };
    let avail = c.size().saturating_sub(data_start);

    let mut tensors = Vec::with_capacity(infos.len());
    for (name, dims, n, t, offset) in infos {
        let ty = GgmlType::from_id(t)
            .ok_or_else(|| err(file, format!("tensor {name}: unknown ggml type {t}")))?;
        let ti = ty.info();
        if !v::gg_blocks_ok(dims[0], ti.block_weights) {
            return Err(err(
                file,
                format!(
                    "tensor {name}: innermost dimension {} is not a multiple of the {} block ({} weights)",
                    dims[0], ti.name, ti.block_weights
                ),
            ));
        }
        if !v::gg_nbytes_ok(dims[0], n, ti.block_weights, ti.block_bytes, avail) {
            return Err(err(
                file,
                format!(
                    "tensor {name}: {n} {} weights do not fit in the {avail}-byte data section",
                    ti.name
                ),
            ));
        }
        let nbytes = v::gg_nbytes(n, ti.block_weights, ti.block_bytes);
        if !v::gg_place_ok(offset, nbytes, alignment, avail) {
            return Err(err(
                file,
                if v::gg_span_ok(offset, nbytes, avail) {
                    format!(
                        "tensor {name}: offset {offset} is not a multiple of the alignment {alignment}"
                    )
                } else {
                    format!(
                        "tensor {name}: data [{offset}, +{nbytes}) lies outside the {avail}-byte data section"
                    )
                },
            ));
        }
        tensors.push(TensorInfo {
            name,
            dims,
            ty,
            offset,
            nbytes,
            n_elems: n,
            shard: 0,
            abs: v::gg_pos_add(data_start, offset),
        });
    }
    Ok((version, alignment, data_start, kvs, tensors))
}
