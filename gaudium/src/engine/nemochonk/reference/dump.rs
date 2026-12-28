//! Minimal dependency-free NumPy `.npy` v1.0 writer/reader and reference dump I/O.
//!
//! Used by the 32-bit processor reference to save per-block activations, router choices, sparse
//! indexer scores/indices, final logits, MTP drafts, and vision outputs in a format readable
//! directly from both Rust ([`RefDumpReader`]) and Python (`numpy.load`).

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

/// Raw typed `.npy` array loaded into host memory.
#[derive(Debug, Clone, PartialEq)]
pub struct NpyArray<T> {
    pub shape: Vec<usize>,
    pub data: Vec<T>,
}

fn format_shape_tuple(shape: &[usize]) -> String {
    match shape.len() {
        0 => "()".to_owned(),
        1 => format!("({},)", shape[0]),
        _ => {
            let parts: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            format!("({})", parts.join(", "))
        }
    }
}

fn write_npy_raw(path: &Path, descr: &str, shape: &[usize], raw_le: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let shape_str = format_shape_tuple(shape);
    let mut header = format!(
        "{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}"
    );
    // NPY v1.0: 6 magic + 2 version + 2 header_len + header_bytes must be 64-byte aligned.
    let prefix_len = 10usize;
    let rem = (prefix_len + header.len() + 1) % 64;
    let pad = if rem == 0 { 0 } else { 64 - rem };
    for _ in 0..pad {
        header.push(' ');
    }
    header.push('\n');
    let hdr_len = u16::try_from(header.len())
        .map_err(|_| format!("npy header too large ({} bytes)", header.len()))?;

    let mut f = fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    f.write_all(NPY_MAGIC)
        .and_then(|_| f.write_all(&[1u8, 0u8]))
        .and_then(|_| f.write_all(&hdr_len.to_le_bytes()))
        .and_then(|_| f.write_all(header.as_bytes()))
        .and_then(|_| f.write_all(raw_le))
        .map_err(|e| format!("write {}: {e}", path.display()))
}

fn read_npy_raw(path: &Path, expected_descr: &str, elem_bytes: usize) -> Result<(Vec<usize>, Vec<u8>), String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 10 || &bytes[0..6] != NPY_MAGIC {
        return Err(format!("{}: invalid NPY magic", path.display()));
    }
    let major = bytes[6];
    let (hdr_start, hdr_len) = match major {
        1 => (10usize, u16::from_le_bytes([bytes[8], bytes[9]]) as usize),
        2 => {
            if bytes.len() < 12 {
                return Err(format!("{}: truncated NPY v2 header", path.display()));
            }
            (
                12usize,
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            )
        }
        other => return Err(format!("{}: unsupported NPY version {other}", path.display())),
    };
    let data_start = hdr_start + hdr_len;
    if data_start > bytes.len() {
        return Err(format!("{}: NPY header past EOF", path.display()));
    }
    let hdr = std::str::from_utf8(&bytes[hdr_start..data_start])
        .map_err(|e| format!("{}: non-UTF8 NPY header: {e}", path.display()))?;

    let descr_needle = format!("'descr': '{expected_descr}'");
    if !hdr.contains(&descr_needle) {
        return Err(format!(
            "{}: expected {descr_needle} in NPY header {hdr:?}",
            path.display()
        ));
    }
    if hdr.contains("'fortran_order': True") {
        return Err(format!("{}: Fortran-order NPY unsupported", path.display()));
    }
    let shape_pos = hdr
        .find("'shape':")
        .ok_or_else(|| format!("{}: missing shape in NPY header", path.display()))?;
    let rest = &hdr[shape_pos + 8..];
    let lp = rest
        .find('(')
        .ok_or_else(|| format!("{}: malformed shape tuple", path.display()))?;
    let rp = rest[lp..]
        .find(')')
        .ok_or_else(|| format!("{}: unclosed shape tuple", path.display()))?;
    let inner = rest[lp + 1..lp + rp].trim();
    let mut shape = Vec::new();
    if !inner.is_empty() {
        for part in inner.split(',') {
            let p = part.trim();
            if !p.is_empty() {
                let d: usize = p
                    .parse()
                    .map_err(|_| format!("{}: bad shape dim {p:?}", path.display()))?;
                shape.push(d);
            }
        }
    }
    let expected_elems = shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or_else(|| {
        format!("{}: shape product overflow", path.display())
    })?;
    let expected_bytes = expected_elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| format!("{}: byte size overflow", path.display()))?;
    let payload = &bytes[data_start..];
    if payload.len() != expected_bytes {
        return Err(format!(
            "{}: payload length {} != expected {expected_bytes} for shape {shape:?}",
            path.display(),
            payload.len()
        ));
    }
    Ok((shape, payload.to_vec()))
}

/// Writes an `f32` tensor in little-endian `.npy` v1.0 format.
pub fn write_npy_f32(path: &Path, shape: &[usize], data: &[f32]) -> Result<(), String> {
    let expected: usize = shape.iter().product();
    if data.len() != expected {
        return Err(format!(
            "write_npy_f32 {}: data len {} != shape {shape:?} ({expected})",
            path.display(),
            data.len()
        ));
    }
    let mut raw = Vec::with_capacity(data.len() * 4);
    for &x in data {
        raw.extend_from_slice(&x.to_le_bytes());
    }
    write_npy_raw(path, "<f4", shape, &raw)
}

/// Writes an `i32` tensor in little-endian `.npy` v1.0 format.
pub fn write_npy_i32(path: &Path, shape: &[usize], data: &[i32]) -> Result<(), String> {
    let expected: usize = shape.iter().product();
    if data.len() != expected {
        return Err(format!(
            "write_npy_i32 {}: data len {} != shape {shape:?} ({expected})",
            path.display(),
            data.len()
        ));
    }
    let mut raw = Vec::with_capacity(data.len() * 4);
    for &x in data {
        raw.extend_from_slice(&x.to_le_bytes());
    }
    write_npy_raw(path, "<i4", shape, &raw)
}

/// Reads an `f32` `.npy` file.
pub fn read_npy_f32(path: &Path) -> Result<NpyArray<f32>, String> {
    let (shape, raw) = read_npy_raw(path, "<f4", 4)?;
    let data: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(NpyArray { shape, data })
}

/// Reads an `i32` `.npy` file.
pub fn read_npy_i32(path: &Path) -> Result<NpyArray<i32>, String> {
    let (shape, raw) = read_npy_raw(path, "<i4", 4)?;
    let data: Vec<i32> = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(NpyArray { shape, data })
}

/// Reader for a saved prompt dump directory produced by the 32-bit processor reference.
#[derive(Debug, Clone)]
pub struct RefDumpReader {
    dir: PathBuf,
}

impl RefDumpReader {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref().to_path_buf();
        if !dir.is_dir() {
            return Err(format!("reference dump dir not found: {}", dir.display()));
        }
        Ok(Self { dir })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn meta_json(&self) -> Result<String, String> {
        let p = self.dir.join("meta.json");
        fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))
    }

    pub fn load_f32(&self, rel: &str) -> Result<NpyArray<f32>, String> {
        read_npy_f32(&self.dir.join(rel))
    }

    pub fn load_i32(&self, rel: &str) -> Result<NpyArray<i32>, String> {
        read_npy_i32(&self.dir.join(rel))
    }

    pub fn block_streams_out(&self, prefix: &str, block_idx: usize) -> Result<NpyArray<f32>, String> {
        self.load_f32(&format!("{prefix}_block_{block_idx:02}_streams_out.npy"))
    }

    pub fn block_mixer_out(&self, prefix: &str, block_idx: usize) -> Result<NpyArray<f32>, String> {
        self.load_f32(&format!("{prefix}_block_{block_idx:02}_mixer_out.npy"))
    }

    pub fn block_ffn_out(&self, prefix: &str, block_idx: usize) -> Result<NpyArray<f32>, String> {
        self.load_f32(&format!("{prefix}_block_{block_idx:02}_ffn_out.npy"))
    }

    pub fn block_router_indices(&self, prefix: &str, block_idx: usize) -> Result<NpyArray<i32>, String> {
        self.load_i32(&format!("{prefix}_block_{block_idx:02}_router_indices.npy"))
    }

    pub fn block_router_weights(&self, prefix: &str, block_idx: usize) -> Result<NpyArray<f32>, String> {
        self.load_f32(&format!("{prefix}_block_{block_idx:02}_router_weights.npy"))
    }

    pub fn block_sparse_indices(&self, prefix: &str, block_idx: usize) -> Result<NpyArray<i32>, String> {
        self.load_i32(&format!("{prefix}_block_{block_idx:02}_sparse_indices.npy"))
    }

    pub fn block_indexer_scores(&self, prefix: &str, block_idx: usize) -> Result<NpyArray<f32>, String> {
        self.load_f32(&format!("{prefix}_block_{block_idx:02}_indexer_scores.npy"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_f32_and_i32_round_trip() {
        let dir = std::env::temp_dir().join(format!("gaudium-npy-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let f_path = dir.join("a.npy");
        let f_vals = vec![-1.5f32, 0.0, 2.25, 1e-6, 42.0, -0.125];
        write_npy_f32(&f_path, &[2, 3], &f_vals).unwrap();
        let got_f = read_npy_f32(&f_path).unwrap();
        assert_eq!(got_f.shape, vec![2, 3]);
        assert_eq!(got_f.data, f_vals);

        let i_path = dir.join("b.npy");
        let i_vals = vec![0i32, -1, 511, 2048];
        write_npy_i32(&i_path, &[4], &i_vals).unwrap();
        let got_i = read_npy_i32(&i_path).unwrap();
        assert_eq!(got_i.shape, vec![4]);
        assert_eq!(got_i.data, i_vals);

        let reader = RefDumpReader::open(&dir).unwrap();
        assert_eq!(reader.load_f32("a.npy").unwrap(), got_f);
        assert_eq!(reader.load_i32("b.npy").unwrap(), got_i);

        let _ = fs::remove_dir_all(&dir);
    }
}
