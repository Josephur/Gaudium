//! Tensor-by-tensor comparison of two weight sources of one model (`gaudium --compare-weights`):
//! a checkpoint directory against a GGUF file of the same model, two GGUF files, or two
//! checkpoints. Each source is read the way the engine reads it: a checkpoint directory as its
//! safetensors, a GGUF model of a family whose names Gaudium maps (Qwen3.5 / 3.8) under the
//! checkpoint's names, shapes and element order (with the MTP head and the vision tower of the
//! files beside it that its loader takes), any other GGUF file under its own tensor names.
//!
//! Every tensor present in both is compared value by value in `f32`, as the engine's packers see
//! it: a lazy tensor registered as BF16 is rounded to BF16 first. The report gives, per tensor and
//! overall, how many values differ, the largest absolute difference and the relative RMS
//! difference (`sqrt(sum (a - b)^2 / sum b^2)`, with B as the reference), plus the tensors only
//! one side has and those whose shapes differ. Tensors are read in row chunks on several threads;
//! nothing is kept after its comparison, so the host memory used is a few chunks per thread.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::fp8::bf16_to_f32;
use crate::gguf::dequant::f16_to_f32;
use crate::safetensors::{SafetensorsStore, TensorMeta};

/// Values read per chunk of a tensor.
const CHUNK_VALUES: u64 = 1 << 22;

/// One tensor's comparison.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TensorDiff {
    pub name: String,
    pub values: u64,
    pub differ: u64,
    pub max_abs: f64,
    pub sq_err: f64,
    pub sq_ref: f64,
}

impl TensorDiff {
    /// `sqrt(sum (a - b)^2 / sum b^2)`; 0 for an all-zero reference with no difference.
    pub fn rel_rms(&self) -> f64 {
        rel_rms(self.sq_err, self.sq_ref)
    }
}

fn rel_rms(err: f64, reference: f64) -> f64 {
    if err == 0.0 {
        0.0
    } else if reference == 0.0 {
        f64::INFINITY
    } else {
        (err / reference).sqrt()
    }
}

/// The comparison of two sources.
#[derive(Debug, Default)]
pub struct Report {
    /// Tensors compared, in name order.
    pub tensors: Vec<TensorDiff>,
    pub only_a: Vec<String>,
    pub only_b: Vec<String>,
    /// `(name, shape in A, shape in B)`.
    pub shape_differs: Vec<(String, Vec<u64>, Vec<u64>)>,
    /// `(name, reason)`: present in both but not readable as numbers (e.g. an FP8 checkpoint
    /// tensor, which has no single value per element without its scale).
    pub not_compared: Vec<(String, String)>,
}

impl Report {
    pub fn values(&self) -> u64 {
        self.tensors.iter().map(|t| t.values).sum()
    }
    pub fn differ(&self) -> u64 {
        self.tensors.iter().map(|t| t.differ).sum()
    }
    pub fn max_abs(&self) -> f64 {
        self.tensors.iter().map(|t| t.max_abs).fold(0.0, f64::max)
    }
    pub fn rel_rms(&self) -> f64 {
        rel_rms(
            self.tensors.iter().map(|t| t.sq_err).sum(),
            self.tensors.iter().map(|t| t.sq_ref).sum(),
        )
    }
    /// True when every tensor is in both, with one shape and the same values.
    pub fn identical(&self) -> bool {
        self.differ() == 0
            && self.only_a.is_empty()
            && self.only_b.is_empty()
            && self.shape_differs.is_empty()
            && self.not_compared.is_empty()
    }

    /// The text report: the `list` tensors with the largest relative difference, then the
    /// summary.
    pub fn render(&self, a: &str, b: &str, list: usize) -> String {
        let mut out = String::new();
        let mut differing: Vec<&TensorDiff> = self.tensors.iter().filter(|t| t.differ > 0).collect();
        differing.sort_by(|x, y| y.rel_rms().total_cmp(&x.rel_rms()));
        for t in differing.iter().take(list) {
            out.push_str(&format!(
                "  {}: {} of {} values differ, max |a-b| {:.3e}, rel rms {:.3e}\n",
                t.name,
                t.differ,
                t.values,
                t.max_abs,
                t.rel_rms()
            ));
        }
        if differing.len() > list {
            out.push_str(&format!(
                "  ... {} more tensors differ\n",
                differing.len() - list
            ));
        }
        for (n, sa, sb) in &self.shape_differs {
            out.push_str(&format!("  {n}: shape {sa:?} in A, {sb:?} in B\n"));
        }
        for (n, why) in &self.not_compared {
            out.push_str(&format!("  {n}: not compared ({why})\n"));
        }
        let names = |v: &[String]| -> String {
            let mut s = v.iter().take(8).cloned().collect::<Vec<_>>().join(", ");
            if v.len() > 8 {
                s.push_str(&format!(", ... ({} in all)", v.len()));
            }
            s
        };
        if !self.only_a.is_empty() {
            out.push_str(&format!("  only in A: {}\n", names(&self.only_a)));
        }
        if !self.only_b.is_empty() {
            out.push_str(&format!("  only in B: {}\n", names(&self.only_b)));
        }
        let values = self.values();
        let differ = self.differ();
        out.push_str(&format!(
            "{}: A = {a}, B = {b}: {} tensors, {} values compared; {} differ ({:.4} %), max |a-b| {:.3e}, rel rms {:.3e}; {} only in A, {} only in B, {} of another shape, {} not compared",
            if self.identical() { "IDENTICAL" } else { "DIFFERENT" },
            self.tensors.len(),
            values,
            differ,
            if values == 0 { 0.0 } else { 100.0 * differ as f64 / values as f64 },
            self.max_abs(),
            self.rel_rms(),
            self.only_a.len(),
            self.only_b.len(),
            self.shape_differs.len(),
            self.not_compared.len(),
        ));
        out
    }
}

/// The weights of the model at `path` as the engine reads them (see the module text).
pub fn open_source(path: &Path) -> Result<SafetensorsStore, String> {
    if !crate::gguf::looks_like_gguf(path) {
        return SafetensorsStore::open(path).map_err(|e| format!("{}: {e}", path.display()));
    }
    let g = crate::gguf::Gguf::open(path).map_err(|e| e.to_string())?;
    let g = Arc::new(g);
    let mut store = SafetensorsStore::empty();
    if crate::gguf::qwen35::is_family(&g) {
        // the loader's own store: also the MTP head of an mtp*.gguf beside a model without one
        return crate::gguf::qwen35::open_store(path, false).map(|(s, _)| s);
    } else {
        crate::gguf::adapter::register_identity(&mut store, &g).map_err(|e| e.to_string())?;
    }
    Ok(store)
}

/// Whether `name` is selected by `filters` (every tensor when there are none).
fn selected(name: &str, filters: &[String]) -> bool {
    filters.is_empty() || filters.iter().any(|f| name.contains(f.as_str()))
}

/// Values per row of `meta` and its row count.
fn rows_of(meta: &TensorMeta) -> (u64, u64) {
    let rows = meta.shape.first().copied().unwrap_or(1);
    let rest: u64 = meta.shape.iter().skip(1).product();
    (rows, rest)
}

/// Whether a tensor of this dtype can be read as one number per element.
fn readable(meta: &TensorMeta) -> Result<(), String> {
    match meta.dtype.as_str() {
        "BF16" | "F32" | "F16" => Ok(()),
        other => Err(format!("dtype {other}")),
    }
}

/// Rows `[r0, r1)` of tensor `name` as `f32`, as a packer sees them.
fn read_rows(
    store: &SafetensorsStore,
    name: &str,
    meta: &TensorMeta,
    r0: u64,
    r1: u64,
    rest: u64,
    out: &mut Vec<f32>,
) -> Result<(), String> {
    let n = ((r1 - r0) * rest) as usize;
    out.resize(n, 0.0);
    if let Some(lazy) = &meta.lazy {
        if let Some(bytes) = lazy.mapped_bytes() {
            return decode(&meta.dtype, bytes, (r0 * rest) as usize, out);
        }
        return match meta.dtype.as_str() {
            // the BF16 rows the packer reads, rounded from the decoder's f32
            "BF16" => {
                let mut b = vec![0u16; n];
                lazy.try_rows_bf16(r0, r1, &mut b)
                    .map_err(|e| format!("{name}: {e}"))?;
                out.iter_mut()
                    .zip(&b)
                    .for_each(|(o, &x)| *o = bf16_to_f32(x));
                Ok(())
            }
            "F32" => lazy
                .try_rows_f32(r0, r1, out)
                .map_err(|e| format!("{name}: {e}")),
            other => Err(format!("{name}: lazy tensor of dtype {other}")),
        };
    }
    let bytes = store
        .tensor_bytes(name)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("{name}: not mapped"))?;
    decode(&meta.dtype, bytes, (r0 * rest) as usize, out)
}

/// Elements `[first, first + out.len())` of a tensor's bytes in `dtype`.
fn decode(dtype: &str, bytes: &[u8], first: usize, out: &mut [f32]) -> Result<(), String> {
    let width = match dtype {
        "BF16" | "F16" => 2,
        "F32" => 4,
        other => return Err(format!("dtype {other}")),
    };
    let lo = first * width;
    let hi = lo + out.len() * width;
    let src = bytes
        .get(lo..hi)
        .ok_or_else(|| format!("elements [{first}, +{}) outside the tensor", out.len()))?;
    match dtype {
        "BF16" => out
            .iter_mut()
            .zip(src.as_chunks::<2>().0)
            .for_each(|(o, c)| *o = bf16_to_f32(u16::from_le_bytes(*c))),
        "F16" => out
            .iter_mut()
            .zip(src.as_chunks::<2>().0)
            .for_each(|(o, c)| *o = f16_to_f32(u16::from_le_bytes(*c))),
        _ => out
            .iter_mut()
            .zip(src.as_chunks::<4>().0)
            .for_each(|(o, c)| *o = f32::from_le_bytes(*c)),
    }
    Ok(())
}

/// Compares one tensor present in both with one shape.
fn compare_tensor(
    a: &SafetensorsStore,
    b: &SafetensorsStore,
    name: &str,
    ma: &TensorMeta,
    mb: &TensorMeta,
) -> Result<TensorDiff, String> {
    let (rows, rest) = rows_of(mb);
    let step = (CHUNK_VALUES / rest.max(1)).max(1);
    let mut d = TensorDiff {
        name: name.to_string(),
        ..TensorDiff::default()
    };
    let (mut va, mut vb) = (Vec::new(), Vec::new());
    let mut r0 = 0;
    while r0 < rows {
        let r1 = (r0 + step).min(rows);
        read_rows(a, name, ma, r0, r1, rest, &mut va)?;
        read_rows(b, name, mb, r0, r1, rest, &mut vb)?;
        for (&x, &y) in va.iter().zip(&vb) {
            d.values += 1;
            let (x, y) = (x as f64, y as f64);
            d.sq_ref += y * y;
            // equal bits are equal values; two NaNs of one pattern count as equal
            if x.to_bits() != y.to_bits() {
                d.differ += 1;
                let e = (x - y).abs();
                d.max_abs = d.max_abs.max(if e.is_nan() { f64::INFINITY } else { e });
                d.sq_err += if e.is_finite() { e * e } else { f64::INFINITY };
            }
        }
        r0 = r1;
    }
    Ok(d)
}

/// Compares every tensor of `a` and `b` whose name contains one of `filters` (all when empty),
/// on `threads` threads.
pub fn compare(
    a: &SafetensorsStore,
    b: &SafetensorsStore,
    filters: &[String],
    threads: usize,
) -> Result<Report, String> {
    let mut report = Report::default();
    let mut work: Vec<(String, &TensorMeta, &TensorMeta)> = Vec::new();
    for name in a.names() {
        if !selected(name, filters) {
            continue;
        }
        let ma = a.get(name).map_err(|e| e.to_string())?;
        let Some(mb) = b.find(name) else {
            report.only_a.push(name.to_string());
            continue;
        };
        if ma.shape != mb.shape {
            report
                .shape_differs
                .push((name.to_string(), ma.shape.clone(), mb.shape.clone()));
            continue;
        }
        if let Err(why) = readable(ma).and_then(|_| readable(mb)) {
            report.not_compared.push((name.to_string(), why));
            continue;
        }
        work.push((name.to_string(), ma, mb));
    }
    for name in b.names() {
        if selected(name, filters) && a.find(name).is_none() {
            report.only_b.push(name.to_string());
        }
    }
    // largest first, so the long tensors do not finish last on one thread
    work.sort_by_key(|(_, _, m)| std::cmp::Reverse(m.shape.iter().product::<u64>()));
    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<Result<TensorDiff, String>>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some((name, ma, mb)) = work.get(k) else {
                    break;
                };
                let r = compare_tensor(a, b, name, ma, mb);
                done.lock().unwrap_or_else(|e| e.into_inner()).push(r);
            });
        }
    });
    let mut tensors = Vec::new();
    for r in done.into_inner().unwrap_or_else(|e| e.into_inner()) {
        tensors.push(r?);
    }
    tensors.sort_by(|x, y| x.name.cmp(&y.name));
    report.tensors = tensors;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st_bytes(tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
        let mut header = String::from("{");
        let mut payload = Vec::new();
        for (k, (name, dtype, shape, data)) in tensors.iter().enumerate() {
            if k > 0 {
                header.push(',');
            }
            let b = payload.len();
            payload.extend_from_slice(data);
            header.push_str(&format!(
                r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{b},{}]}}"#,
                payload.len()
            ));
        }
        header.push('}');
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&payload);
        out
    }

    fn bf16(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    fn store(dir: &Path, tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) -> SafetensorsStore {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), st_bytes(tensors)).unwrap();
        SafetensorsStore::open(dir).unwrap()
    }

    #[test]
    fn the_report_counts_values_tensors_and_shapes() {
        let root = std::env::temp_dir().join(format!("gaudium-wcmp-{}", std::process::id()));
        let a = store(
            &root.join("a"),
            &[
                ("same", "BF16", vec![2, 2], bf16(&[1.0, 2.0, 3.0, 4.0])),
                ("diff", "F32", vec![3], [1.0f32, 2.0, 3.0].iter().flat_map(|x| x.to_le_bytes()).collect()),
                ("shape", "BF16", vec![2], bf16(&[1.0, 2.0])),
                ("only_a", "BF16", vec![1], bf16(&[1.0])),
            ],
        );
        let b = store(
            &root.join("b"),
            &[
                ("same", "BF16", vec![2, 2], bf16(&[1.0, 2.0, 3.0, 4.0])),
                // the same values in BF16 bytes: the comparison is by value, not by dtype
                ("diff", "BF16", vec![3], bf16(&[1.0, 2.5, 3.0])),
                ("shape", "BF16", vec![1, 2], bf16(&[1.0, 2.0])),
                ("only_b", "BF16", vec![1], bf16(&[1.0])),
            ],
        );
        let r = compare(&a, &b, &[], 2).unwrap();
        assert_eq!(r.tensors.len(), 2);
        assert_eq!(r.values(), 7);
        assert_eq!(r.differ(), 1);
        assert_eq!(r.max_abs(), 0.5);
        let d = r.tensors.iter().find(|t| t.name == "diff").unwrap();
        assert!((d.rel_rms() - (0.25f64 / (1.0 + 6.25 + 9.0)).sqrt()).abs() < 1e-12);
        assert_eq!(r.only_a, vec!["only_a"]);
        assert_eq!(r.only_b, vec!["only_b"]);
        assert_eq!(r.shape_differs.len(), 1);
        assert!(!r.identical());
        assert!(r.render("A", "B", 4).starts_with("  diff: 1 of 3 values differ"));
        // a filter takes only the tensors whose names contain it
        let only = compare(&a, &b, &["same".to_string()], 1).unwrap();
        assert!(only.identical());
        assert_eq!(only.values(), 4);
        assert!(only.render("A", "B", 4).starts_with("IDENTICAL"));
        std::fs::remove_dir_all(&root).ok();
    }
}
