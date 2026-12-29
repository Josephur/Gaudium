//! Gaudi 2 FP8 (`fp8_143` = E4M3, bias 7, max finite 240.0, exp 15 = NaN/Inf) & BF16 numerics.
//!
//! Per-output-channel symmetric power-of-two weight quantization,
//! static activation scale tables, and atomic disk cache persistence.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Write as _};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(test)]
use std::thread;

/// Gaudi 2 `fp8_143` maximum finite representable magnitude (`S.1110.111` = 240.0).
pub const FP8_MAX: f32 = 240.0;

/// Headroom of a calibrated activation scale over the largest magnitude seen.
pub const ACT_MARGIN: f32 = 2.0;

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round-to-nearest-even `f32 -> bf16`.
#[inline]
pub fn f32_to_bf16_rne(f: f32) -> u16 {
    let u = f.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((u >> 16) | 0x0040) as u16; // preserve quiet NaN
    }
    let rounded = u.wrapping_add(0x7FFF + ((u >> 16) & 1));
    (rounded >> 16) as u16
}

/// Round-to-nearest-even `f32 -> Gaudi 2 fp8_143` (E4M3, bias 7, max finite 240.0 = `0x77`).
/// Magnitudes >= 248.0 saturate to `0x77 | sign`; NaN encodes as `0x7F | sign`.
#[inline]
pub fn f32_to_e4m3(f: f32) -> u8 {
    let sign: u8 = if f.is_sign_negative() { 0x80 } else { 0x00 };
    let a = f.abs();
    if a.is_nan() {
        return 0x7F | sign;
    }
    if a >= 248.0 {
        return 0x77 | sign;
    }
    let min_normal = f32::from_bits((127 - 6) << 23); // 2^-6
    if a < min_normal {
        let m = (a * 512.0).round_ties_even() as i32;
        if m >= 8 {
            return sign | (1 << 3);
        }
        return sign | (m as u8);
    }
    let bits = a.to_bits();
    let mut e = ((bits >> 23) as i32) - 127;
    let frac_bits = bits & 0x007F_FFFF;
    let frac = (frac_bits as f32) / 8_388_608.0; // in [0, 1)
    let mut mant = (frac * 8.0).round_ties_even() as i32;
    if mant == 8 {
        mant = 0;
        e += 1;
    }
    let be = e + 7;
    if be > 15 || (be == 15 && mant > 6) {
        return 0x77 | sign;
    }
    sign | ((be as u8) << 3) | (mant as u8)
}

/// Exact decode of Gaudi 2 `fp8_143` to `f32`.
#[inline]
pub fn e4m3_to_f32(v: u8) -> f32 {
    let s = if (v & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let be = ((v >> 3) & 0x0F) as i32;
    let mant = (v & 0x07) as f32;
    if be == 0 {
        return s * mant * (1.0f32 / 512.0f32); // mant * 2^-9
    }
    if be == 15 && (v & 0x07) == 7 {
        return f32::NAN;
    }
    let exp_scale = f32::from_bits(((be - 7 + 127) as u32) << 23);
    s * (1.0 + mant / 8.0) * exp_scale
}

#[inline]
pub fn pow2_ceil(s: f32) -> f32 {
    2.0f32.powi(s.log2().ceil() as i32)
}

#[inline]
pub fn pow2_floor(s: f32) -> f32 {
    2.0f32.powi(s.log2().floor() as i32)
}

/// The smallest scale a row (or a matrix) of weights gets, 2^-60: its reciprocal, and its product
/// with activation scales down to 2^-66, are normal numbers.
pub const MIN_WEIGHT_SCALE: f32 = f32::from_bits((127 - 60) << 23);

/// `amax / 240`, from which the scale of weights with the largest magnitude `amax` is made; `None`
/// when they are all zero or too small to count (below 240 * 2^-60, 2e-16). Those keep scale 1,
/// and their codes are zeros.
// TODO(rusty-bends-overhaul): every scale of a conversion is a normal number >= MIN_WEIGHT_SCALE.
#[inline]
pub fn weight_scale_quotient(amax: f32) -> Option<f32> {
    let q = amax / FP8_MAX;
    (q >= MIN_WEIGHT_SCALE && q.is_finite()).then_some(q)
}

/// Whether `scale` can be what a conversion saved: a file of an earlier version may hold rows with
/// scale 0, infinity or a tiny number, which no load can use.
// TODO(rusty-bends-overhaul): an entry with one unusable scale counts as absent for every reader.
fn usable_scales(scale: &[f32]) -> bool {
    scale.iter().all(|s| s.is_finite() && *s >= MIN_WEIGHT_SCALE)
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RowStats {
    pub amax_min: f32,
    pub amax_max: f32,
    pub log2_mean: f64,
    pub n_subnormal: usize,
}

/// Per-output-channel symmetric power-of-two quantization of a BF16 `[n, k]` weight matrix.
/// Returns `(w8 [n*k], scale [n], stats)` where `scale[row]` is the power-of-two dequant multiplier.
/// A weight that is infinite or not a number is an error naming its row.
// TODO(rusty-bends-overhaul): no code of a returned matrix stands for a NaN or an infinity.
pub fn quantize_rows_bf16(
    weights_bf16: &[u16],
    n: usize,
    k: usize,
    nthreads: usize,
) -> Result<(Vec<u8>, Vec<f32>, RowStats), String> {
    assert_eq!(weights_bf16.len(), n * k);
    let mut w8 = vec![0u8; n * k];
    let mut scale = vec![1.0f32; n];
    if n == 0 || k == 0 {
        return Ok((w8, scale, RowStats::default()));
    }
    let threads = nthreads.clamp(1, n);
    let mut amaxv = vec![0.0f32; n];
    let mut sub_counts = vec![0usize; threads];

    let rows_per = n.div_ceil(threads);
    gaudium_both::threads::scope(|s| {
        let mut w8_rem = w8.as_mut_slice();
        let mut sc_rem = scale.as_mut_slice();
        let mut am_rem = amaxv.as_mut_slice();
        let mut row_start = 0usize;
        for sub_out in &mut sub_counts {
            if row_start >= n {
                break;
            }
            let chunk_rows = rows_per.min(n - row_start);
            let (w8_chunk, w8_rest) = w8_rem.split_at_mut(chunk_rows * k);
            let (sc_chunk, sc_rest) = sc_rem.split_at_mut(chunk_rows);
            let (am_chunk, am_rest) = am_rem.split_at_mut(chunk_rows);
            w8_rem = w8_rest;
            sc_rem = sc_rest;
            am_rem = am_rest;
            let src_chunk = &weights_bf16[row_start * k..(row_start + chunk_rows) * k];
            row_start += chunk_rows;

            s.spawn(move || {
                let mut nsub = 0usize;
                for r in 0..chunk_rows {
                    let row = &src_chunk[r * k..(r + 1) * k];
                    // (by the bits: magnitudes order like their bits, infinity and NaN on top)
                    let amax = bf16_to_f32(row.iter().fold(0, |m, &b| m.max(b & 0x7FFF)));
                    let sc = weight_scale_quotient(amax).map_or(1.0, pow2_ceil);
                    sc_chunk[r] = sc;
                    am_chunk[r] = amax;
                    let inv = 1.0 / sc;
                    let dst = &mut w8_chunk[r * k..(r + 1) * k];
                    for c in 0..k {
                        let q = f32_to_e4m3(bf16_to_f32(row[c]) * inv);
                        dst[c] = q;
                        if (q & 0x78) == 0 && (q & 0x07) != 0 {
                            nsub += 1;
                        }
                    }
                }
                *sub_out = nsub;
            });
        }
    })?;

    if let Some(row) = amaxv.iter().position(|a| !a.is_finite()) {
        return Err(format!("row {row} of {n} holds an infinite or NaN weight"));
    }

    let mut amax_min = f32::INFINITY;
    let mut amax_max = 0.0f32;
    let mut log2_sum = 0.0f64;
    for &a in &amaxv {
        amax_min = amax_min.min(a);
        amax_max = amax_max.max(a);
        if a > 0.0 {
            log2_sum += (a as f64).log2();
        }
    }
    let stats = RowStats {
        amax_min,
        amax_max,
        log2_mean: log2_sum / (n as f64),
        n_subnormal: sub_counts.into_iter().sum(),
    };
    Ok((w8, scale, stats))
}

/// The scales [`quantize_rows_bf16`] gives a BF16 `[n, k]` matrix of these bytes, without its codes.
// TODO(rusty-bends-overhaul): row_scales_bf16(w, k) is the second part of quantize_rows_bf16(w, n, k).
pub fn row_scales_bf16(weights: &[u8], k: usize) -> Vec<f32> {
    let amax = |row: &[u8]| bf16_to_f32(row.as_chunks::<2>().0.iter().fold(0, |m, &b| m.max(u16::from_le_bytes(b) & 0x7FFF)));
    weights.chunks_exact(2 * k).map(|row| weight_scale_quotient(amax(row)).map_or(1.0, pow2_ceil)).collect()
}

/// Static per-site activation scale entry (`<site> <k> <amax> <rms>`, `cs = 2^k`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ActScale {
    pub k: i32,
    pub amax: f32,
    pub rms: f32,
}

impl ActScale {
    pub fn cs(self) -> f32 {
        2.0f32.powi(self.k)
    }

    pub fn sa(self) -> f32 {
        2.0f32.powi(-self.k)
    }

    pub fn compute_k(amax: f32, margin: f32) -> i32 {
        if amax.is_nan() || amax <= 0.0 {
            return 0;
        }
        (FP8_MAX / (amax * margin)).log2().floor() as i32
    }
}

/// The line of a calibration table that says how its texts were framed. Readers that do not know
/// it skip it.
const TEXTS: &str = "# texts: ";

/// The mark of a table measured on requests a server took.
pub const LIVE_REQUESTS: &str = "live requests";

/// What the table says about its texts.
pub fn texts_of(table: &str) -> Option<&str> {
    table.lines().find_map(|l| l.strip_prefix(TEXTS)).map(str::trim)
}

/// The line that says how a table's texts were framed, without its line end.
pub fn texts_line(framing: &str) -> String {
    format!("{TEXTS}{framing}")
}

/// Says once per table that it does not state how its texts were framed. Such a table may come
/// from texts without the begin token and the turn markers, which carry a model's largest
/// activations, so its scales can clip on them. It is used all the same.
pub fn note_unmarked_table(path: &Path, table: &str) {
    static SAID: std::sync::Mutex<std::collections::BTreeSet<std::path::PathBuf>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
    if texts_of(table).is_none() && SAID.lock().unwrap_or_else(|e| e.into_inner()).insert(path.to_owned()) {
        // (a load goes on where nobody reads the log any more, which `eprintln!` would end)
        let _ = writeln!(
            io::stderr(),
            "[calibration] {}: the table does not say how its texts were framed; if they had no begin token or turn markers, its scales can clip on them (calibrate again to be sure)",
            path.display()
        );
    }
}

/// Stands in the place of the scale of a site whose matrices stay in BF16: the calibration writes
/// it for a feed-forward block whose usual values FP8 cannot hold beside its largest one, and
/// [`keep_sites_in_bf16`] for any other. A reader that does not know the word skips the line and
/// then misses the site.
const KEPT: &str = "bf16";

/// The scales of a calibration table. A table that keeps a site in BF16 is an error: only
/// [`load_act_sites`] says which.
// TODO(rusty-bends-overhaul): no engine runs a site in FP8 that its table keeps in BF16.
pub fn load_act_scales(path: &Path) -> io::Result<BTreeMap<String, ActScale>> {
    let (scales, kept) = load_act_sites(path)?;
    match kept.first() {
        None => Ok(scales),
        Some(site) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("the table keeps the matrices of {} sites in BF16 ({site} first), which this engine cannot do", kept.len()),
        )),
    }
}

/// The scales of a calibration table and the sites it keeps in BF16.
pub fn load_act_sites(path: &Path) -> io::Result<(BTreeMap<String, ActScale>, BTreeSet<String>)> {
    read_act_sites(path, |_| Ok(()))
}

/// Validate provenance and parse the same snapshot, even if the table is being replaced.
pub fn read_act_sites(path: &Path, check: impl FnOnce(&str) -> io::Result<()>) -> io::Result<(BTreeMap<String, ActScale>, BTreeSet<String>)> {
    let text = fs::read_to_string(path)?;
    check(&text)?;
    note_unmarked_table(path, &text);
    let (mut map, mut kept) = (BTreeMap::new(), BTreeSet::new());
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let (Some(site), Some(k), Some(amax), Some(rms)) =
            (it.next(), it.next(), it.next(), it.next())
        else {
            continue;
        };
        let scale = k.parse::<i32>();
        if site.starts_with('#') || (k != KEPT && scale.is_err()) {
            continue;
        }
        let (Ok(amax), Ok(rms)) = (amax.parse::<f32>(), rms.parse::<f32>()) else {
            continue;
        };
        // TODO(rusty-bends-overhaul): every loaded site's maximum and RMS are finite and nonnegative.
        if !amax.is_finite() || !rms.is_finite() || amax < 0.0 || rms < 0.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: FP8 site {site} requires a finite, nonnegative maximum and RMS (got {amax}, {rms})", path.display()),
            ));
        }
        if k == KEPT {
            kept.insert(site.to_owned());
            map.insert(site.to_owned(), ActScale { k: ActScale::compute_k(amax, ACT_MARGIN), amax, rms });
        } else if let Ok(k) = scale {
            map.insert(site.to_owned(), ActScale { k, amax, rms });
        }
    }
    Ok((map, kept))
}

/// Writes a table; `framing` says how the texts it was measured on were framed, `kept` which sites
/// stay in BF16.
pub fn store_act_scales(path: &Path, scales: &BTreeMap<String, ActScale>, kept: &BTreeSet<String>, framing: &str) -> io::Result<()> {
    store_act_scales_with_header(path, scales, kept, framing, "")
}

/// Like [`store_act_scales`], with a caller's newline-terminated provenance comment.
pub fn store_act_scales_with_header(
    path: &Path, scales: &BTreeMap<String, ActScale>, kept: &BTreeSet<String>, framing: &str, header: &str,
) -> io::Result<()> {
    let mut out = texts_line(framing) + "\n" + header;
    for (site, a) in scales {
        let k = if kept.contains(site) { KEPT.into() } else { a.k.to_string() };
        out.push_str(&format!("{site} {k} {} {}\n", a.amax, a.rms));
    }
    write_atomic(path, |file| {
        file.write_all(out.as_bytes())?;
        file.sync_all()
    })
}

/// The table `text` with some of its sites kept in BF16, and how many `keep` names. `keep` is a
/// comma-separated list of kinds (what follows `L<layer>_` in a site's name), each with an optional
/// range of layers: `core,me:0-3`. Every other line stays as it is.
// TODO(rusty-bends-overhaul): the result has the lines of `text` in their order, and only the
// scales of sites that `keep` names differ.
pub fn keep_sites_in_bf16(text: &str, keep: &str) -> Result<(String, usize), String> {
    let bad = |what: &str| format!("'{what}' is not a kind of matrix with an optional range of layers, like core or me:0-3");
    let mut wanted = Vec::new();
    for what in keep.split(',').map(str::trim) {
        let (kind, layers) = match what.split_once(':') {
            None => (what, 0..=u32::MAX),
            Some((kind, range)) => {
                let (first, last) = range.split_once('-').unwrap_or((range, range));
                let layers = first.parse().ok().zip(last.parse().ok()).filter(|(a, b)| a <= b);
                let (first, last) = layers.ok_or_else(|| bad(what))?;
                (kind, first..=last)
            }
        };
        if kind.is_empty() {
            return Err(bad(what));
        }
        wanted.push((what, kind, layers, 0usize));
    }
    let (mut out, mut kept) = (String::with_capacity(text.len()), 0);
    for line in text.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        let site = words.first().filter(|_| words.len() >= 4).and_then(|w| w.strip_prefix('L')?.split_once('_'));
        let named = site.and_then(|(l, k)| Some((l.parse::<u32>().ok()?, k)));
        let mut hit = false;
        for (_, kind, layers, met) in &mut wanted {
            if named.is_some_and(|(l, k)| k == *kind && layers.contains(&l)) {
                (hit, *met) = (true, *met + 1);
            }
        }
        if hit {
            kept += 1;
            out.push_str(&[&[words[0], KEPT], &words[2..]].concat().join(" "));
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    // (a range that runs past the last layer is a mistake too)
    match wanted.iter().find(|(.., layers, met)| *met == 0 || (*layers.end() != u32::MAX && *met != (layers.end() - layers.start()) as usize + 1)) {
        Some((what, ..)) => Err(format!("the table does not have every site of '{what}'")),
        None => Ok((out, kept)),
    }
}

/// Writes `path` whole or not at all, through a new file beside it that no other writer has: two loads may
/// convert the same matrix at the same time, each its codes and its scales.
// TODO(rusty-bends-overhaul): a file gets the name `path` only after the writer succeeds.
fn write_atomic(path: &Path, write: impl FnOnce(&mut fs::File) -> io::Result<()>) -> io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let name = path.file_name().ok_or(io::ErrorKind::InvalidInput)?.to_string_lossy();
    let (mut file, tmp) = loop {
        let tmp = path.with_file_name(format!("{name}.{}-{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        match fs::File::create_new(&tmp) {
            Ok(file) => break (file, tmp),
            // (a program with this number left it when it was stopped)
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    };
    let done = write(&mut file).and_then(|()| fs::rename(&tmp, path));
    if done.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    done
}

pub fn cache_store_fp8(dir: &Path, name: &str, w8: &[u8], scale: &[f32]) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    write_atomic(&dir.join(format!("{name}.w8")), |file| file.write_all(w8))?;
    let mut sbytes = Vec::with_capacity(scale.len() * 4);
    for &s in scale {
        sbytes.extend_from_slice(&s.to_le_bytes());
    }
    write_atomic(&dir.join(format!("{name}.scale")), |file| file.write_all(&sbytes))
}

/// The codes and scales stored under `name`; `None` when there are none, they have another shape, or
/// a scale is unusable ([`usable_scales`]): the caller converts the matrix again and stores it over
/// them.
pub fn cache_load_fp8(
    dir: &Path,
    name: &str,
    n: usize,
    k: usize,
) -> io::Result<Option<(Vec<u8>, Vec<f32>)>> {
    let p_w8 = dir.join(format!("{name}.w8"));
    let p_sc = dir.join(format!("{name}.scale"));
    if !p_w8.exists() || !p_sc.exists() {
        return Ok(None);
    }
    let w8 = fs::read(&p_w8)?;
    let sc_bytes = fs::read(&p_sc)?;
    if w8.len() != n * k || sc_bytes.len() != n * 4 {
        return Ok(None);
    }
    let mut scale = Vec::with_capacity(n);
    for c in sc_bytes.as_chunks::<4>().0 {
        scale.push(f32::from_le_bytes(*c));
    }
    Ok(usable_scales(&scale).then_some((w8, scale)))
}

/// The scales stored under `name`; `None` when a load converts the matrix, as for [`cache_load_fp8`].
// TODO(rusty-bends-overhaul): scales are returned only beside codes of the shape asked for.
pub fn cache_scales(dir: &Path, name: &str, n: usize, k: usize) -> io::Result<Option<Vec<f32>>> {
    let p_sc = dir.join(format!("{name}.scale"));
    let (Ok(m_w8), Ok(m_sc)) = (fs::metadata(dir.join(format!("{name}.w8"))), fs::metadata(&p_sc)) else {
        return Ok(None);
    };
    if m_w8.len() != (n * k) as u64 || m_sc.len() != (n * 4) as u64 || n * k < 8 {
        return Ok(None);
    }
    let scale: Vec<f32> = fs::read(&p_sc)?.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    Ok(usable_scales(&scale).then_some(scale))
}

/// Like [`cache_load_fp8`], with the codes left in the page cache: the `.w8` file is mapped, not
/// read, so the only copy of a cached matrix is the one into the upload staging memory.
pub fn cache_map_fp8(
    dir: &Path,
    name: &str,
    n: usize,
    k: usize,
) -> io::Result<Option<(crate::safetensors::MappedShard, Vec<f32>)>> {
    let Some(scale) = cache_scales(dir, name, n, k)? else { return Ok(None) };
    let map = crate::safetensors::MappedShard::open(&dir.join(format!("{name}.w8")))
        .map_err(|e| io::Error::other(e.to_string()))?;
    if map.as_bytes().len() != n * k {
        return Ok(None);
    }
    Ok(Some((map, scale)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_tables_refuse_invalid_measurements_but_allow_zero() {
        let path = std::env::temp_dir().join(format!("gaudium-act-values-{}.txt", std::process::id()));
        let read = |rows| {
            fs::write(&path, format!("# texts: raw\n{rows}\n")).unwrap();
            let result = load_act_sites(&path);
            fs::remove_file(&path).unwrap();
            result
        };
        for k in ["0", "bf16"] {
            for value in ["NaN", "inf", "-inf", "-0.25"] {
                for (amax, rms) in [(value, "1"), ("1", value)] {
                    let error = read(format!("L3_h {k} {amax} {rms}")).unwrap_err();
                    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
                    let message = error.to_string();
                    assert!(message.contains(path.to_str().unwrap()) && message.contains("L3_h"), "{message}");
                }
            }
        }
        let (scales, kept) = read("L0_h -4 1312 19.5\nL1_h 0 0 0\nL2_h bf16 0 -0".to_string()).unwrap();
        assert_eq!(scales.len(), 3);
        assert_eq!(scales["L0_h"], ActScale { k: -4, amax: 1312.0, rms: 19.5 });
        for site in ["L1_h", "L2_h"] {
            assert_eq!((scales[site].amax, scales[site].rms), (0.0, 0.0));
        }
        assert_eq!(kept, BTreeSet::from(["L2_h".to_string()]));
    }

    #[test]
    fn a_table_can_keep_kinds_and_layers_of_matrices_in_bf16() {
        let text = "# texts: chat template\nL0_h 2 30 1.5\nL0_core -1 200 9\nL0_me 2 30 1\nL0_me17 2 30 1\nL1_me 1 60 1\nL1_core 3 20 0.5\n";
        let (out, n) = keep_sites_in_bf16(text, "core, me:0-0").unwrap();
        let want = "# texts: chat template\nL0_h 2 30 1.5\nL0_core bf16 200 9\nL0_me bf16 30 1\nL0_me17 2 30 1\nL1_me 1 60 1\nL1_core bf16 20 0.5\n";
        assert_eq!((out.as_str(), n), (want, 3));
        // what a load reads from it: the same scales, and the sites that stay in BF16
        let path = std::env::temp_dir().join(format!("gaudium_keep_{}.txt", std::process::id()));
        fs::write(&path, &out).unwrap();
        let (act, kept) = load_act_sites(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert_eq!(kept.iter().map(String::as_str).collect::<Vec<_>>(), ["L0_core", "L0_me", "L1_core"]);
        assert_eq!((act.len(), act["L1_core"].amax), (6, 20.0));
        // twice is once, overlaps count once, and one layer needs no range
        assert_eq!(keep_sites_in_bf16(&out, "me:0,core").unwrap(), (want.to_owned(), 3));
        assert_eq!(keep_sites_in_bf16(text, "core:0-1,core:1").unwrap().1, 2);
        // a kind or a layer the table does not have, and a range that is none, are errors
        for none in ["", "cor", "core,x", "17", "core,", ":0-1", "core:", "core:1-0", "core:0-2", "core:2", "core:a-b", "h:0-1"] {
            assert!(keep_sites_in_bf16(text, none).is_err(), "{none}");
        }
    }

    #[test]
    fn a_table_says_how_its_texts_were_framed() {
        let path = std::env::temp_dir().join(format!("gaudium-act-framing-{}.txt", std::process::id()));
        let table = BTreeMap::from([("L0_h".to_string(), ActScale { k: -4, amax: 1312.0, rms: 19.5 })]);
        store_act_scales(&path, &table, &BTreeSet::new(), "chat template + token ids").unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert_eq!(texts_of(&text), Some("chat template + token ids"));
        assert_eq!(load_act_scales(&path).unwrap(), table);
        // a table from before the mark loads the same
        fs::write(&path, text.lines().skip(1).collect::<Vec<_>>().join("\n")).unwrap();
        assert_eq!(texts_of(&fs::read_to_string(&path).unwrap()), None);
        assert_eq!(load_act_scales(&path).unwrap(), table);
        // a site kept in BF16 comes back as one, and a reader that cannot keep it refuses the table
        let kept = BTreeSet::from(["L0_h".to_string()]);
        store_act_scales(&path, &table, &kept, LIVE_REQUESTS).unwrap();
        assert_eq!(load_act_sites(&path).unwrap(), (table.clone(), kept));
        assert!(load_act_scales(&path).unwrap_err().to_string().contains("L0_h"));
        // the K/V table carries the same line among its notes
        let mut kv = crate::core::kv_cache::KvCalibration::default();
        kv.observe(0, &[1.0], &[2.0]);
        kv.note_texts("begin token");
        let text = kv.to_text();
        assert_eq!(texts_of(&text), Some("begin token"));
        assert_eq!(crate::core::kv_cache::KvCalibration::parse(&text).unwrap().layers, kv.layers);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn gaudi2_e4m3_encoding_and_decoding_matches_hardware_spec() {
        // Max finite code is 0x77 => +240.0; 0xF7 => -240.0
        assert_eq!(f32_to_e4m3(240.0), 0x77);
        assert_eq!(e4m3_to_f32(0x77), 240.0);
        assert_eq!(f32_to_e4m3(-240.0), 0xF7);
        assert_eq!(e4m3_to_f32(0xF7), -240.0);

        // Saturation >= 248.0 -> 240.0 (0x77)
        assert_eq!(f32_to_e4m3(248.0), 0x77);
        assert_eq!(f32_to_e4m3(1000.0), 0x77);
        assert_eq!(f32_to_e4m3(-500.0), 0xF7);

        // Zero, subnormal, normal, NaN
        assert_eq!(f32_to_e4m3(0.0), 0x00);
        assert_eq!(e4m3_to_f32(0x00), 0.0);
        assert_eq!(f32_to_e4m3(1.0), 0x38); // bias 7 -> exp 7 << 3 = 0x38
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0x01), 1.0 / 512.0); // smallest positive subnormal 2^-9
        assert_eq!(f32_to_e4m3(1.0 / 512.0), 0x01);
        assert!(e4m3_to_f32(0x7F).is_nan());
        assert_eq!(f32_to_e4m3(f32::NAN) & 0x7F, 0x7F);
    }

    #[test]
    fn row_quantization_uses_exact_pow2_scales() {
        let vals = [0.5f32, -1.0, 2.0, -3.5, 0.0, 0.0, 0.0, 0.0];
        let bf16: Vec<u16> = vals.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let (w8, scales, stats) = quantize_rows_bf16(&bf16, 2, 4, 2).unwrap();
        // Row 0 amax = 3.5 -> ceil_pow2(3.5 / 240) = 2^-6 = 1/64
        assert_eq!(scales[0], 2.0f32.powi(-6));
        // Row 1 all zero -> scale = 1.0
        assert_eq!(scales[1], 1.0);
        assert_eq!(stats.amax_max, 3.5);
        for c in 0..4 {
            let recon = e4m3_to_f32(w8[c]) * scales[0];
            assert!(
                (recon - vals[c]).abs() <= 0.1,
                "col {c}: got {recon}, want {}",
                vals[c]
            );
        }
        assert!(w8[4..8].iter().all(|&b| b == 0));
    }

    #[test]
    fn only_rows_too_small_to_count_lose_their_scale() {
        // every BF16 magnitude as the largest of a row: from 240 * 2^-60 on the power of two is the
        // one the quotient always gave; below it the scale is 1 and the codes are zeros
        let all: Vec<u16> = (0..0x7F80).collect();
        let (w8, scales, _) = quantize_rows_bf16(&all, all.len(), 1, 4).unwrap();
        for ((&b, &c), &s) in all.iter().zip(&w8).zip(&scales) {
            let v = bf16_to_f32(b);
            if v >= FP8_MAX * MIN_WEIGHT_SCALE {
                assert_eq!(s.to_bits(), pow2_ceil(v / FP8_MAX).to_bits(), "{v:e}");
                assert_eq!(c, f32_to_e4m3(v * (1.0 / s)), "{v:e}");
            } else {
                assert_eq!((s, c), (1.0, 0), "{v:e}");
            }
            // with every activation scale 2^-60 to 2^60 the product stays a normal number
            for sa in [MIN_WEIGHT_SCALE, 1.0 / MIN_WEIGHT_SCALE] {
                assert!(s.is_normal() && (1.0 / s).is_normal() && (s > 1e18 || (sa * s).is_normal()), "{v:e}");
            }
        }
        assert!(usable_scales(&scales));
        assert_eq!(MIN_WEIGHT_SCALE, 2.0f32.powi(-60));
        assert_eq!(weight_scale_quotient(FP8_MAX * MIN_WEIGHT_SCALE), Some(MIN_WEIGHT_SCALE));
        for none in [0.0, 1.175e-37, 1e-20, f32::INFINITY, f32::NAN] {
            assert_eq!(weight_scale_quotient(none), None, "{none:e}");
        }
    }

    #[test]
    fn an_infinite_or_nan_weight_is_refused_by_its_row() {
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut w = vec![f32_to_bf16_rne(0.5); 7 * 3];
            w[4 * 3 + 1] = (bad.to_bits() >> 16) as u16;
            w[6 * 3] = 0x7F80;
            for threads in [1, 3] {
                let e = quantize_rows_bf16(&w, 7, 3, threads).unwrap_err();
                assert_eq!(e, "row 4 of 7 holds an infinite or NaN weight");
            }
        }
    }

    #[test]
    fn writers_of_one_entry_never_share_a_temporary_file() {
        let dir = std::env::temp_dir().join(format!("gaudium-fp8-writers-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        // (where a shared one was: its name leads to a file that is not ours)
        fs::write(dir.join("other"), "kept").unwrap();
        std::os::unix::fs::symlink(dir.join("other"), dir.join("L0_W_up.tmp")).unwrap();
        let (codes, scales): (Vec<u8>, _) = ((0..4096).map(|i| i as u8).collect(), [0.5f32; 512]);
        thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| (0..50).for_each(|_| cache_store_fp8(&dir, "L0_W_up", &codes, &scales).unwrap()));
            }
            for _ in 0..200 {
                // what another load finds meanwhile is absent or whole
                if let Some(found) = cache_load_fp8(&dir, "L0_W_up", 512, 8).unwrap() {
                    assert!(found == (codes.clone(), scales.to_vec()));
                }
            }
        });
        assert_eq!(fs::read_to_string(dir.join("other")).unwrap(), "kept");
        let mut names: Vec<_> = fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        assert_eq!(names, ["L0_W_up.scale", "L0_W_up.tmp", "L0_W_up.w8", "other"]);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_saved_conversion_with_an_unusable_scale_counts_as_absent() {
        let dir = std::env::temp_dir().join(format!("gaudium-fp8-scales-{}", std::process::id()));
        let codes: Vec<u8> = (0..32).collect();
        let good = [1.0, MIN_WEIGHT_SCALE, 0.37 / 240.0, 2.0f32.powi(100)];
        for bad in [0.0, -1.0, f32::INFINITY, f32::NAN, 1e-40, 2.0f32.powi(-61)] {
            let mut scales = good;
            scales[2] = bad;
            cache_store_fp8(&dir, "L0_W_up", &codes, &scales).unwrap();
            assert!(cache_load_fp8(&dir, "L0_W_up", 4, 8).unwrap().is_none(), "{bad:e}");
            assert!(cache_map_fp8(&dir, "L0_W_up", 4, 8).unwrap().is_none(), "{bad:e}");
        }
        // (stored over it, the entry is there again)
        cache_store_fp8(&dir, "L0_W_up", &codes, &good).unwrap();
        assert_eq!(cache_load_fp8(&dir, "L0_W_up", 4, 8).unwrap().unwrap(), (codes.clone(), good.to_vec()));
        let (map, scales) = cache_map_fp8(&dir, "L0_W_up", 4, 8).unwrap().unwrap();
        assert_eq!((map.as_bytes(), &scales[..]), (&codes[..], &good[..]));
        fs::remove_dir_all(&dir).unwrap();
    }
}
