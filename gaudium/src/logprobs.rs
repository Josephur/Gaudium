//! Per-token log-probabilities (`logprobs` / `top_logprobs`) from a logits row read back from the
//! card.
//!
//! The numbers are those of the distribution the emitted token was chosen from:
//!
//! - **Sampled rows** (`temperature > 0`): the on-card sampler draws by Gumbel-max over a support
//!   (every token whose BF16 logit is at least the support threshold) with weights
//!   `exp((l - max) / T)`. The threshold is the one the sampler kernels search (top-k, top-p,
//!   min-p and the fixed `20.5 T` logit window), recomputed with the bit-exact CPU twin
//!   ([`crate::sampler::row_support`]). A token's log-probability is
//!   `(l - max) / T - ln sum_support exp((l' - max) / T)`; tokens outside the support have none.
//! - **Greedy rows** (`temperature <= 0`): the token is the row's argmax; the numbers are the
//!   model's own distribution, the softmax of the whole row at temperature 1 with no truncation.
//!
//! The row is BF16, so every logit is one of 65 536 values. The sum is taken over a histogram of
//! the row's BF16 values, each distinct value's `exp` once, the largest first, in `f64`: one pass
//! over the row and no rounding of the sum beyond `f64`'s. Two runs whose rows are bit-identical report bit-identical
//! numbers; rows that differ report numbers that differ by the change of the logits (scaled by
//! `1 / T`) and nothing more.

use std::collections::{BinaryHeap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::logit_row::Row;
use crate::sampler::{row_support, DevSampleParams, F_GREEDY};
use crate::verified;

/// Most alternatives one token may report (the request range of `top_logprobs`).
pub fn max_top() -> u64 {
    verified::lp_top_cap()
}

/// Is a request's `top_logprobs` accepted?
pub fn top_ok(n: u64) -> bool {
    verified::lp_top_ok(n)
}

/// One emitted token's log-probability and its most likely alternatives (highest logit first,
/// the smaller token id first on equal logits).
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprob {
    pub token: i32,
    /// `f64::NEG_INFINITY`: the token is outside the distribution it was drawn from (never for a
    /// token the engine emitted itself).
    pub logprob: f64,
    pub top: Vec<(i32, f64)>,
}

/// A request's log-probability readout: how many alternatives each token reports, and the queue
/// the engine pushes one entry into for every emitted token, before it hands the token over.
#[derive(Clone)]
pub struct LogprobTap {
    pub top: u64,
    pub queue: Arc<Mutex<VecDeque<TokenLogprob>>>,
    /// Where the raw rows go beside their readout (`--score-rows`).
    pub rows: Option<RowFile>,
    /// Where the row of the request's first token goes (`--tap-capture-tensors prompt_logits`).
    pub first: Option<crate::prompt_capture::FirstRow>,
}

/// The raw logits rows of forced positions, one after another, little-endian BF16. The rows a request
/// reads past its reference, where it generates freely, are counted and not written.
#[derive(Clone)]
pub struct RowFile(Arc<Mutex<Rows>>);

struct Rows {
    file: std::io::BufWriter<std::fs::File>,
    /// Whole rows written, or the first write that failed.
    done: std::io::Result<u64>,
    /// How many positions the current request forces, and how many rows it has read.
    forced: u64,
    read: u64,
}

impl RowFile {
    /// A new file: an existing one is refused, never overwritten.
    pub fn create(path: &std::path::Path) -> std::io::Result<Self> {
        let file = std::fs::File::create_new(path)?;
        let file = std::io::BufWriter::with_capacity(1 << 20, file);
        Ok(Self(Arc::new(Mutex::new(Rows { file, done: Ok(0), forced: 0, read: 0 }))))
    }

    /// Starts a request that forces its first `forced` tokens: the rows of those are written.
    pub fn begin(&self, forced: u64) {
        let mut f = self.0.lock().unwrap();
        (f.forced, f.read) = (forced, 0);
    }

    // TODO(rusty-bends-overhaul): of a request only the first `forced` rows are handed to the file, in
    // order; the count is the number of whole rows handed over; no row follows one that failed.
    fn write(&self, row: impl Iterator<Item = u16>) {
        use std::io::Write;
        let mut f = self.0.lock().unwrap();
        f.read += 1;
        if f.read > f.forced {
            return;
        }
        if let Ok(n) = f.done {
            let bytes: Vec<u8> = row.flat_map(u16::to_le_bytes).collect();
            f.done = f.file.write_all(&bytes).map(|()| n + 1);
        }
    }

    /// Ends a request that emitted `emitted` tokens, at least its forced ones. A row read twice or not at
    /// all would shift the ones behind it, so there has to be one for every token. The number of rows
    /// written since the file was made.
    // TODO(rusty-bends-overhaul): Ok only if the request wrote exactly one row for each forced position.
    pub fn finish(&self, emitted: u64) -> Result<u64, String> {
        let (forced, read) = {
            let f = self.0.lock().unwrap();
            (f.forced, f.read)
        };
        if read != emitted || emitted < forced {
            return Err(format!("this engine read {read} rows for {emitted} generated tokens, {forced} of them forced"));
        }
        self.flush()
    }

    /// Writes out what is still buffered. The number of rows written since the file was made.
    pub fn flush(&self) -> Result<u64, String> {
        use std::io::Write;
        let mut f = self.0.lock().unwrap();
        f.file.flush().map_err(|e| e.to_string())?;
        f.done.as_ref().copied().map_err(|e| e.to_string())
    }
}

/// A stream of scored rows awaiting publication under the requested name.
pub struct StagedRows {
    path: PathBuf,
    pub rows: RowFile,
}

impl StagedRows {
    pub fn beside(destination: &Path) -> std::io::Result<Self> {
        Self::beside_with(destination, |from, to| std::fs::hard_link(from, to))
    }

    // TODO(rusty-bends-overhaul): staging refuses folders without hard links before any card run
    // and removes its temporary file if the link check fails.
    fn beside_with(
        destination: &Path,
        mut link: impl FnMut(&Path, &Path) -> std::io::Result<()>,
    ) -> std::io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let staged = loop {
            let index = NEXT.fetch_add(1, Ordering::Relaxed);
            let name = format!(".gaudium-score-{}-{index}.tmp", std::process::id());
            if destination.file_name().is_some_and(|file| file == name.as_str()) {
                continue;
            }
            let path = destination.with_file_name(name);
            match RowFile::create(&path) {
                Ok(rows) => break Self { path, rows },
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        };
        // Publication uses hard_link after the engine closes; verify hard links before card time.
        // Dropping `staged` on error removes the temporary file.
        loop {
            let index = NEXT.fetch_add(1, Ordering::Relaxed);
            let probe_name = format!(".gaudium-score-{}-{index}.link", std::process::id());
            if destination
                .file_name()
                .is_some_and(|file| file == probe_name.as_str())
            {
                continue;
            }
            let probe = destination.with_file_name(probe_name);
            match crate::own_files::check_hard_links_with(&staged.path, &probe, |from, to| {
                link(from, to)
            }) {
                Ok(()) => return Ok(staged),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
    }

    /// Publish a complete, flushed stream. A concurrent writer keeps its file.
    // TODO(rusty-bends-overhaul): Publication leaves an existing destination intact and makes only flushed rows visible.
    pub fn publish(self, destination: &Path) -> Result<(), String> {
        if self.rows.flush()? == 0 {
            return Err("no rows were scored".into());
        }
        std::fs::hard_link(&self.path, destination).map_err(|e| e.to_string())
    }
}

impl Drop for StagedRows {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

impl std::fmt::Debug for LogprobTap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogprobTap")
            .field("top", &self.top)
            .finish()
    }
}

impl LogprobTap {
    pub fn new(top: u64) -> Self {
        Self {
            top,
            queue: Arc::new(Mutex::new(VecDeque::new())),
            rows: None,
            first: None,
        }
    }

    /// The readout of `token` from its full logits row. The row of a forced position also goes to the
    /// row file of a scoring run.
    pub fn read_row(&self, row: &[u16], dev: &DevSampleParams, token: i32) -> TokenLogprob {
        if let Some(f) = &self.rows {
            f.write(row.iter().copied());
        }
        if let Some(first) = &self.first {
            first.write(row.iter().copied());
        }
        row_logprobs_u16(row, dev, token, self.top)
    }

    /// The readout of `token` from its full FP32 logits row. If a BF16 row file (`--score-rows`)
    /// is attached, the rounded BF16 row of a forced position is still written to it.
    pub fn read_row_f32(&self, row: &[f32], dev: &DevSampleParams, token: i32) -> TokenLogprob {
        if let Some(f) = &self.rows {
            f.write(row.iter().map(|&v| f32_to_bf16_rne(v)));
        }
        if let Some(first) = &self.first {
            first.write(row.iter().map(|&v| f32_to_bf16_rne(v)));
        }
        row_logprobs_f32(row, dev, token, self.top)
    }

    pub fn push(&self, e: TokenLogprob) {
        self.queue.lock().unwrap().push_back(e);
    }

    /// The entry of the oldest token not taken yet.
    pub fn pop(&self) -> Option<TokenLogprob> {
        self.queue.lock().unwrap().pop_front()
    }
}

/// How often each BF16 bit pattern occurs.
type Counts = [u32; 1 << 16];

thread_local! {
    static COUNTS: std::cell::RefCell<Box<Counts>> =
        std::cell::RefCell::new(vec![0; 1 << 16].try_into().expect("one count per bit pattern"));
}

// TODO(rusty-bends-overhaul): every value above minus infinity that occurs is listed once with its
// count, in strictly descending order (+0 before -0); minus infinity and NaN never are.
/// The values above minus infinity that `each` counts, the largest first, with their counts.
fn values(each: impl FnOnce(&mut Counts)) -> Vec<(u16, u32)> {
    const PART: usize = 64;
    COUNTS.with(|c| {
        let mut counts = c.borrow_mut();
        counts.fill(0);
        each(&mut counts);
        counts[0x7F81..0x8000].fill(0);
        counts[0xFF80..].fill(0);
        let mut out = Vec::new();
        // the bits of a negative value grow with its size
        let parts = (0..0x8000 / PART).rev().chain(0x8000 / PART..counts.len() / PART);
        for part in parts {
            let first = part * PART;
            let of = &counts[first..first + PART];
            if of.iter().fold(0, |any, n| any | n) == 0 {
                continue;
            }
            let mut push = |i: usize| {
                if of[i] > 0 {
                    out.push(((first + i) as u16, of[i]));
                }
            };
            if first < 0x8000 { (0..PART).rev().for_each(&mut push) } else { (0..PART).for_each(&mut push) }
        }
        out
    })
}

/// The log-probability readout of one row of BF16 logits (`row`: the row's raw little-endian
/// bytes, `2 * vocab` of them) for the emitted `token`, under the request's device sampler
/// parameters `dev` (`shared::sampling::dev_params`), with `top` alternatives asked for.
pub fn row_logprobs(row: &[u8], dev: &DevSampleParams, token: i32, top: u64) -> TokenLogprob {
    let n = row.len() / 2;
    let mut words = Vec::with_capacity(n);
    for c in row.as_chunks::<2>().0 {
        words.push(u16::from_le_bytes(*c));
    }
    row_logprobs_u16(&words, dev, token, top)
}

/// [`row_logprobs`] on the row's BF16 bit patterns.
pub fn row_logprobs_u16(
    words: &[u16],
    dev: &DevSampleParams,
    token: i32,
    top: u64,
) -> TokenLogprob {
    let mut out = TokenLogprob { token, logprob: f64::NEG_INFINITY, top: Vec::new() };
    if words.is_empty() {
        return out;
    }
    let sampled = ((dev.i[3] & F_GREEDY) == 0).then(|| row_support(words, dev, 0, true));
    let row = Row::new(words);
    // The distribution: the entries of the support, or a greedy row's all. A token at -inf (banned
    // by the logit bias, refused by the request's grammar) has probability 0 and is never an
    // alternative.
    let (m, thr, inv_t, values) = match &sampled {
        Some(sup) => {
            let each = |n: &mut Counts| sup.near.logits.iter().for_each(|l| n[(l.to_bits() >> 16) as usize] += 1);
            (sup.max_logit, sup.thr, dev.f[0] as f64, values(each))
        }
        None => {
            let each = |n: &mut Counts| words.iter().for_each(|&b| n[usize::from(b)] += 1);
            (row.max(), f32::NEG_INFINITY, 1.0, values(each))
        }
    };
    let scaled = |v: f32| (v as f64 - m as f64) * inv_t;
    let (mut sum, mut support) = (0.0f64, 0);
    for &(bits, n) in &values {
        support += u64::from(n);
        sum += n as f64 * scaled(bf16_to_f32(bits)).exp();
    }
    let lse = sum.ln();
    let own = usize::try_from(token).ok().and_then(|i| words.get(i)).map(|&b| bf16_to_f32(b));
    if let Some(v) = own.filter(|&v| v != f32::NEG_INFINITY && v >= thr) {
        out.logprob = scaled(v) - lse;
    }
    // the alternatives: the highest values that hold the first `want` tokens
    let want = verified::lp_top_count(top, support);
    let mut seen = 0;
    let least = values.iter().find(|&&(_, n)| {
        seen += u64::from(n);
        seen >= want
    });
    if let Some(&(bits, _)) = least.filter(|_| want > 0) {
        let floor = bf16_to_f32(bits);
        let mut near = sampled.map_or_else(|| row.from(floor), |sup| sup.near);
        near.raise(floor);
        let mut best: Vec<(f32, u32)> = near.logits.into_iter().zip(near.ids).collect();
        best.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        best.truncate(want as usize);
        out.top = best.into_iter().map(|(v, id)| (id as i32, scaled(v) - lse)).collect();
    }
    out
}

/// [`row_logprobs_u16`] over a full FP32 logits row.
///
/// For greedy rows (`F_GREEDY`), computes the exact `f64` temperature-1 softmax and top-k order
/// directly from the FP32 scores (treating `-0.0` as `0.0` so ties break strictly by smaller token
/// ID, matching on-card FP32 argmax). Sampled rows (`temperature > 0`) use the BF16 sampler
/// distribution and therefore round once to BF16 and delegate to [`row_logprobs_u16`].
// TODO(rusty-bends-overhaul): greedy FP32 logprobs exclude -inf/NaN, order top alternatives by
// descending FP32 logit then ascending token ID, and preserve `lp_top_count`.
pub fn row_logprobs_f32(
    row: &[f32],
    dev: &DevSampleParams,
    token: i32,
    top: u64,
) -> TokenLogprob {
    let mut out = TokenLogprob { token, logprob: f64::NEG_INFINITY, top: Vec::new() };
    if row.is_empty() {
        return out;
    }
    if (dev.i[3] & F_GREEDY) == 0 {
        let bf16: Vec<u16> = row.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        return row_logprobs_u16(&bf16, dev, token, top);
    }

    #[derive(Clone, Copy)]
    struct WorstFirst(f32, u32);
    impl PartialEq for WorstFirst {
        fn eq(&self, other: &Self) -> bool {
            self.0.to_bits() == other.0.to_bits() && self.1 == other.1
        }
    }
    impl Eq for WorstFirst {}
    impl PartialOrd for WorstFirst {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for WorstFirst {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            other.0.total_cmp(&self.0).then_with(|| self.1.cmp(&other.1))
        }
    }

    let mut m = f32::NEG_INFINITY;
    let mut support = 0u64;
    for &raw in row {
        if raw.is_nan() || raw == f32::NEG_INFINITY {
            continue;
        }
        let v = if raw == 0.0 { 0.0 } else { raw };
        support += 1;
        if v > m {
            m = v;
        }
    }
    if support == 0 {
        return out;
    }

    let want = verified::lp_top_count(top, support) as usize;
    let mut heap = BinaryHeap::<WorstFirst>::with_capacity(want);
    let mut sum = 0.0f64;
    let m64 = m as f64;
    for (id, &raw) in row.iter().enumerate() {
        if raw.is_nan() || raw == f32::NEG_INFINITY {
            continue;
        }
        let v = if raw == 0.0 { 0.0 } else { raw };
        sum += (v as f64 - m64).exp();
        if want > 0 {
            let entry = WorstFirst(v, id as u32);
            if heap.len() < want {
                heap.push(entry);
            } else if let Some(mut worst) = heap.peek_mut() {
                if entry < *worst {
                    *worst = entry;
                }
            }
        }
    }
    let lse = sum.ln();
    let own = usize::try_from(token)
        .ok()
        .and_then(|i| row.get(i))
        .copied()
        .filter(|v| !v.is_nan() && *v != f32::NEG_INFINITY);
    if let Some(v) = own {
        out.logprob = (v as f64 - m64) - lse;
    }
    if want > 0 {
        let mut best = heap.into_vec();
        best.sort_unstable();
        out.top = best
            .into_iter()
            .map(|WorstFirst(v, id)| (id as i32, (v as f64 - m64) - lse))
            .collect();
    }
    out
}

/// The readout of the first `used` rows of a launch's logits copy (`copy`: `t` rows of `rb`
/// bytes each, row `i` the token at `first_pos + i`), one entry per token of `tokens`.
pub fn step_logprobs(
    copy: &[u8],
    rb: usize,
    t: u64,
    tokens: &[i32],
    dev: &DevSampleParams,
    top: u64,
) -> Vec<TokenLogprob> {
    let order: Vec<usize> = (0..tokens.len()).collect();
    path_logprobs(copy, rb, t, &order, tokens, dev, top)
}

/// [`step_logprobs`] of a draft-tree step: token `i` is the argmax of row `rows[i]` (the accepted
/// path from the root, in tree node order, not sequence order). A row past the launch's `t`
/// rows ends the readout there (never expected: the accepted path lies inside the launch).
// TODO(rusty-bends-overhaul): every row read is < t, so its bytes lie inside the t-row copy; the
// entries are min(tokens, rows, t) long up to the first row outside the launch.
pub fn path_logprobs(
    copy: &[u8],
    rb: usize,
    t: u64,
    rows: &[usize],
    tokens: &[i32],
    dev: &DevSampleParams,
    top: u64,
) -> Vec<TokenLogprob> {
    let used = verified::lp_step_rows(tokens.len().min(rows.len()) as u64, t) as usize;
    let used = rows[..used].iter().position(|&r| r as u64 >= t).unwrap_or(used);
    let row = |i: usize| {
        let start = verified::lp_row_start(rows[i] as u64, rb as u64) as usize;
        row_logprobs(&copy[start..start + rb], dev, tokens[i], top)
    };
    if used <= 1 {
        return (0..used).map(row).collect();
    }
    // the rows of a speculative step are independent: one host thread each
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..used).map(|i| sc.spawn(move || row(i))).collect();
        hs.into_iter()
            .map(|h| h.join().expect("logprob row thread"))
            .collect()
    })
}

/// The `token` string of a logprob entry: the token's text, or (for bytes that are not whole
/// UTF-8, e.g. one byte of a multi-byte character) `bytes:` followed by `\xNN` per byte. The
/// entry's `bytes` field carries the exact bytes either way.
pub fn token_text(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_string(),
        Err(_) => {
            let mut s = String::from("bytes:");
            for b in bytes {
                s.push_str(&format!("\\x{b:02x}"));
            }
            s
        }
    }
}

/// A log-probability as JSON: a token outside the draw's support reports `-9999.0`, the value
/// the OpenAI API uses for "very unlikely" (JSON has no infinity).
pub fn logprob_json(lp: f64) -> String {
    if lp.is_finite() {
        format!("{lp}")
    } else {
        "-9999.0".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8::f32_to_bf16_rne;
    use crate::sampler::{sample_row, SampleParams};

    fn row(vals: &[f32]) -> Vec<u16> {
        vals.iter().map(|&v| f32_to_bf16_rne(v)).collect()
    }

    fn naive(words: &[u16], inv_t: f64, thr: f32) -> Vec<f64> {
        let m = words
            .iter()
            .map(|&b| bf16_to_f32(b))
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        let s: f64 = words
            .iter()
            .map(|&b| bf16_to_f32(b))
            .filter(|&l| l >= thr)
            .map(|l| ((l as f64 - m) * inv_t).exp())
            .sum();
        words
            .iter()
            .map(|&b| {
                let l = bf16_to_f32(b);
                if l >= thr {
                    (l as f64 - m) * inv_t - s.ln()
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect()
    }

    fn wide_row(n: usize, seed: u32) -> Vec<u16> {
        let mut h = seed;
        (0..n)
            .map(|i| {
                h = crate::sampler::fmix32(h ^ i as u32);
                let u = (h >> 8) as f32 / (1u32 << 24) as f32;
                let mut v = -12.0 + 14.0 * u * u;
                if i % 997 == 3 {
                    v += 9.0;
                }
                f32_to_bf16_rne(v)
            })
            .collect()
    }

    #[test]
    fn greedy_rows_report_the_full_softmax_at_temperature_one() {
        let w = row(&[1.0, 3.0, -2.0, 3.0, 0.5]);
        let dev = SampleParams::default().to_dev(5);
        let r = row_logprobs_u16(&w, &dev, 1, 3);
        let want = naive(&w, 1.0, f32::NEG_INFINITY);
        assert!((r.logprob - want[1]).abs() < 1e-12);
        // ties: the smaller id first; then the next logit
        assert_eq!(r.top.iter().map(|t| t.0).collect::<Vec<_>>(), vec![1, 3, 0]);
        for (id, lp) in &r.top {
            assert!((lp - want[*id as usize]).abs() < 1e-12);
        }
        let total: f64 = want.iter().map(|l| l.exp()).sum();
        assert!((total - 1.0).abs() < 1e-12);
    }

    #[test]
    fn tokens_at_minus_infinity_are_never_alternatives() {
        // a greedy row whose ban or grammar mask left two tokens: asking for more lists two
        let ninf = f32::NEG_INFINITY;
        let w = row(&[ninf, 2.0, ninf, ninf, 1.0, ninf]);
        let dev = SampleParams::default().to_dev(6);
        let r = row_logprobs_u16(&w, &dev, 1, 5);
        assert_eq!(r.top.iter().map(|t| t.0).collect::<Vec<_>>(), vec![1, 4]);
        assert!(r.top.iter().all(|t| t.1.is_finite()));
        let mass: f64 = r.top.iter().map(|t| t.1.exp()).sum();
        assert!((mass - 1.0).abs() < 1e-12);
        // a refused token's own entry is -inf
        assert_eq!(row_logprobs_u16(&w, &dev, 0, 0).logprob, f64::NEG_INFINITY);
    }

    #[test]
    fn sampled_rows_report_the_truncated_tempered_distribution() {
        let w = wide_row(4096, 7);
        for (t, k, p) in [
            (0.7f32, 0u64, 1.0f32),
            (1.0, 20, 1.0),
            (0.8, 0, 0.9),
            (1.3, 40, 0.95),
        ] {
            let sp = SampleParams {
                temperature: t,
                top_k: k,
                top_p: p,
                seed: 5,
                ..SampleParams::default()
            };
            let dev = sp.to_dev(4096);
            let res = sample_row(&w, &dev, 0, 17, true);
            let r = row_logprobs_u16(&w, &dev, res.token as i32, 20);
            let want = naive(&w, dev.f[0] as f64, res.thr);
            assert!(r.logprob.is_finite(), "the drawn token is in the support");
            assert!(
                (r.logprob - want[res.token]).abs() < 1e-9,
                "T={t} k={k} p={p}"
            );
            let support = want.iter().filter(|l| l.is_finite()).count();
            assert_eq!(r.top.len(), support.min(20));
            if k > 0 && p >= 1.0 {
                // top-k by value: fewer than k tokens lie strictly above the threshold (ties at
                // the threshold stay in, as in the sampler)
                let above = w.iter().filter(|&&b| bf16_to_f32(b) > res.thr).count();
                assert!(above < k as usize && support >= k as usize);
            }
            // the alternatives are the most likely tokens, in order
            let mut sorted: Vec<f64> = want.iter().copied().filter(|l| l.is_finite()).collect();
            sorted.sort_by(|a, b| b.total_cmp(a));
            for (j, (_, lp)) in r.top.iter().enumerate() {
                assert!((lp - sorted[j]).abs() < 1e-9);
            }
            let mass: f64 = want.iter().filter(|l| l.is_finite()).map(|l| l.exp()).sum();
            assert!((mass - 1.0).abs() < 1e-9);
        }
    }

    /// The readout is that of every entry looked at by itself, bit for bit: the distinct values in
    /// descending order make the sum, and the alternatives are the first of a sorted support.
    #[test]
    fn the_readout_is_that_of_every_entry_by_itself() {
        let bits = |f: f64| if f.is_nan() { u64::MAX } else { f.to_bits() };
        for (r, w) in crate::sampler::whole::rows().iter().enumerate() {
            for sp in crate::sampler::whole::settings() {
                let dev = sp.to_dev(w.len() as u64);
                let (m, thr, inv_t) = match sp.is_greedy() {
                    true => (w.iter().fold(f32::NEG_INFINITY, |m, &b| m.max(bf16_to_f32(b))), f32::NEG_INFINITY, 1.0),
                    false => (sample_row(w, &dev, 0, 0, true).state.max_logit, sample_row(w, &dev, 0, 0, true).thr, dev.f[0] as f64),
                };
                let mut support: Vec<(f32, i32)> = w.iter().map(|&b| bf16_to_f32(b)).zip(0..).filter(|e| e.0 >= thr && e.0 > f32::NEG_INFINITY).collect();
                support.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let scaled = |v: f32| (v as f64 - m as f64) * inv_t;
                let same = support.chunk_by(|a, b| a.0.to_bits() == b.0.to_bits());
                let lse = same.fold(0.0f64, |sum, c| sum + c.len() as f64 * scaled(c[0].0).exp()).ln();
                let want: Vec<_> = support.iter().take(5).map(|&(v, id)| (id, bits(scaled(v) - lse))).collect();
                for token in [support.first().map_or(0, |e| e.1), 0, w.len() as i32 - 1, w.len() as i32, -1] {
                    let got = row_logprobs_u16(w, &dev, token, 5);
                    let own = support.iter().find(|e| e.1 == token).map_or(f64::NEG_INFINITY, |e| scaled(e.0) - lse);
                    assert_eq!(bits(got.logprob), bits(own), "row {r}, token {token}, {sp:?}");
                    assert_eq!(got.top.iter().map(|&(id, lp)| (id, bits(lp))).collect::<Vec<_>>(), want, "row {r}, {sp:?}");
                }
            }
        }
    }

    #[test]
    fn a_small_support_reports_fewer_alternatives() {
        let w = row(&[5.0, 4.0, 3.0, -1.0]);
        let sp = SampleParams {
            temperature: 1.0,
            top_k: 2,
            ..SampleParams::default()
        };
        let dev = sp.to_dev(4);
        let r = row_logprobs_u16(&w, &dev, 0, 5);
        assert_eq!(r.top.len(), 2);
        let z = (1.0f64 + (-1.0f64).exp()).ln();
        assert!((r.logprob + z).abs() < 1e-12);
        let out = row_logprobs_u16(&w, &dev, 3, 0);
        assert_eq!(out.logprob, f64::NEG_INFINITY);
        assert!(out.top.is_empty());
        assert_eq!(logprob_json(out.logprob), "-9999.0");
    }

    #[test]
    fn step_rows_follow_the_row_layout() {
        let rb = 8usize; // 4 BF16 logits per row
        let rows = [
            [1.0f32, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
        ];
        let mut copy = Vec::new();
        for r in rows {
            for v in r {
                copy.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
        }
        let dev = SampleParams::default().to_dev(4);
        let lp = step_logprobs(&copy, rb, 3, &[0, 1], &dev, 1);
        assert_eq!(lp.len(), 2);
        assert_eq!(lp[0].top[0].0, 0);
        assert_eq!(lp[1].top[0].0, 1);
    }

    // #142: a draft tree's accepted path picks its rows in node order (here root 0, then leaf 2)
    #[test]
    fn a_tree_path_reads_its_own_rows() {
        let rb = 8usize;
        let mut copy = Vec::new();
        for r in [[1.0f32, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0]] {
            for v in r {
                copy.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
        }
        let dev = SampleParams::default().to_dev(4);
        let lp = path_logprobs(&copy, rb, 3, &[0, 2], &[0, 2], &dev, 1);
        assert_eq!(lp.len(), 2);
        assert_eq!(lp[1].top[0].0, 2, "the leaf's row, not the spine's row 1");
        assert_eq!(lp[1], row_logprobs(&copy[16..24], &dev, 2, 1));
        // a chain is the identity path
        assert_eq!(path_logprobs(&copy, rb, 3, &[0, 1], &[0, 1], &dev, 1), step_logprobs(&copy, rb, 3, &[0, 1], &dev, 1));
        // a row outside the launch ends the readout, as does a short path
        assert_eq!(path_logprobs(&copy, rb, 3, &[0, 3], &[0, 2], &dev, 1).len(), 1);
        assert_eq!(path_logprobs(&copy, rb, 3, &[0], &[0, 2], &dev, 1).len(), 1);
    }

    #[test]
    fn partial_utf8_tokens_are_spelled_by_their_bytes() {
        assert_eq!(token_text("é".as_bytes()), "é");
        assert_eq!(token_text(&[0xE2, 0x80]), "bytes:\\xe2\\x80");
        assert!(top_ok(0) && top_ok(20) && !top_ok(21));
        assert_eq!(max_top(), 20);
    }

    /// Host cost of one 248 320-token row (run with `--ignored --nocapture` in a release build).
    #[test]
    #[ignore]
    fn row_cost_on_a_full_vocabulary() {
        let w = wide_row(248_320, 3);
        let bytes: Vec<u8> = w.iter().flat_map(|b| b.to_le_bytes()).collect();
        for (name, sp) in [
            ("greedy", SampleParams::default()),
            (
                "T=0.7",
                SampleParams {
                    temperature: 0.7,
                    ..SampleParams::default()
                },
            ),
            (
                "T=0.7 top_p=0.95",
                SampleParams {
                    temperature: 0.7,
                    top_p: 0.95,
                    ..SampleParams::default()
                },
            ),
            (
                "T=0.7 top_k=20 top_p=0.95",
                SampleParams {
                    temperature: 0.7,
                    top_k: 20,
                    top_p: 0.95,
                    ..SampleParams::default()
                },
            ),
        ] {
            let dev = sp.to_dev(248_320);
            let t0 = std::time::Instant::now();
            let n = 20;
            for _ in 0..n {
                std::hint::black_box(row_logprobs(&bytes, &dev, 0, 20));
            }
            eprintln!(
                "{name}: {:.3} ms per row",
                t0.elapsed().as_secs_f64() * 1e3 / n as f64
            );
        }
    }

    /// Today's host ring (the laws bound it; the layout itself is pinned here): one slot per
    /// launch parity, as many rows as the widest launch, slot 1 right after slot 0.
    #[test]
    fn host_ring_layout_today() {
        let rb = 248_320 * 2; // one BF16 row of the Qwen3.8 vocabulary
        assert_eq!(verified::lp_ring_rows(0), 1, "no drafter: one-row steps");
        assert_eq!(verified::lp_ring_rows(16), 16);
        let cap = verified::lp_ring_rows(16);
        let ring = verified::lp_ring_bytes(cap, rb);
        assert_eq!(ring, 2 * 16 * rb);
        assert!(ring < 16 << 20, "about 15 MiB for a 16-row verify block");
        assert_eq!(verified::lp_slot_start(0, cap, rb), 0);
        assert_eq!(verified::lp_slot_start(1, cap, rb), 16 * rb);
        // a copy goes into either parity's slot when it fits, never into a third one
        assert!(verified::lp_slot_ok(0, 16, cap) && verified::lp_slot_ok(1, 1, cap));
        assert!(!verified::lp_slot_ok(2, 1, cap));
        assert!(!verified::lp_slot_ok(0, 17, cap));
        // the device side: the copy's bytes, not its rows, are compared with the buffer
        assert!(verified::lp_src_fits(16, rb, 16 * rb));
        assert!(!verified::lp_src_fits(16, rb, 16 * rb - 1));
        assert!(!verified::lp_src_fits(2, rb, rb));
    }

    #[test]
    fn a_row_file_holds_every_scored_row_once() {
        let path = std::env::temp_dir().join(format!("gaudium-rows-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let tap = LogprobTap { rows: Some(RowFile::create(&path).unwrap()), ..LogprobTap::new(0) };
        assert!(RowFile::create(&path).is_err(), "an existing file is never overwritten");
        let dev = crate::engine::shared::sampling::dev_params(&Default::default(), 2);
        let rows = [[0x3f80u16, 0], [0, 0x4000]];
        let file = tap.rows.as_ref().unwrap();
        let read = |row: &[u16]| assert_eq!(tap.read_row(row, &dev, 1), row_logprobs_u16(row, &dev, 1, 0));
        // two requests force one token each, and both generate on past it: BF16 rows, then FP32 ones
        for (n, row) in rows.iter().enumerate() {
            file.begin(1);
            read(row);
            assert!(file.finish(2).unwrap_err().contains("read 1 rows for 2 generated tokens"));
            read(&[0x4040, 0x4040]);
            tap.read_row_f32(&[5.0, 6.0], &dev, 1);
            assert_eq!(file.finish(3), Ok(n as u64 + 1));
        }
        // a request that ends inside its reference is not complete
        file.begin(2);
        assert!(file.finish(0).unwrap_err().contains("2 of them forced"));
        assert_eq!(file.flush(), Ok(2));
        assert_eq!(std::fs::read(&path).unwrap(), rows.concat().iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn greedy_fp32_logprobs_preserve_near_ties_exact_ties_and_row_file_format() {
        // Two scores that collapse to the same BF16 word (16.0) stay strictly ordered in FP32.
        assert_eq!(f32_to_bf16_rne(16.00), f32_to_bf16_rne(16.04));
        let row = [16.00f32, -2.0, 16.04, 14.5, 14.5, f32::NEG_INFINITY];
        let dev = SampleParams::default().to_dev(row.len() as u64);
        let r = row_logprobs_f32(&row, &dev, 2, 10);
        assert_eq!(r.token, 2);
        assert_eq!(r.top.iter().map(|t| t.0).collect::<Vec<_>>(), vec![2, 0, 3, 4, 1]);
        assert!((r.logprob - r.top[0].1).abs() < 1e-12);
        assert!(((r.top[0].1 - r.top[1].1) - (16.04f64 - 16.00f64)).abs() < 1e-6);
        assert!((r.top[2].1 - r.top[3].1).abs() < 1e-12, "exact FP32 tie must match");
        let mass: f64 = r.top.iter().map(|t| t.1.exp()).sum();
        assert!((mass - 1.0).abs() < 1e-12);

        // -0.0 and +0.0 tie with smaller token ID first.
        let zeros = [-5.0f32, -0.0, 0.0];
        let rz = row_logprobs_f32(&zeros, &SampleParams::default().to_dev(3), 1, 2);
        assert_eq!(rz.top.iter().map(|t| t.0).collect::<Vec<_>>(), vec![1, 2]);
        assert!((rz.top[0].1 - rz.top[1].1).abs() < 1e-12);

        // Sampled row delegates to BF16 distribution.
        let sampled_dev = SampleParams { temperature: 0.8, top_k: 3, seed: 7, ..SampleParams::default() }
            .to_dev(row.len() as u64);
        let bf16: Vec<u16> = row.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        assert_eq!(
            row_logprobs_f32(&row, &sampled_dev, 0, 4),
            row_logprobs_u16(&bf16, &sampled_dev, 0, 4),
        );

        // LogprobTap::read_row_f32 still writes BF16 rows to --score-rows while returning FP32 logprobs.
        let path = std::env::temp_dir().join(format!("gaudium-rows-f32-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let tap = LogprobTap { rows: Some(RowFile::create(&path).unwrap()), ..LogprobTap::new(2) };
        tap.rows.as_ref().unwrap().begin(1);
        let got = tap.read_row_f32(&row[..5], &SampleParams::default().to_dev(5), 2);
        assert_eq!(got, row_logprobs_f32(&row[..5], &SampleParams::default().to_dev(5), 2, 2));
        assert_eq!(tap.rows.as_ref().unwrap().flush(), Ok(1));
        let want_bytes: Vec<u8> = row[..5].iter().flat_map(|&v| f32_to_bf16_rne(v).to_le_bytes()).collect();
        assert_eq!(std::fs::read(&path).unwrap(), want_bytes);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn staged_rows_refuses_folder_without_hard_links_and_cleans_temp_file() {
        let dir = std::env::temp_dir().join(format!("gaudium-staged-links-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("scores.bin");

        let err = match StagedRows::beside_with(&dest, |_, _| {
            Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "hard links unsupported",
            ))
        }) {
            Ok(_) => panic!("expected hard-link probe failure"),
            Err(e) => e,
        };
        assert_eq!(err.kind(), std::io::ErrorKind::Unsupported);
        assert!(err.to_string().contains(&dir.display().to_string()), "{err}");
        assert!(err.to_string().contains("hard links"), "{err}");
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            0,
            "failed staging must remove temporary file"
        );
        assert!(!dest.exists());

        // Normal staging probes hard links cleanly and publishes only the destination file.
        let staged = StagedRows::beside(&dest).unwrap();
        staged.rows.begin(1);
        staged.rows.write([0x3f80u16, 0x4000u16].into_iter());
        assert_eq!(staged.rows.finish(1), Ok(1));
        staged.publish(&dest).unwrap();
        let names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names, vec!["scores.bin".to_string()]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
