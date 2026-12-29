//! Temperature draws for continuous Direct batches. The physical lane
//! locates a logit row. It never changes the request's random sequence.

use super::{direct_row_list, GenParams};
use crate::sampler::{sample_row, SampleParams};
#[cfg(not(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64")))]
use std::panic::{catch_unwind, AssertUnwindSafe};

pub(super) struct Draw {
    pub(super) lane: usize,
    position: u32,
    /// `None`: the largest token.
    params: Option<SampleParams>,
}

impl Draw {
    // Qwen3.8 uses the predicted position. Qwen4 and Muse Glimmer draw
    // at the input cursor, just as their single-request verifiers do.
    pub(super) fn new(lane: usize, position: usize, p: &GenParams) -> Result<Self, String> {
        if p.temperature <= 0.0
            || !p.temperature.is_finite()
            || !p.temperature.recip().is_finite()
            || !(0.0..=1.0).contains(&p.top_p)
            || !(0.0..=1.0).contains(&p.min_p)
        {
            return Err("invalid Direct batch sampling settings".into());
        }
        Ok(Self {
            lane,
            position: u32::try_from(position).map_err(|_| "Direct sample cursor overflow")?,
            params: Some(SampleParams {
                temperature: p.temperature,
                top_k: p.top_k,
                top_p: p.top_p,
                min_p: p.min_p,
                seed: p.seed,
                coupled: p.coupled,
                draft_trunc: p.draft_trunc,
            }),
        })
    }

    /// The largest token of the lane's row.
    pub(super) fn largest(lane: usize) -> Self {
        Self { lane, position: 0, params: None }
    }

    /// Whether a list can decide this draw at all ([`direct_row_list::serves`]): the card need not make one else.
    pub(super) fn takes_lists(&self) -> bool {
        direct_row_list::serves(self.params.as_ref().map(|p| p.to_dev(u32::MAX.into())).as_ref())
    }

    /// The token from the list of the best scores of the lane's row ([`direct_row_list`]): what
    /// [`Row::pick`] gives for the row, or None where the list does not decide it.
    pub(super) fn listed(&self, list: &[u8], vocab: usize) -> Result<Option<u32>, String> {
        let dev = self.params.as_ref().map(|p| p.to_dev(vocab as u64));
        if !direct_row_list::serves(dev.as_ref()) {
            return Ok(None);
        }
        direct_row_list::pick(list, vocab, dev.as_ref(), self.position)
    }
}
pub(super) trait Row: Sync {
    fn lane(&self) -> usize;
    fn pick(&self, row: &[u8]) -> Result<(usize, u32), String>;
}

impl Row for Draw {
    fn lane(&self) -> usize {
        self.lane
    }
    fn pick(&self, row: &[u8]) -> Result<(usize, u32), String> {
        let logits: Vec<_> = row
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        if !crate::logit_row::finite(&logits) {
            return Err("non-finite Direct batch logits".into());
        }
        let token = match &self.params {
            Some(p) => sample_row(&logits, &p.to_dev(logits.len() as u64), 0, self.position, true).token as u32,
            None => crate::logit_row::largest(&logits),
        };
        Ok((self.lane, token))
    }
}

// TODO(rusty-bends-overhaul): the lane selects exactly one complete BF16
// vocabulary, excluding padding. Only request state can affect its draw.
pub(super) fn sample(
    raw: &[u8],
    stride: usize,
    vocab: usize,
    requests: &[impl Row],
) -> Result<Vec<(usize, u32)>, String> {
    sample_from(0, raw, stride, vocab, requests)?.into_iter().collect()
}

/// As [sample], with a transfer whose first row belongs to lane `first`: the draw of each of `requests`, or
/// why its row gives none. An error of the call is none of a request.
pub(super) fn sample_from(
    first: usize,
    raw: &[u8],
    stride: usize,
    vocab: usize,
    requests: &[impl Row],
) -> Result<Vec<Result<(usize, u32), String>>, String> {
    let bytes = stride
        .checked_mul(2)
        .ok_or("Direct sample stride overflow")?;
    if vocab == 0
        || vocab > stride
        || !raw.len().is_multiple_of(bytes)
        || requests
            .iter()
            .any(|r| r.lane().checked_sub(first).is_none_or(|i| i >= raw.len() / bytes))
    {
        return Err("invalid Direct batch logit rows".into());
    }
    let pick = |r: usize| {
        let start = (requests[r].lane() - first) * bytes;
        requests[r].pick(&raw[start..start + vocab * 2])
    };
    // This thread draws as well: a draw is over before a thread has started on an idle core.
    // TODO(rusty-bends-overhaul): a draw that panics or parks behind a fault signal, on any thread,
    // is an error of this call alone.
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let drawn: Vec<_> = std::thread::scope(|scope| {
        let others: Vec<_> = (1..requests.len()).map(|r| scope.spawn(move || pick(r))).collect();
        let own = (!requests.is_empty()).then(|| catch_unwind(AssertUnwindSafe(|| pick(0))).map_err(|_| ()));
        // (all are joined before the first error is looked at: one left panicked would end the scope)
        own.into_iter().chain(others.into_iter().map(|h| h.join().map_err(|_| ()))).collect()
    });
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let drawn: Vec<_> = if requests.len() <= 1 {
        #[cfg(feature = "openrattle-native")]
        {
            requests.first().map(|_| Ok(pick(0))).into_iter().collect()
        }
        #[cfg(not(feature = "openrattle-native"))]
        {
            requests
                .first()
                .map(|_| catch_unwind(AssertUnwindSafe(|| pick(0))).map_err(|_| ()))
                .into_iter()
                .collect()
        }
    } else {
        use std::cell::UnsafeCell;
        struct Slot<T>(UnsafeCell<Option<T>>);
        // SAFETY: each slot `r` is written exclusively by thread `r` before `wait_all` returns.
        unsafe impl<T: Send> Sync for Slot<T> {}
        let results: Vec<_> = (0..requests.len()).map(|_| Slot(UnsafeCell::new(None))).collect();
        let tracker = crate::panic_guard::ParkTracker::new();
        // TODO(rusty-bends-overhaul): `WaitAllGuard` waits for every spawned sampling thread to
        // exit or park before `results` or `pick` leave scope, even on unwind.
        struct WaitAllGuard<'a>(&'a crate::panic_guard::ParkTracker);
        impl Drop for WaitAllGuard<'_> {
            fn drop(&mut self) {
                self.0.wait_all();
            }
        }
        // Declared after `results` so `wait_all` always runs before `results` or `pick` drop.
        let _wait_guard = WaitAllGuard(&tracker);
        let mut spawn_ok = true;
        for r in 1..requests.len() {
            let pick_ref = &pick;
            let slot_ref = &results[r];
            // SAFETY: `wait_all` completes before `pick_ref` or `results` leave scope,
            // and slot `r` is written exclusively by this thread.
            if unsafe {
                tracker.spawn(move || {
                    let slot = slot_ref;
                    #[cfg(feature = "openrattle-native")]
                    let val = Ok(pick_ref(r));
                    #[cfg(not(feature = "openrattle-native"))]
                    let val = catch_unwind(AssertUnwindSafe(|| pick_ref(r))).map_err(|_| ());
                    // SAFETY: exclusive write to slot `r`.
                    *slot.0.get() = Some(val);
                })
            }
            .is_err()
            {
                spawn_ok = false;
            }
        }
        #[cfg(feature = "openrattle-native")]
        let own = Ok(pick(0));
        #[cfg(not(feature = "openrattle-native"))]
        let own = catch_unwind(AssertUnwindSafe(|| pick(0))).map_err(|_| ());
        // SAFETY: slot 0 is written exclusively by this thread.
        unsafe { *results[0].0.get() = Some(own) };
        let any_parked = tracker.wait_all();
        drop(_wait_guard);
        results
            .into_iter()
            .map(|s| {
                if spawn_ok && !any_parked {
                    s.0.into_inner().unwrap_or(Err(()))
                } else {
                    Err(())
                }
            })
            .collect()
    };
    drawn.into_iter().map(|d| d.map_err(|_| "Direct sample thread failed".to_string())).collect()
}

/// Low-level callers of sample_batch_per_lane provide a final random
/// key for each row. Keep that separate from the request seed and cursor.
pub struct SampleSpec {
    pub lane: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

fn xorshift64(mut x: u64) -> u64 {
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn sample_bf16_logits(
    row_bytes: &[u8],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
) -> u32 {
    let inv_t = 1.0f32 / temperature.max(1e-6);
    let mut max_v = f32::NEG_INFINITY;
    let mut vals = Vec::with_capacity(row_bytes.len() / 2);
    for (i, &pair) in row_bytes.as_chunks::<2>().0.iter().enumerate() {
        let v = f32::from_bits(u32::from(u16::from_le_bytes(pair)) << 16);
        if v.is_finite() {
            if v > max_v {
                max_v = v;
            }
            vals.push((v, i as u32));
        }
    }
    if vals.is_empty() {
        return 0;
    }
    let cutoff = max_v - 20.0 * temperature;
    vals.retain(|&(v, _)| v >= cutoff);
    vals.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    if top_k > 0 && vals.len() > top_k {
        vals.truncate(top_k);
    }
    let mut probs = Vec::with_capacity(vals.len());
    let mut sum = 0.0f64;
    for &(v, id) in &vals {
        let p = f64::from(((v - max_v) * inv_t).exp());
        sum += p;
        probs.push((p, id));
    }
    if top_p > 0.0 && top_p < 1.0 && probs.len() > 1 {
        let target = sum * f64::from(top_p);
        let mut cum = 0.0f64;
        let mut keep = probs.len();
        for (i, &(p, _)) in probs.iter().enumerate() {
            cum += p;
            if cum >= target {
                keep = i + 1;
                break;
            }
        }
        probs.truncate(keep);
        sum = probs.iter().map(|&(p, _)| p).sum();
    }
    let r = (xorshift64(seed) >> 11) as f64 / ((1u64 << 53) as f64);
    let mut target = r * sum;
    for &(p, id) in &probs {
        target -= p;
        if target <= 0.0 {
            return id;
        }
    }
    probs[0].1
}

impl Row for SampleSpec {
    fn lane(&self) -> usize {
        self.lane
    }
    fn pick(&self, row: &[u8]) -> Result<(usize, u32), String> {
        Ok((
            self.lane,
            sample_bf16_logits(row, self.temperature, self.top_k, self.top_p, self.seed),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moving_a_choice_between_slots_keeps_its_serial_draw_and_ignores_padding() {
        let p = GenParams {
            temperature: 0.65,
            top_k: 30,
            top_p: 0.92,
            min_p: 0.07,
            seed: 0xaabb_ccdd_0000_7123,
            ..Default::default()
        };
        let logits: Vec<u16> = (0..256).map(|i| 0x4000 - (i % 11)).collect();
        let mut row: Vec<u8> = logits.iter().flat_map(|t| t.to_le_bytes()).collect();
        row.extend_from_slice(&0x7fc0u16.to_le_bytes());
        let mut raw = row.repeat(16);
        raw[0..2].copy_from_slice(&0x7fc0u16.to_le_bytes());
        let dev = crate::sampler::SampleParams {
            temperature: p.temperature,
            top_k: p.top_k,
            top_p: p.top_p,
            min_p: p.min_p,
            seed: p.seed,
            coupled: p.coupled,
            draft_trunc: p.draft_trunc,
        }
        .to_dev(256);
        let mut choices = std::collections::HashSet::new();
        for pos in 35..43 {
            let expected = sample_row(&logits, &dev, 0, pos as u32, true).token as u32;
            choices.insert(expected);
            let requests = [15, 1, 7].map(|i| Draw::new(i, pos, &p).unwrap());
            let got = sample(&raw, 257, 256, &requests).unwrap();
            assert_eq!(got, [(15, expected), (1, expected), (7, expected)]);
        }
        assert!(choices.len() > 1);
        assert!(sample(&raw, 257, 256, &[Draw::new(0, 3, &p).unwrap()]).is_err());
    }

    /// A row whose draw fails in the way its number says.
    struct Failing(usize, u8);

    impl Row for Failing {
        fn lane(&self) -> usize {
            self.0
        }
        fn pick(&self, _: &[u8]) -> Result<(usize, u32), String> {
            match self.1 {
                0 => Ok((self.0, 7)),
                1 => Err("refused".into()),
                _ => std::panic::resume_unwind(Box::new("a draw that panics")),
            }
        }
    }

    /// The first row is drawn on the calling thread, which outlives a draw that panics as well.
    #[test]
    fn a_draw_that_panics_is_an_error_on_every_thread() {
        let draw = |how: [u8; 3]| sample(&[0; 6], 1, 1, &[0, 1, 2].map(|lane| Failing(lane, how[lane])));
        assert_eq!(draw([0; 3]).unwrap(), [(0, 7), (1, 7), (2, 7)]);
        for how in [[2, 0, 0], [0, 2, 0], [0, 0, 2], [2, 2, 2]] {
            assert_eq!(draw(how).unwrap_err(), "Direct sample thread failed", "{how:?}");
        }
        assert_eq!(draw([1, 0, 0]).unwrap_err(), "refused");
        // (a draw that panicked is an error of the call, whatever the rows say)
        assert_eq!(draw([1, 2, 2]).unwrap_err(), "Direct sample thread failed");
    }

    #[test]
    fn incomplete_rows_invalid_slots_and_overflow_are_refused() {
        let p = GenParams {
            temperature: 0.5,
            ..Default::default()
        };
        let requests = [Draw::new(1, 0, &p).unwrap()];
        for (bytes, stride, vocab) in [
            (4, 0, 0),
            (4, 1, 2),
            (7, 2, 2),
            (4, 2, 2),
            (8, usize::MAX, 1),
        ] {
            assert!(sample(&vec![0; bytes], stride, vocab, &requests).is_err());
        }
        assert!(Draw::new(0, usize::MAX, &p).is_err());
        assert!(Draw::new(
            0,
            1,
            &GenParams {
                min_p: f32::NAN,
                ..p
            }
        )
        .is_err());
    }

    /// `#1131` Part 1: in the plain Cargo build, a fault signal parking a `direct_sampling` helper
    /// thread ends `sample` promptly so the card owner drains and closes its mock card cleanly.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn parked_sampling_worker_lets_owner_drain_mock_card_in_plain_cargo() {
        const CHILD: &str = "GAUDIUM_SAMPLE_PARK_CHILD";
        const DIR: &str = "GAUDIUM_SAMPLE_PARK_DIR";
        if let Ok(dir) = std::env::var(DIR) {
            if std::env::var_os(CHILD).is_some() {
                let dir = std::path::PathBuf::from(dir);
                crate::signals::install();
                crate::panic_guard::install().unwrap();
                crate::panic_guard::set_limit(std::time::Duration::from_secs(10));
                crate::panic_guard::only_the_guard_may_stop();
                let opened = crate::panic_guard::opening().unwrap();
                let card = std::fs::File::open(dir.join("accel/accel0")).unwrap();
                struct ParkRow(usize, bool);
                impl Row for ParkRow {
                    fn lane(&self) -> usize {
                        self.0
                    }
                    fn pick(&self, _: &[u8]) -> Result<(usize, u32), String> {
                        if self.1 {
                            gaudium_base::trial_panic(0);
                        }
                        Ok((self.0, 0))
                    }
                }
                let rows = [ParkRow(0, false), ParkRow(1, true), ParkRow(2, false)];
                let res = sample(&[0u8; 6], 1, 1, &rows);
                assert!(res.is_err(), "sample must fail when a worker parks: {res:?}");
                drop(card);
                opened.closed(true);
                std::fs::write(dir.join("drained"), "ok").unwrap();
                std::process::exit(0);
            }
        }
        let dir = std::env::temp_dir().join(format!("gaudium-sample-park-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("accel")).unwrap();
        std::fs::write(dir.join("accel/accel0"), "").unwrap();
        let name = concat!(module_path!(), "::parked_sampling_worker_lets_owner_drain_mock_card_in_plain_cargo")
            .strip_prefix("gaudium::")
            .unwrap();
        let start = std::time::Instant::now();
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture"])
            .env(CHILD, "1")
            .env(DIR, &dir)
            .output()
            .unwrap();
        let drained = dir.join("drained").exists();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            out.status.code(),
            Some(crate::panic_guard::EXIT_CODE),
            "drained={drained} took={:?}\nstderr={}",
            start.elapsed(),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(drained && start.elapsed() < std::time::Duration::from_secs(10));
    }
}
