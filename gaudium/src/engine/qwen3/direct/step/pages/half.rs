//! BF16 scores in SRAM and interleaved probabilities for the long prompt over FP8 values.
use super::*;
impl Scratch {
    /// One group for a 512-row tile: its first `pages` pages, issued as a pipeline with the scores
    /// in two alternating SRAM slots.
    /// Each head runs its score product and softmax in two halves of its
    /// query heads: half j (head j / 2, the first or second half of its
    /// query heads by j % 2) stores its scores in slot j % 2, and its probabilities
    /// and statistics in that half of the head's HBM slots. The score product
    /// of half j waits for the softmax of half j - 2, the slot's last reader.
    /// The value product of each head reads both halves' probabilities from
    /// HBM in one product, and follows the next head's scores on the MME, which
    /// issues both score halves of a head in a row, so consecutive descriptors
    /// of the same kind share most registers. Rows and heads are independent in
    /// every product and kernel, so each stored value is the one a page-wide
    /// program stores.
    pub(super) fn split(&self, t: u32, pages: u64, lib: &mut Library, dir: &Path) -> Result<Job> {
        let a = self.attend;
        let Heads { kv, queries, .. } = a.heads;
        let rows = queries as u32 / 2 * t;
        let area = self.sram.ok_or("a 512-row tile over FP8 values without its score slots")?;
        // BF16 scores of half the query heads take the bytes of the FP8 probabilities of them all.
        if t != 512 || !queries.is_multiple_of(2) || a.single || area.bytes() != 2 * u64::from(rows) * KV_CHUNK * 2 {
            return Err("invalid attention score slots".into());
        }
        let keys = KV_CHUNK as u32;
        let slot = |j: u64| part(area, 2, j % 2);
        let half = |x: Span, j: u64| part(part(x, N * kv, j / 2)?, 2, j % 2);
        // TODO(rusty-bends-overhaul): every score, probability and value
        // covers the same page and head of the caches.
        let score = |group: Span, j: u64| -> Result<Call> {
            let h = (j / 2) % kv;
            let q = part(part(self.query, kv, h)?, 2, j % 2)?;
            Ok(Call::Project(a.score([h, 1], rows, q, part(group, N, j / 2 / kv)?, keys, slot(j)?)?))
        };
        let value = |i: u64| -> Result<Call> {
            let (p, y) = (part(self.prob, N * kv, i)?, part(self.partial, N * kv, i)?);
            Ok(Call::Project(a.value([i % kv, 1], 2 * rows, p, part(self.v, N, i / kv)?, keys, y)?))
        };
        let units = pages * kv;
        let halves = 2 * units;
        // The first scores of a later group come from the job before it,
        // which computes them after its last score product.
        let ahead = self.ahead;
        // A group of fewer pages is always the tile's last.
        let next_k = self.next_k.filter(|_| pages == N);
        let mut calls = vec![];
        let mut score_at = vec![usize::MAX; halves as usize];
        let mut softmax_at = vec![usize::MAX; halves as usize];
        for i in 0..units {
            for j in [2 * i, 2 * i + 1] {
                if !(ahead && j == 0) {
                    score_at[j as usize] = calls.len();
                    calls.push(score(self.k, j)?);
                }
                softmax_at[j as usize] = calls.len();
                let views = [slot(j)?, half(self.prob, j)?, half(self.stats, j)?];
                calls.push(self.softmax(t, 1, (i / kv) * KV_CHUNK, [rows, 1], views, lib, dir)?);
            }
            if i > 0 {
                calls.push(value(i - 1)?);
            }
        }
        // Every half from the third on has its own score product.
        let mut edges: Vec<(usize, usize)> =
            (2..halves as usize).map(|j| (softmax_at[j - 2], score_at[j])).collect();
        // The next group's first scores, issued on the MME while the TPCs run the last softmax,
        // go to slot 0, last read by the softmax of this job's second-to-last half.
        if let Some(k) = next_k {
            edges.push((softmax_at[halves as usize - 2], calls.len()));
            calls.push(score(k, 0)?);
        }
        calls.push(value(units - 1)?);
        if edges.iter().any(|&(a, b)| a >= b || b == usize::MAX) {
            return Err("score slot reuse out of order".into());
        }
        edges.sort_unstable();
        let name = format!("split T{t} P{pages}{}", if ahead { " A" } else { "" });
        Job::reusing(name, calls, edges, vec![area], lib)
    }

    /// The diagonal page of a paired 512-row tile whose first row sits
    /// `u - 512` keys into that page: the split pipeline over the `u` keys
    /// some row sees, read from the staged copy of the page (see
    /// `diagonal_pages`). Its scores, probabilities and value products
    /// cover those keys only; the cursor of the staged page masks them as
    /// the group cursor masks the page in place. The partial values and
    /// statistics go to `partial` and `stats`, the last slot of the fold.
    pub(super) fn diagonal(&self, u: u32, partial: Span, stats: Span, lib: &mut Library, dir: &Path) -> Result<Job> {
        let rows = 3 * 512;
        let area = self.sram.ok_or("diagonal pages need the SRAM slots")?;
        if !self.compact
            || u == 0
            || u > KV_CHUNK as u32
            || !u.is_multiple_of(512)
            || partial.bytes() != self.partial.bytes() / N
            || stats.bytes() != self.stats.bytes() / N
        {
            return Err("invalid diagonal attention page".into());
        }
        let a = self.attend;
        let (keys, values, line) = self.staged()?;
        // Scores and probabilities of `u` columns, both packed.
        let n = u64::from(u);
        let one = 2 * u64::from(rows) * n;
        let probs = |h: u64| -> Result<Span> { Ok(part(self.prob, N * HEADS, h)?.subspan(0, one)?) };
        let score = |h: u64, j: u64, out: Span| -> Result<Call> {
            let q = part(part(self.query, HEADS, h)?, 2, j)?;
            Ok(Call::Project(a.score([h, 1], rows, q, keys, u, out)?))
        };
        let value = |h: u64| -> Result<Call> {
            Ok(Call::Project(a.value([h, 1], 2 * rows, probs(h)?, values, u, part(partial, HEADS, h)?)?))
        };
        let mut softmax = |heads: u32, views: [Span; 4]| Self::kernel(lib, dir, "gaudium_attn_softmax16c", &[512, 1, 0, 0, heads], &views);
        let cursor = line.subspan(0, 4)?;
        let mut calls = vec![];
        // Up to 1024 keys the scores of all four heads fit the area side by
        // side: the two score products of a head fill its part and one
        // softmax reads it, half the launches. Nothing is rewritten, so no
        // product waits for an earlier softmax.
        if HEADS * 2 * one <= area.bytes() {
            for h in 0..HEADS {
                let slot = part(area, HEADS, h)?.subspan(0, 2 * one)?;
                for j in 0..2 {
                    calls.push(score(h, j, part(slot, 2, j)?)?);
                }
                calls.push(softmax(2, [slot, cursor, probs(h)?, part(stats, HEADS, h)?])?);
                if h > 0 {
                    calls.push(value(h - 1)?);
                }
            }
            calls.push(value(HEADS - 1)?);
            return Job::reusing(format!("diagonal T512 U{u}"), calls, vec![], vec![area], lib);
        }
        let mut score_at = vec![0; 2 * HEADS as usize];
        let mut softmax_at = vec![0; 2 * HEADS as usize];
        for h in 0..HEADS {
            for j in 0..2 {
                let (at, slot) = ((2 * h + j) as usize, part(area, 2, j)?.subspan(0, one)?);
                score_at[at] = calls.len();
                calls.push(score(h, j, slot)?);
                softmax_at[at] = calls.len();
                calls.push(softmax(1, [slot, cursor, part(probs(h)?, 2, j)?, part(part(stats, HEADS, h)?, 2, j)?])?);
            }
            if h > 0 {
                calls.push(value(h - 1)?);
            }
        }
        calls.push(value(HEADS - 1)?);
        // The score product of half j waits for the softmax of half j - 2,
        // the last reader of its slot.
        let edges = (2..2 * HEADS as usize).map(|j| (softmax_at[j - 2], score_at[j])).collect();
        Job::reusing(format!("diagonal T512 U{u}"), calls, edges, vec![area], lib)
    }
}
