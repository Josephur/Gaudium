//! BF16 scores and interleaved probabilities for the long prompt.
use super::*;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Fp8Matrix, Gemm};
fn bf(x: Span, p: u32) -> Bf16Matrix {
    Bf16Matrix::new(x.address(), x.bytes(), p)
}
impl Scratch {
    /// The first `pages` pages of a group. A shorter program packs, scores
    /// and applies only those pages and writes only their partial slots.
    pub(super) fn half(&self, t: u32, pages: u64, lib: &mut Library, dir: &Path) -> Result<Job> {
        if !(1..=N).contains(&pages) {
            return Err("invalid attention page count".into());
        }
        let m = 6 * t;
        let scores = self.scores.subspan(0, self.scores.bytes() / 2)?;
        let prob = self.prob.subspan(0, self.prob.bytes() / 2)?;
        let fp = |b: Span, p| Fp8Matrix::new(b.address(), b.bytes(), p, 7);
        let packed = self.scores.subspan(scores.bytes(), bank16(WIDE) / 2)?;
        if self.keys8.is_some() && self.values8.is_none() {
            return Err("FP8 keys without FP8 values".into());
        }
        if shrinks(t) {
            return self.streamed(t, pages, scores, prob, packed, lib, dir);
        }
        let mut calls = vec![];
        // an FP8 value cache holds the converted values itself
        let packed = match self.values8 {
            Some(v) => v,
            None => {
                let n = |x: Span| x.subspan(0, x.bytes() / N * pages);
                calls.push(Self::kernel(lib, dir, "gaudium_attn_vnat8", &[], &[n(self.v)?, n(packed)?])?);
                packed
            }
        };
        // TODO(rusty-bends-overhaul): every score, probability and value
        // covers the same page and head in the interleaved V cache.
        for page in 0..pages {
            self.widen(page, pages, &mut calls, lib, dir)?;
            for h in 0..HEADS {
                let i = page * HEADS + h;
                let a = part(self.query, HEADS, h)?;
                let b = part(self.k, N * HEADS, i)?;
                let c = part(scores, N * HEADS, i)?;
                let qk = Gemm::bf16_nk(m, 256, 4096, bf(a, 256), bf(b, 256), bf(c, 4096))?;
                let qk = if t >= 256 { qk.with_row_loop() } else { qk.with_row_block(512) }
                    .ok_or("score rows")?;
                calls.push(Call::Project(Operation::Gemm(qk)));
            }
            let origin = u32::try_from(page * KV_CHUNK)?;
            calls.push(Self::kernel(
                lib,
                dir,
                "gaudium_attn_softmax16",
                &[t, 1, 0, origin, 1],
                &[
                    part(scores, N, page)?,
                    self.cursor.subspan(0, 4)?,
                    part(prob, N, page)?,
                    part(self.stats, N, page)?,
                ],
            )?);
        }
        for i in 0..pages * HEADS {
            let p = part(prob, N * HEADS, i)?;
            let v = part(packed, N * HEADS, i)?;
            let y = part(self.partial, N * HEADS, i)?;
            let c = Fp32Matrix::new(y.address(), y.bytes(), 256);
            let pv = Fp32Gemm::fp8_143(m, 4096, 256, BLayout::Kn, fp(p, 4096), fp(v, 256), c)?;
            let pv = if t >= 256 { pv.with_split_loop(true) } else { pv.with_split_rows() }
                .ok_or("value rows")?;
            calls.push(Call::Project(Operation::Fp32(pv)));
        }
        Job::compute(format!("half T{t} P{pages}"), calls, lib)
    }

    /// With FP8 keys, the widening of the pages a program's score products read from `k`: the
    /// first two pages before the first page's products, and each later one a page ahead of its
    /// own, so that the TPCs widen a page while the MME scores the one before it.
    // TODO(rusty-bends-overhaul): every page a program scores is widened exactly once in it,
    // before its first score product.
    fn widen(&self, page: u64, pages: u64, calls: &mut Vec<Call>, lib: &mut Library, dir: &Path) -> Result<()> {
        let Some(keys) = self.keys8 else { return Ok(()) };
        for p in if page == 0 { 0..pages.min(2) } else { (page + 1).min(pages)..(page + 2).min(pages) } {
            calls.push(Self::kernel(lib, dir, "gaudium_attn_kexp8", &[], &[part(keys, N, p)?, part(self.k, N, p)?])?);
        }
        Ok(())
    }

    /// One group for a decode width with FP8 K/V: FP8 queries by the FP8 keys of the cache give
    /// BF16 scores in 1/512 octaves, and FP8 probabilities by the values of the cache the partial
    /// values, as the FP8 prompt programs compute them.
    pub(super) fn tight(&self, t: u32, lib: &mut Library, dir: &Path) -> Result<Job> {
        let (Some(keys), Some(values)) = (self.keys8, self.values8) else {
            return Err("FP8 attention without FP8 K/V".into());
        };
        if t > 16 {
            return Err("FP8 queries belong to the decode widths".into());
        }
        let m = 6 * t;
        let query = part(self.query, 2, 0)?;
        let scores = part(self.scores, 2, 0)?;
        let prob = part(self.prob, 2, 0)?;
        let fp = |b: Span, p| Fp8Matrix::new(b.address(), b.bytes(), p, 7);
        let mut calls = vec![];
        // An FP8 product of more than 64 rows takes one tile of 64 and one of the rest, which no
        // command loop covers: the 96 rows of the widest tile are two products of 48.
        let halves = if m > 64 { 2 } else { 1 };
        for i in 0..N * HEADS {
            let (a, c) = (part(query, HEADS, i % HEADS)?, part(scores, N * HEADS, i)?);
            for h in 0..halves {
                let qk = Gemm::fp8_143(
                    m / halves as u32,
                    256,
                    4096,
                    BLayout::Nk,
                    fp(part(a, halves, h)?, 256),
                    fp(part(keys, N * HEADS, i)?, 256),
                    bf(part(c, halves, h)?, 4096),
                )?;
                calls.push(Call::Project(Operation::Gemm(qk)));
            }
        }
        calls.push(Self::kernel(
            lib,
            dir,
            "gaudium_attn_softmax16",
            &[t, 4, 0, 0, 1],
            &[scores, self.cursor.subspan(0, 4)?, prob, self.stats],
        )?);
        for i in 0..N * HEADS {
            let y = part(self.partial, N * HEADS, i)?;
            let c = Fp32Matrix::new(y.address(), y.bytes(), 256);
            let p = fp(part(prob, N * HEADS, i)?, 4096);
            let pv = Fp32Gemm::fp8_143(m, 4096, 256, BLayout::Kn, p, fp(part(values, N * HEADS, i)?, 256), c)?;
            let pv = if m > 64 { pv.with_split_rows().ok_or("value rows")? } else { pv };
            calls.push(Call::Project(Operation::Fp32(pv)));
        }
        Job::compute(format!("tight T{t}"), calls, lib)
    }

    /// The same products and kernels per head, issued as a pipeline for a
    /// prompt tile. Each head has its own softmax, which starts as soon as
    /// that head's scores are stored, and its PV product follows the next
    /// head's QK on the MME. Rows and heads are independent in every kernel,
    /// so each stored value is the one the page-wide program stores.
    #[allow(clippy::too_many_arguments)]
    fn streamed(
        &self,
        t: u32,
        pages: u64,
        scores: Span,
        prob: Span,
        packed: Span,
        lib: &mut Library,
        dir: &Path,
    ) -> Result<Job> {
        let m = 6 * t;
        let fp = |b: Span, p| Fp8Matrix::new(b.address(), b.bytes(), p, 7);
        // Retained FP8 values replace this program's own conversion. Bind
        // them before any closure captures the packed values.
        let packed = self.values8.unwrap_or(packed);
        let qk_of = |k: Span, i: u64| -> Result<Call> {
            let a = part(self.query, HEADS, i % HEADS)?;
            let b = part(k, N * HEADS, i)?;
            let c = part(scores, N * HEADS, i)?;
            let qk = Gemm::bf16_nk(m, 256, 4096, bf(a, 256), bf(b, 256), bf(c, 4096))?
                .with_row_loop()
                .ok_or("score rows")?;
            Ok(Call::Project(Operation::Gemm(qk)))
        };
        let qk = |i: u64| qk_of(self.k, i);
        // The split pipeline reads the retained FP8 values; it has no
        // per-program value conversion.
        if let Some(area) = self.sram.filter(|_| self.values8.is_some() && self.split) {
            return self.split(t, pages, area, prob, lib, dir);
        }
        if self.compact {
            return Err("compact attention statistics need the split pipeline".into());
        }
        // Unit i stores its probabilities in SRAM slot i % 2. Its softmax
        // waits for the PV product of unit i - 2, the slot's last reader.
        let slots = self.sram;
        let prob_of = |i: u64| -> Result<Span> {
            match slots {
                Some(area) => Ok(area.subspan((i % 2) * PROB_SLOT, PROB_SLOT)?),
                None => part(prob, N * HEADS, i),
            }
        };
        // The descriptor admits SRAM operands only up to 2048 rows, so an
        // SRAM unit runs as two products of half the rows. Each row has
        // the same full-K reduction either way.
        let pv = |i: u64| -> Result<Vec<Call>> {
            let halves = if slots.is_some() { 2 } else { 1 };
            let p = prob_of(i)?;
            let v = part(packed, N * HEADS, i)?;
            let y = part(self.partial, N * HEADS, i)?;
            let mut out = vec![];
            for h in 0..halves {
                let p = part(p, halves, h)?;
                let y = part(y, halves, h)?;
                let c = Fp32Matrix::new(y.address(), y.bytes(), 256);
                let rows = m / u32::try_from(halves)?;
                let pv = Fp32Gemm::fp8_143(rows, 4096, 256, BLayout::Kn, fp(p, 4096), fp(v, 256), c)?
                    .with_split_loop(true)
                    .ok_or("value rows")?;
                out.push(Call::Project(Operation::Fp32(pv)));
            }
            Ok(out)
        };
        let units = pages * HEADS;
        // The first scores of a later group come from the job before it,
        // which computes them after its last score product.
        let ahead = self.ahead;
        // A group of fewer pages is always the tile's last.
        let next_k = self.next_k.filter(|_| pages == N);
        let mut calls = vec![];
        // Without retained FP8 values, each page converts its own values.
        let convert = self.values8.is_none();
        let mut sm_at = vec![usize::MAX; units as usize];
        let mut pv_at = vec![vec![]; units as usize];
        for i in 0..units {
            let page = i / HEADS;
            if i % HEADS == 0 {
                self.widen(page, pages, &mut calls, lib, dir)?;
            }
            if convert && i % HEADS == 0 {
                calls.push(Self::kernel(
                    lib,
                    dir,
                    "gaudium_attn_vnat8",
                    &[],
                    &[part(self.v, N, page)?, part(packed, N, page)?],
                )?);
            }
            if !(ahead && i == 0) {
                calls.push(qk(i)?);
            }
            let origin = u32::try_from(page * KV_CHUNK)?;
            sm_at[i as usize] = calls.len();
            calls.push(Self::kernel(
                lib,
                dir,
                "gaudium_attn_softmax16",
                &[t, 1, 0, origin, 1],
                &[
                    part(scores, N * HEADS, i)?,
                    self.cursor.subspan(0, 4)?,
                    prob_of(i)?,
                    part(self.stats, N * HEADS, i)?,
                ],
            )?);
            if i > 0 {
                for c in pv(i - 1)? {
                    pv_at[i as usize - 1].push(calls.len());
                    calls.push(c);
                }
            }
        }
        let mut edges = vec![];
        let mut reuse = vec![];
        // The next group's first scores, issued on the MME while the TPCs
        // run the last softmax. They overwrite the first unit's scores,
        // which that unit's softmax has read.
        if let Some(k) = next_k {
            let at = calls.len();
            calls.push(qk_of(k, 0)?);
            edges.push((sm_at[0], at));
            reuse.push(part(scores, N * HEADS, 0)?);
        }
        for c in pv(units - 1)? {
            pv_at[units as usize - 1].push(calls.len());
            calls.push(c);
        }
        let name = format!("stream T{t} P{pages}{}", if ahead { " A" } else { "" });
        if let Some(area) = slots {
            for i in 2..units as usize {
                edges.extend(pv_at[i - 2].iter().map(|&a| (a, sm_at[i])));
            }
            reuse.push(area);
        }
        if edges.iter().any(|&(a, b)| a >= b) {
            return Err("probability slot reuse out of order".into());
        }
        edges.sort_unstable();
        Job::reusing(name, calls, edges, reuse, lib)
    }

    /// The streamed pipeline with the scores in two alternating SRAM slots.
    /// Each head runs its score product and softmax in two halves of three
    /// query heads: half j (head j / 2, query heads 3 (j % 2) to
    /// 3 (j % 2) + 2) stores its scores in slot j % 2, and its probabilities
    /// and statistics in that half of the head's HBM slots. The score product
    /// of half j waits for the softmax of half j - 2, the slot's last reader.
    /// The value product of each head reads both halves' probabilities from
    /// HBM in one product. The MME issues both score halves of a head before
    /// the previous head's value product, so consecutive descriptors of the
    /// same kind share most registers.
    fn split(
        &self,
        t: u32,
        pages: u64,
        area: Span,
        prob: Span,
        lib: &mut Library,
        dir: &Path,
    ) -> Result<Job> {
        const _: () = assert!(2 * SCORE_SLOT == PROB_SRAM);
        let rows = 3 * t;
        if t != 512 || area.bytes() != 2 * SCORE_SLOT {
            return Err("invalid attention score slots".into());
        }
        let fp = |b: Span, p| Fp8Matrix::new(b.address(), b.bytes(), p, 7);
        let packed = self.values8.ok_or("split attention needs retained FP8 values")?;
        let slot = |j: u64| part(area, 2, j % 2);
        let half = |x: Span, j: u64| part(part(x, N * HEADS, j / 2)?, 2, j % 2);
        let qk_of = |k: Span, j: u64| -> Result<Call> {
            let a = part(part(self.query, HEADS, (j / 2) % HEADS)?, 2, j % 2)?;
            let b = part(k, N * HEADS, j / 2)?;
            let c = slot(j)?;
            let qk = Gemm::bf16_nk(rows, 256, 4096, bf(a, 256), bf(b, 256), bf(c, 4096))?
                .with_row_loop()
                .ok_or("score rows")?;
            Ok(Call::Project(Operation::Gemm(qk)))
        };
        let pv = |i: u64| -> Result<Call> {
            let p = part(prob, N * HEADS, i)?;
            let v = part(packed, N * HEADS, i)?;
            let y = part(self.partial, N * HEADS, i)?;
            let c = Fp32Matrix::new(y.address(), y.bytes(), 256);
            let pv = Fp32Gemm::fp8_143(2 * rows, 4096, 256, BLayout::Kn, fp(p, 4096), fp(v, 256), c)?
                .with_split_loop(true)
                .ok_or("value rows")?;
            Ok(Call::Project(Operation::Fp32(pv)))
        };
        let units = pages * HEADS;
        let halves = 2 * units;
        // The first scores of a later group come from the job before it.
        let ahead = self.ahead;
        let next_k = self.next_k.filter(|_| pages == N);
        let mut calls = vec![];
        let mut qk_at = vec![usize::MAX; halves as usize];
        let mut sm_at = vec![usize::MAX; halves as usize];
        for i in 0..units {
            if i % HEADS == 0 {
                self.widen(i / HEADS, pages, &mut calls, lib, dir)?;
            }
            for j in [2 * i, 2 * i + 1] {
                if !(ahead && j == 0) {
                    qk_at[j as usize] = calls.len();
                    calls.push(qk_of(self.k, j)?);
                }
                let origin = u32::try_from((i / HEADS) * KV_CHUNK)?;
                sm_at[j as usize] = calls.len();
                calls.push(Self::kernel(
                    lib,
                    dir,
                    if self.compact {
                        "gaudium_attn_softmax16c"
                    } else {
                        "gaudium_attn_softmax16"
                    },
                    &[t, 1, 0, origin, 1],
                    &[
                        slot(j)?,
                        self.cursor.subspan(0, 4)?,
                        half(prob, j)?,
                        half(self.stats, j)?,
                    ],
                )?);
            }
            if i > 0 {
                calls.push(pv(i - 1)?);
            }
        }
        // Every half from the third on has its own score product.
        let mut edges: Vec<(usize, usize)> =
            (2..halves as usize).map(|j| (sm_at[j - 2], qk_at[j])).collect();
        // The next group's first scores go to slot 0, last read by the
        // softmax of this job's second-to-last half.
        if let Some(k) = next_k {
            edges.push((sm_at[halves as usize - 2], calls.len()));
            calls.push(qk_of(k, 0)?);
        }
        calls.push(pv(units - 1)?);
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
    #[allow(clippy::too_many_arguments)]
    pub(super) fn diagonal(
        &self,
        u: u32,
        area: Span,
        prob: Span,
        partial: Span,
        stats: Span,
        lib: &mut Library,
        dir: &Path,
    ) -> Result<Job> {
        let rows = 3 * 512;
        if !self.compact
            || u == 0
            || u > KV_CHUNK as u32
            || !u.is_multiple_of(512)
            || area.bytes() != 2 * SCORE_SLOT
            || partial.bytes() != self.partial.bytes() / N
            || stats.bytes() != self.stats.bytes() / N
        {
            return Err("invalid diagonal attention page".into());
        }
        let (keys, values, line) = self.staged()?;
        let n = u64::from(u);
        let fp = |b: Span, p| Fp8Matrix::new(b.address(), b.bytes(), p, 7);
        // Head h of the staged page: its first u key rows and value rows.
        let key = |h: u64| keys.subspan(h * KV_CHUNK * 512, n * 512);
        let value = |h: u64| values.subspan(h * KV_CHUNK * 256, n * 256);
        // Half j of head j / 2: scores in SRAM slot j % 2 and probabilities
        // of u columns, both packed.
        let slot = |j: u64| -> Result<Span> { Ok(part(area, 2, j % 2)?.subspan(0, 2 * u64::from(rows) * n)?) };
        let probs = |h: u64| -> Result<Span> { Ok(part(prob, N * HEADS, h)?.subspan(0, 2 * u64::from(rows) * n)?) };
        let qk = |j: u64| -> Result<Call> {
            let a = part(part(self.query, HEADS, j / 2)?, 2, j % 2)?;
            let qk = Gemm::bf16_nk(rows, 256, u, bf(a, 256), bf(key(j / 2)?, 256), bf(slot(j)?, u))?
                .with_row_loop()
                .ok_or("diagonal score rows")?;
            Ok(Call::Project(Operation::Gemm(qk)))
        };
        let pv = |h: u64| -> Result<Call> {
            let y = part(partial, HEADS, h)?;
            let c = Fp32Matrix::new(y.address(), y.bytes(), 256);
            let pv = Fp32Gemm::fp8_143(2 * rows, u, 256, BLayout::Kn, fp(probs(h)?, u), fp(value(h)?, 256), c)?
                .with_split_loop(true)
                .ok_or("diagonal value rows")?;
            Ok(Call::Project(Operation::Fp32(pv)))
        };
        let mut calls = vec![];
        // Up to 1024 keys the scores of all four heads fit the area side by
        // side: the two score products of a head fill its part and one
        // softmax reads it, half the launches. Nothing is rewritten, so no
        // product waits for an earlier softmax.
        if HEADS * 2 * u64::from(2 * rows) * n <= area.bytes() {
            let slot = |h: u64| -> Result<Span> { Ok(part(area, HEADS, h)?.subspan(0, 2 * u64::from(2 * rows) * n)?) };
            for h in 0..HEADS {
                for j in 0..2 {
                    let a = part(part(self.query, HEADS, h)?, 2, j)?;
                    let qk = Gemm::bf16_nk(rows, 256, u, bf(a, 256), bf(key(h)?, 256), bf(part(slot(h)?, 2, j)?, u))?
                        .with_row_loop()
                        .ok_or("diagonal score rows")?;
                    calls.push(Call::Project(Operation::Gemm(qk)));
                }
                calls.push(Self::kernel(
                    lib,
                    dir,
                    "gaudium_attn_softmax16c",
                    &[512, 1, 0, 0, 2],
                    &[slot(h)?, line.subspan(0, 4)?, probs(h)?, part(stats, HEADS, h)?],
                )?);
                if h > 0 {
                    calls.push(pv(h - 1)?);
                }
            }
            calls.push(pv(HEADS - 1)?);
            return Job::reusing(format!("diagonal T512 U{u}"), calls, vec![], vec![area], lib);
        }
        let mut qk_at = vec![0; 2 * HEADS as usize];
        let mut sm_at = vec![0; 2 * HEADS as usize];
        for h in 0..HEADS {
            for j in [2 * h, 2 * h + 1] {
                qk_at[j as usize] = calls.len();
                calls.push(qk(j)?);
                sm_at[j as usize] = calls.len();
                calls.push(Self::kernel(
                    lib,
                    dir,
                    "gaudium_attn_softmax16c",
                    &[512, 1, 0, 0, 1],
                    &[slot(j)?, line.subspan(0, 4)?, part(probs(h)?, 2, j % 2)?, part(part(stats, HEADS, h)?, 2, j % 2)?],
                )?);
            }
            if h > 0 {
                calls.push(pv(h - 1)?);
            }
        }
        calls.push(pv(HEADS - 1)?);
        // The score product of half j waits for the softmax of half j - 2,
        // the last reader of its slot.
        let edges = (2..2 * HEADS as usize).map(|j| (sm_at[j - 2], qk_at[j])).collect();
        Job::reusing(format!("diagonal T512 U{u}"), calls, edges, vec![area], lib)
    }
}
