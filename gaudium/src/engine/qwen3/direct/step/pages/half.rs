//! BF16 scores and interleaved probabilities for the long prompt.
use super::*;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Fp8Matrix, Gemm};
fn bf(x: Span, p: u32) -> Bf16Matrix {
    Bf16Matrix::new(x.address(), x.bytes(), p)
}
impl Scratch {
    pub(super) fn half(&self, t: u32, lib: &mut Library, dir: &Path) -> Result<Job> {
        let m = 6 * t;
        let scores = self.scores.subspan(0, self.scores.bytes() / 2)?;
        let prob = self.prob.subspan(0, self.prob.bytes() / 2)?;
        let fp = |b: Span, p| Fp8Matrix::new(b.address(), b.bytes(), p, 7);
        let packed = self.scores.subspan(scores.bytes(), BANK / 2)?;
        let mut calls = vec![Self::kernel(
            lib,
            dir,
            "gaudium_attn_vnat8",
            &[],
            &[self.v, packed],
        )?];
        // TODO(rusty-bends-overhaul): every score, probability and value
        // covers the same page and head in the interleaved V cache.
        for page in 0..N {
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
        for i in 0..N * HEADS {
            let p = part(prob, N * HEADS, i)?;
            let v = part(packed, N * HEADS, i)?;
            let y = part(self.partial, N * HEADS, i)?;
            let c = Fp32Matrix::new(y.address(), y.bytes(), 256);
            let pv = Fp32Gemm::fp8_143(m, 4096, 256, BLayout::Kn, fp(p, 4096), fp(v, 256), c)?;
            let pv = if t >= 256 { pv.with_split_loop(true) } else { pv.with_split_rows() }
                .ok_or("value rows")?;
            calls.push(Call::Project(Operation::Fp32(pv)));
        }
        Job::compute(format!("half T{t}"), calls, lib)
    }
}
