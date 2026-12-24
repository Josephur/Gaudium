//! Shorten verification when the current proposal chain is unlikely to
//! reach its eighth edge. The target still verifies every emitted draft.

use super::Result;

const EDGES: usize = 8;
const CANDIDATES: usize = 16;
const ROW: usize = 64;
const SCORE_WORDS: usize = EDGES * CANDIDATES * CANDIDATES;
const RMS_WORDS: usize = (EDGES + 1) * ROW;

// TODO(rusty-bends-overhaul): only choose between two prepared widths
// when either fits. Leave explicit widths and chunk tails to the caller.
pub(super) fn choose(
    widths: &[u64],
    room: u64,
    left: usize,
    mut read: impl FnMut(&str, u32) -> Result<Vec<u32>>,
) -> Result<Option<u64>> {
    if !widths.contains(&7) || !widths.contains(&15) || room < 16 {
        return Ok(None);
    }
    if left <= EDGES {
        return Ok(Some(7));
    }
    let scores = read("blk_scores", SCORE_WORDS as u32)?;
    let scales = read("D4_brms", RMS_WORDS as u32)?;
    Ok(Some(if wide(&scores, &scales)? { 15 } else { 7 }))
}

// TODO(rusty-bends-overhaul): follow the first eight greedy edges (lowest
// index wins ties). Their likelihood never overrides a target decision, and
// a score or scale that is not finite ends the walk, never the request.
fn wide(scores: &[u32], scales: &[u32]) -> Result<bool> {
    if scores.len() != SCORE_WORDS || scales.len() != RMS_WORDS {
        return Err("bad DSpine confidence shape".into());
    }
    let mut best = 0;
    // As in the on-device confidence walk, divide scores by the
    // *next* row's RMS value. Row zero is the anchor.
    let mut survival = 1.;
    for (s, step) in scores.chunks_exact(CANDIDATES * CANDIDATES).enumerate() {
        let scale = f32::from_bits(scales[(s + 1) * ROW]);
        if !(scale > 0. && scale.is_finite()) {
            return Ok(false);
        }
        let row = &step[best * CANDIDATES..(best + 1) * CANDIDATES];
        best = 0;
        let mut high = f32::NEG_INFINITY;
        for (i, &bits) in row.iter().enumerate() {
            let v = f32::from_bits(bits);
            if !v.is_finite() {
                return Ok(false);
            }
            if v > high {
                high = v;
                best = i
            }
        }
        let norm = row
            .iter()
            .map(|&bits| ((f32::from_bits(bits) - high) / scale).max(-30.).exp())
            .sum::<f32>();
        survival /= norm;
        // A score here estimates only the drafter's own certainty.
        // Below a quarter, avoid paying for the second eight rows.
        if survival < 0.25 {
            return Ok(false);
        }
    }
    Ok(true)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trust_depends_on_the_chosen_chain() -> Result<()> {
        let mut a = vec![0; SCORE_WORDS];
        let mut r = vec![1f32.to_bits(); RMS_WORDS];
        assert!(!wide(&a, &r)?);
        for j in 0..8 {
            a[j * 256 + j * 16 + j + 1] = 20f32.to_bits();
        }
        assert!(wide(&a, &r)?);
        a[8] = 20f32.to_bits();
        assert!(wide(&a, &r)?);
        a[7 * 256 + 7 * 16 + 8] = 0;
        assert!(!wide(&a, &r)?);
        assert!(wide(&a[1..], &r).is_err());
        assert!(wide(&a, &r[..r.len() - 1]).is_err());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut sure = a.clone();
            sure[7 * 256 + 7 * 16 + 8] = 20f32.to_bits();
            assert!(wide(&sure, &r)?);
            sure[0] = bad.to_bits();
            assert!(!wide(&sure, &r)?, "the reply goes on with the shorter step");
        }
        r[0] = f32::NAN.to_bits();
        assert!(!wide(&a, &r)?);
        a[7 * 256 + 7 * 16 + 8] = 20f32.to_bits();
        assert!(wide(&a, &r)?);
        for bad in [0., f32::NAN, f32::INFINITY] {
            r[64] = bad.to_bits();
            assert!(!wide(&a, &r)?);
        }
        Ok(())
    }

    #[test]
    fn only_an_adaptive_full_block_needs_reads() -> Result<()> {
        let never = |_: &str, _: u32| -> Result<Vec<u32>> { panic!("unexpected score read") };
        for widths in [vec![], vec![7], vec![15]] {
            assert_eq!(choose(&widths, 128, 32, never)?, None);
        }
        assert_eq!(choose(&[7, 15], 15, 32, never)?, None);
        assert_eq!(choose(&[15, 7], 16, 8, never)?, Some(7));
        let mut reads = vec![];
        assert_eq!(
            choose(&[7, 15], 16, 9, |field, n| {
                reads.push((field.to_owned(), n));
                Ok(vec![1f32.to_bits(); n as usize])
            })?,
            Some(7)
        );
        assert_eq!(
            reads,
            [("blk_scores".to_owned(), 2048), ("D4_brms".to_owned(), 576)]
        );
        assert!(choose(&[7, 15], 16, 9, |_, _| Err("read failed".into())).is_err());
        Ok(())
    }
}
