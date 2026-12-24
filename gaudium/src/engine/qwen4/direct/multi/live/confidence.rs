//! Use the drafter's own seven transitions to choose how many rows to
//! verify. Neither the decision nor its estimates supply an output token.
use super::Result;

const TOP: usize = 16;
const STEPS: usize = 7;
const EDGES: usize = TOP * TOP;
const TABLE: usize = EDGES * STEPS;

// Median costs in microseconds, including the proposal pass. The temperature
// calibrates the 16-way probabilities of the candidate selector, independent
// of the user's sampling temperature. See the Direct DFlash2 measurements.
const COST: [(usize, f64); 3] = [(2, 8820.), (4, 10310.), (8, 13410.)];
const SCALE: f32 = 1.4;

/// The tokens expected of a step of one row, of two, and so on.
pub(super) type Expected = [f64; STEPS + 1];

// TODO(rusty-bends-overhaul): the walk starts with the anchor, follows the
// first maximum at each edge, and only selects an available verify width.
// The budget clips expected emissions, never the target's acceptance test.
pub(super) fn choose(bytes: &[u8], left: usize) -> Result<usize> {
    expect(bytes, left).map(|(width, _)| width)
}

/// [`choose`], and the tokens a step of any rows is expected to give. A score that is not finite ends the
/// walk: nothing is expected of the drafts from there on, and the reply goes on.
// TODO(rusty-bends-overhaul): no score of a drafter ends a request, and a table without a finite first
// edge asks for the smallest step.
pub(super) fn expect(bytes: &[u8], left: usize) -> Result<(usize, Expected)> {
    if bytes.len() != TABLE * 4 || left == 0 {
        return Err("invalid DFlash2 score table or remaining budget".into());
    }
    let mut prev = 0;
    // A match at depth i helps only if every earlier draft matched. Sum
    // prefix survival probabilities and count the guaranteed target token.
    let mut survive = 1.;
    let mut tokens = 1.;
    let (mut width, mut best_rate) = (2, 0.);
    let mut expected = [1.; STEPS + 1];
    'walk: for (i, group) in bytes.chunks_exact(EDGES * 4).enumerate() {
        let start = prev * TOP * 4;
        let row = &group[start..start + TOP * 4];
        let mut scores = [0f32; TOP];
        let mut top = f32::NEG_INFINITY;
        for (j, word) in row.chunks_exact(4).enumerate() {
            let score = f32::from_le_bytes(word.try_into()?);
            if !score.is_finite() {
                expected[i + 1..].fill(tokens);
                break 'walk;
            }
            if score > top {
                top = score;
                prev = j;
            }
            scores[j] = score;
        }
        let sum = scores
            .iter()
            .map(|v| ((*v - top) / SCALE).exp())
            .sum::<f32>();
        survive /= f64::from(sum);
        if i + 1 < left {
            tokens += survive;
        }
        expected[i + 1] = tokens;
        if let Some((t, cost)) = COST.iter().find(|(t, _)| *t == i + 2) {
            let rate = tokens / cost;
            if rate > best_rate {
                width = *t;
                best_rate = rate;
            }
        }
    }
    Ok((width, expected))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn bytes(scores: &[f32]) -> Vec<u8> {
        scores.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    #[test]
    fn selection_follows_only_the_greedy_chain_and_stops_at_the_budget() {
        let mut scores = vec![0.; TABLE];
        assert_eq!(choose(&bytes(&scores), 99).unwrap(), 2);
        for i in 0..3 {
            scores[i * EDGES + i * TOP + i + 1] = 30.;
        }
        assert_eq!(choose(&bytes(&scores), 99).unwrap(), 4);
        for i in 3..STEPS {
            scores[i * EDGES + i * TOP + i + 1] = 30.;
        }
        let data = bytes(&scores);
        assert_eq!(choose(&data, 99).unwrap(), 8);
        assert_eq!(choose(&data, 4).unwrap(), 4);
        assert_eq!(choose(&data, 2).unwrap(), 2);
        assert_eq!(choose(&data, 1).unwrap(), 2);
        for left in [99, 4, 1] {
            let (_, got) = expect(&data, left).unwrap();
            assert!((1..).zip(got).all(|(rows, e)| (e - f64::from(rows.min(left as u32))).abs() < 1e-3), "{got:?}");
        }
        assert!(choose(&data, 0).is_err());
        assert!(choose(&data[4..], 99).is_err());
        scores[0] = 30.; // Tie goes left into a flat row, not into the strong branch.
        assert_eq!(choose(&bytes(&scores), 99).unwrap(), 2);
    }

    #[test]
    fn a_score_that_is_not_finite_drops_the_drafts_from_there_on() {
        let mut sure = vec![0.; TABLE];
        for i in 0..STEPS {
            sure[i * EDGES + if i == 0 { 1 } else { TOP + 1 }] = 30.;
        }
        assert_eq!(choose(&bytes(&sure), 99).unwrap(), 8);
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            // (the edge it is at, the rows still worth verifying)
            for (edge, rows) in [(0, 2), (1, 2), (3, 4), (6, 4)] {
                let mut scores = sure.clone();
                scores[edge * EDGES + if edge == 0 { 0 } else { TOP }] = v;
                let (width, expected) = expect(&bytes(&scores), 99).unwrap();
                assert_eq!(width, rows, "{v} at edge {edge}");
                assert!((0..=STEPS).all(|i| (expected[i] - (i.min(edge) + 1) as f64).abs() < 1e-3), "{expected:?}");
            }
            let mut elsewhere = sure.clone();
            elsewhere[EDGES] = v;
            assert_eq!(choose(&bytes(&elsewhere), 99).unwrap(), 8, "a row the walk does not read");
        }
    }
}
