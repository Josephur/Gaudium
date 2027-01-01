//! The rows of a drafter's readout, and whether it reads its target's output matrix, asked of both languages.
use super::{near, num, EDGES};
use gaudium_both::both::Dice;
use gaudium_decisions::{ds_draft_token, ds_shares_head};
use gaudium_rattle::safety::draft_head::{shares, token};

#[test]
fn both_put_the_same_token_in_every_row() {
    let mut d = Dice(1518);
    for _ in 0..200_000 {
        let vocab = num(&mut d);
        let rows = near(&mut d, vocab);
        let (back, eos_back) = (d.below(130) as u64, d.below(260) as u64);
        let row = near(&mut d, rows.saturating_sub(back));
        let eos = (d.below(5) > 0).then(|| near(&mut d, vocab.saturating_sub(eos_back)));
        let got = token(row, rows, vocab, eos);
        assert_eq!(got, ds_draft_token(row, rows, vocab, eos), "{row} {rows} {vocab} {eos:?}");
        assert!(rows < vocab || got == row);
        assert!(row >= rows || rows > vocab || got < vocab);
    }
}

#[test]
fn both_share_the_output_matrix_in_the_same_loads() {
    let mut shared = 0;
    for rows in EDGES {
        for vocab in EDGES {
            for (target, draft) in [(false, false), (false, true), (true, false), (true, true)] {
                let got = shares(target, draft, rows, vocab);
                assert_eq!(got, ds_shares_head(target, draft, rows, vocab), "{target} {draft} {rows} {vocab}");
                shared += usize::from(got);
            }
        }
    }
    // (every vocabulary but the empty one and those with more rows than an `i32` counts)
    assert_eq!(shared, EDGES.iter().filter(|&&v| v > 0 && v < 1 << 31).count());
}
