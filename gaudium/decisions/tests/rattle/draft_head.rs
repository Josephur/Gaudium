//! Whether a drafter reads its target's output matrix, asked of both languages.
use super::EDGES;
use gaudium_decisions::ds_shares_head;
use gaudium_rattle::safety::draft_head::shares;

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
    // (every vocabulary but the empty one)
    assert_eq!(shared, EDGES.len() - 1);
}
