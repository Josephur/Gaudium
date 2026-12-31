//! On the card: the addition that masks the readout of a vocabulary of no whole blocks, over every BF16
//! value a score can have.
use super::catalog::made::made;
use crate::engine::{
    direct_graph::Take,
    direct_load::upload,
    direct_vit::card_tests::{path, time, with_room},
    lm_head,
};
use g2cf_exec::{
    packets::dag::{Node, Operation},
    tpc::{
        Cache,
        Element::Bf16,
        Operand::{Input, Output},
    },
};

/// What a BF16 value is, for the count of a kind.
fn kind(v: u16) -> &'static str {
    match (v >> 7 & 0xff, v & 0x7f) {
        (0, 0) => "zero",
        (0, _) => "subnormal",
        (0xff, 0) => "infinite",
        (0xff, _) => "not a number",
        _ => "normal",
    }
}

/// The scores of `rows` rows of `vocab`: every BF16 value in turn where a token is (a row has more
/// tokens than there are values), and a zero of either sign behind them, as the product of a row of
/// zero weights is.
fn scores(tokens: u64, vocab: u64, rows: u64) -> Vec<u16> {
    let token = |r: u64, v: u64| ((r * tokens + v) % 65_536) as u16;
    (0..rows).flat_map(|r| (0..vocab).map(move |v| if v < tokens { token(r, v) } else { (v as u16 & 1) << 15 })).collect()
}

/// The sum a masked readout may hold for the score `a` at `v`: the score itself where a token is,
/// and the one value of a row behind the vocabulary. A score that is no number stays none.
fn kept(a: u16, sum: u16, v: u64, tokens: u64) -> bool {
    if v >= tokens {
        return sum == lm_head::BF16_NEVER;
    }
    sum == a || kind(a) == "not a number" && kind(sum) == "not a number"
}

#[test]
fn the_rows_of_the_card_test_hold_every_value_and_both_zeros() {
    let (tokens, vocab) = (248_168, 248_192);
    let rows = scores(tokens, vocab, 2);
    let mut seen = vec![false; 65_536];
    rows[..tokens as usize].iter().for_each(|&v| seen[usize::from(v)] = true);
    assert!(seen.iter().all(|&s| s) && rows.len() as u64 == 2 * vocab);
    assert_eq!(rows[tokens as usize..vocab as usize].iter().filter(|&&v| v == 0x8000).count(), 12);
    assert!(rows[tokens as usize..vocab as usize].iter().all(|&v| v << 1 == 0));
    assert_eq!(rows[vocab as usize], (tokens % 65_536) as u16);
    assert_eq!([0x0000, 0x0001, 0x8000, 0x7f80, 0x7fc0, 0x3f80].map(kind), ["zero", "subnormal", "zero", "infinite", "not a number", "normal"]);
    assert!(kept(0x0001, 0x0001, 0, tokens) && !kept(0x0001, 0x0000, 0, tokens) && !kept(0x8000, 0x0000, 0, tokens));
    assert!(kept(0x7fc1, 0xffc0, 0, tokens) && !kept(0x7fc1, 0x7f80, 0, tokens));
    assert!(kept(0, lm_head::BF16_NEVER, tokens, tokens) && !kept(0, 0, tokens, tokens));
}

/// The masked readout holds the product's own bits for every token, whatever BF16 value its score
/// has, and the one low value in every row behind the vocabulary: the launch the engine binds for
/// its sum, of the model's own counts, for a step of one row and of sixteen. Prints what one more
/// such launch costs. Needs the card, `GAUDIUM_KERNELS`, `GAUDIUM_H6` and `GAUDIUM_MODEL`: a model
/// with rows behind its vocabulary, for its counts, the firmware's choice and the dashboard's record.
#[test]
#[ignore = "needs the card"]
fn card_the_mask_keeps_every_score_and_bars_every_row_behind_the_vocabulary() {
    let (dir, model) = (path("GAUDIUM_KERNELS"), path("GAUDIUM_MODEL"));
    let spec = crate::engine::model_spec(&model).unwrap();
    let (tokens, vocab) = (spec.tokens, spec.vocab);
    assert!(tokens < vocab, "{} has no rows behind its vocabulary", model.display());
    with_room(&model, 1 << 30, spec.is_moe(), |session, live| {
        live.set_phase("prefill", "comparing the masked readout with its scores");
        let buffer = session.alloc_hbm_aligned((1 << 30) - (1 << 20), 4096).unwrap();
        let mut wrong = Vec::new();
        for rows in [1u64, 16] {
            let n = u32::try_from(vocab * rows).unwrap();
            let mut all = Take { from: buffer.span(), used: 0 };
            let [a, b, sum] = [(); 3].map(|()| all.take(n, 1, 2).unwrap());
            let at = |s: g2cf_exec::arena::Span| s.address() - buffer.address();
            let given = scores(tokens, vocab, rows);
            let bytes: Vec<u8> = given.iter().flat_map(|v| v.to_le_bytes()).collect();
            upload(session, buffer, at(a), &bytes).unwrap();
            upload(session, buffer, at(b), &lm_head::tail_bytes(tokens, vocab, rows).unwrap()).unwrap();
            // (a sum the launch leaves alone is no score and no mask)
            upload(session, buffer, at(sum), &vec![0x55; sum.bytes() as usize]).unwrap();
            let dims = [n];
            let p = made("add_fwd_bf16", &[], &[(Input(Bf16), &dims[..]), (Input(Bf16), &dims[..]), (Output(Bf16), &dims[..])]).unwrap().unwrap();
            let object = std::fs::read(dir.join(p.file)).unwrap();
            let text = p.authenticate(&object).unwrap();
            let staged = session.stage_kernel(&text).unwrap();
            let args = p.args(&[a, b, sum]).unwrap();
            let dag = session
                .prepare(|binder| Ok(vec![Node { op: Operation::Tpc(binder.tpc_launch(staged, &text, &args, p.sig.scalars, p.sig.space, Cache::Prefetch)?), after: vec![] }]))
                .unwrap();
            eprintln!("{rows} rows of {vocab} for {tokens} tokens: {:?}", session.run(&dag).unwrap());
            let raw = session.download_range(buffer, at(sum), sum.bytes()).unwrap();
            let got: Vec<u16> = raw.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect();
            assert_eq!(got.len(), given.len());
            // (kind of the score, or the rows behind the vocabulary) -> (sums, sums that are not kept, the first of them)
            let mut by_kind: std::collections::BTreeMap<&str, (u64, u64, String)> = Default::default();
            for (i, (&x, &y)) in given.iter().zip(&got).enumerate() {
                let v = i as u64 % vocab;
                let of = by_kind.entry(if v < tokens { kind(x) } else { "behind the vocabulary" }).or_default();
                of.0 += 1;
                if !kept(x, y, v, tokens) {
                    if of.1 == 0 {
                        of.2 = format!("row {} entry {v}: {x:#06x} gave {y:#06x}", i as u64 / vocab);
                    }
                    of.1 += 1;
                }
            }
            for (what, (sums, off, first)) in by_kind {
                eprintln!("{} {rows} rows, {what}: {sums} sums, {off} differ {first}", if off == 0 { "SAME BITS" } else { "DIFFERENT" });
                if off > 0 {
                    wrong.push(format!("{rows} rows, {what}: {off} of {sums} differ, {first}"));
                }
            }
            time(session, &format!("mask of {rows} rows of {vocab}"), false, &|i| vec![&dag; i]);
            session.release(dag).unwrap();
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    });
}
