//! On the card: the pick of the best score among the tokens of a vocabulary of no whole blocks,
//! whatever the rows behind them hold.
use super::catalog::made::made;
use crate::engine::{
    direct_graph::Take,
    direct_load::upload,
    direct_vit::card_tests::{path, time, with_room},
};
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use g2cf_exec::{
    packets::dag::{Node, Operation},
    tpc::{
        Cache,
        Element::{Bf16, I32},
        Operand::{Input, Output},
    },
};

/// What the rows behind the vocabulary and the tokens hold in each kind of rows the test gives the
/// card. In all of them the tokens score below zero, as behind an end of turn.
const KINDS: [&str; 7] = [
    "zeros behind the vocabulary, as the product leaves them",
    "the highest score behind the vocabulary",
    "the best token at the edge of a block, a high score behind the vocabulary",
    "three best tokens of one score",
    "infinite scores behind the vocabulary",
    "no numbers behind the vocabulary",
    "a token whose score is no number",
];

/// The lowest row among the best scores of `scores`, as the card's pick has it.
fn best(scores: &[u16]) -> u32 {
    (1..scores.len()).fold(0, |best, i| if bf16_to_f32(scores[i]) > bf16_to_f32(scores[best]) { i } else { best }) as u32
}

/// `rows` rows of `vocab` scores of the kind `kind` of [`KINDS`], and the pick the card owes for
/// each: the best of its first `tokens` scores, or 0 for a row with a token whose score is no number
/// (`kernels/tpc/ga_argmax_gaudi2.c`). `seed` moves the best tokens.
fn case(kind: usize, seed: u64, tokens: u64, vocab: u64, rows: u64) -> (Vec<u16>, Vec<u32>) {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (kind as u64 + 1) << 32 ^ rows;
    let mut next = |below: u64| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % below
    };
    let behind = [0x0000, 0x7f7f, 0x7149, 0x0000, 0x7f80, 0x7fc0, 0x0000][kind];
    let part = tokens / 128 * 128;
    // (the ends of the first block, of the last whole one and of the part block behind it)
    let edges = [0, 1, 127, 128, part - 1, part, tokens - 2, tokens - 1];
    let (mut scores, mut picks) = (Vec::with_capacity((vocab * rows) as usize), vec![]);
    for r in 0..rows {
        let at = scores.len();
        scores.extend((0..tokens).map(|_| f32_to_bf16_rne(-1.0 - next(39 << 10) as f32 / 1024.0)));
        scores.extend((tokens..vocab).map(|_| behind));
        let row = &mut scores[at..];
        let peak = if kind == 2 { edges[((r + seed) % 8) as usize] } else { next(tokens) };
        row[peak as usize] = f32_to_bf16_rne(-0.5);
        let mut pick = peak;
        if kind == 3 {
            // (one of the equal ones is the last token, the pick is the lowest of the three)
            let other = next(tokens);
            (row[other as usize], row[tokens as usize - 1]) = (row[peak as usize], row[peak as usize]);
            pick = peak.min(other);
        }
        if kind == 6 {
            let no = next(tokens);
            row[no as usize] = if r % 2 == 0 { 0x7fc0 } else { 0xff80 };
            pick = 0;
        }
        picks.push(pick as u32);
    }
    (scores, picks)
}

#[test]
fn the_rows_of_the_card_test_owe_the_best_token_whatever_is_behind_the_vocabulary() {
    let (tokens, vocab) = (248_168u64, 248_192u64);
    for kind in 0..KINDS.len() {
        for rows in [1, 16] {
            for seed in 0..3 {
                let (scores, picks) = case(kind, seed, tokens, vocab, rows);
                assert_eq!((scores.len() as u64, picks.len() as u64), (vocab * rows, rows), "{kind}");
                for (r, (row, &pick)) in scores.chunks_exact(vocab as usize).zip(&picks).enumerate() {
                    let what = format!("{}, seed {seed}, row {r} of {rows}", KINDS[kind]);
                    let (own, behind) = row.split_at(tokens as usize);
                    assert!(own.iter().filter(|&&v| !bf16_to_f32(v).is_finite()).count() == usize::from(kind == 6), "{what}");
                    assert!(own.iter().all(|&v| !(bf16_to_f32(v) >= 0.0)), "{what}");
                    if kind == 6 {
                        assert_eq!(pick, 0, "{what}");
                        continue;
                    }
                    assert_eq!(pick, best(own), "{what}");
                    // a pick over the whole row would name a row behind the vocabulary: each of them scores more
                    assert!(behind.iter().all(|&v| !(bf16_to_f32(v) <= bf16_to_f32(own[pick as usize]))), "{what}");
                    if kind == 3 {
                        let top = own[pick as usize];
                        assert_eq!((own.iter().filter(|&&v| v == top).count(), own[tokens as usize - 1]), (3, top), "{what}");
                    }
                }
                // (the edges are all met: a row for each, over the seeds)
                if kind == 2 && rows == 16 && seed == 0 {
                    let part = (tokens / 128 * 128) as u32;
                    assert_eq!(picks[..8], [0, 1, 127, 128, part - 1, part, tokens as u32 - 2, tokens as u32 - 1]);
                }
            }
        }
    }
}

/// The pick the engine binds for a model with rows behind its vocabulary names the best token of
/// every row, whatever those rows hold: zeros as the product leaves them, higher scores than any
/// token has, infinite ones and no numbers. The launch is the one a step has, at the model's own
/// counts and at every width of a step (1, 8 and 16 rows), with the best token at the ends of the
/// blocks and among equal ones. The rows change from round to round, for about four seconds in all,
/// so that the record of the run shows them. Prints what one more such launch costs, and one over
/// whole rows. Needs the card, `GAUDIUM_KERNELS`, `GAUDIUM_H6` and `GAUDIUM_MODEL`: a model with
/// rows behind its vocabulary, for its counts, the firmware's choice and the dashboard's record.
#[test]
#[ignore = "needs the card"]
fn card_the_best_score_is_picked_among_the_tokens_alone() {
    let (dir, model) = (path("GAUDIUM_KERNELS"), path("GAUDIUM_MODEL"));
    let spec = crate::engine::model_spec(&model).unwrap();
    let (tokens, vocab) = (spec.tokens, spec.vocab);
    assert!(tokens < vocab, "{} has no rows behind its vocabulary", model.display());
    with_room(&model, 1 << 30, spec.is_moe(), |session, live| {
        live.set_phase("prefill", "comparing the picks among the tokens");
        let buffer = session.alloc_hbm_aligned((1 << 30) - (1 << 20), 4096).unwrap();
        let at = |s: g2cf_exec::arena::Span| s.address() - buffer.address();
        let (mut wrong, mut compared) = (Vec::new(), 0u64);
        let widths = [1u64, 8, 16];
        for rows in widths {
            let (v, t) = (u32::try_from(vocab).unwrap(), rows as u32);
            let mut all = Take { from: buffer.span(), used: 0 };
            let (scores, picks) = (all.take(v, t, 2).unwrap(), all.take(1, t, 4).unwrap());
            let dims: [&[u32]; 2] = [&[v, t], &[1, t]];
            let operands = [(Input(Bf16), dims[0]), (Output(I32), dims[1])];
            // the engine's contract of the pick among the tokens, and the one over whole rows for its time
            let [own, whole] = [&[0, tokens as u32][..], &[0][..]].map(|params| made("argmax_fwd_bf16", params, &operands).unwrap().unwrap());
            let object = std::fs::read(dir.join(own.file)).unwrap();
            let [own, whole] = [own, whole].map(|p| {
                let text = p.authenticate(&object).unwrap();
                let staged = session.stage_kernel(&text).unwrap();
                let args = p.args(&[scores, picks]).unwrap();
                let launch = |b: &g2cf_exec::runtime::dag::DagBinder<'_>| {
                    Ok(vec![Node { op: Operation::Tpc(b.tpc_launch(staged, &text, &args, p.sig.scalars, p.sig.space, Cache::Prefetch)?), after: vec![] }])
                };
                session.prepare(launch).unwrap()
            });
            // kind -> (picks, picks that differ, the first of them)
            let mut by_kind = vec![(0u64, 0u64, String::new()); KINDS.len()];
            let begun = std::time::Instant::now();
            for round in 0..64u64 {
                for (kind, of) in by_kind.iter_mut().enumerate() {
                    let (given, want) = case(kind, round, tokens, vocab, rows);
                    let bytes: Vec<u8> = given.iter().flat_map(|v| v.to_le_bytes()).collect();
                    upload(session, buffer, at(scores), &bytes).unwrap();
                    // (a pick the launch leaves alone is no row of any readout)
                    upload(session, buffer, at(picks), &vec![0xff; picks.bytes() as usize]).unwrap();
                    session.run(&own).unwrap();
                    let raw = session.download_range(buffer, at(picks), picks.bytes()).unwrap();
                    let got: Vec<u32> = raw.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
                    assert_eq!(got.len(), want.len());
                    for (r, (&g, &w)) in got.iter().zip(&want).enumerate() {
                        of.0 += 1;
                        if g != w {
                            if of.1 == 0 {
                                of.2 = format!("round {round} row {r}: row {g} for {w}, of {tokens} tokens");
                            }
                            of.1 += 1;
                        }
                    }
                    compared += want.len() as u64;
                    live.prefill_progress(compared);
                }
                // (about four seconds over the widths, and one round of each at least)
                if begun.elapsed().as_millis() > 4000 / widths.len() as u128 {
                    break;
                }
            }
            for (kind, (picks, off, first)) in by_kind.into_iter().enumerate() {
                eprintln!("{} {rows} rows, {}: {picks} picks, {off} differ {first}", if off == 0 { "SAME PICKS" } else { "DIFFERENT" }, KINDS[kind]);
                if off > 0 {
                    wrong.push(format!("{rows} rows, {}: {off} of {picks} differ, {first}", KINDS[kind]));
                }
            }
            time(session, &format!("pick among {tokens} tokens of {rows} rows of {vocab}"), false, &|i| vec![&own; i]);
            time(session, &format!("pick over {rows} whole rows of {vocab}"), false, &|i| vec![&whole; i]);
            session.release(own).unwrap();
            session.release(whole).unwrap();
        }
        eprintln!("{compared} picks compared");
        assert!(wrong.is_empty(), "{wrong:#?}");
    });
}
