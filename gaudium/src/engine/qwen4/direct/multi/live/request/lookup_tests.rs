//! Simulated target and drafter with independent greedy and sampled oracles.
use super::*;
use crate::engine::qwen4::KV_CHUNK;

#[test]
fn generated_matches_only_extend_a_shorter_adaptive_horizon() -> Result<()> {
    let hit = lookup::LookupHit {
        tokens: vec![50, 71, 72, 73],
        meta: lookup::LookupMeta {
            match_len: 6,
            match_end: 6,
            width: 4,
        },
    };
    let draft = vec![50, 1, 2, 3, 4, 5, 6, 7];
    for width in [2, 4, 8] {
        let competing = Proposal::Competing(draft.clone(), hit.clone());
        let (block, origin) = prepare_step(7, true, 10, 4096, 8, &[40, 41, 50], competing, || Ok(width))?;
        if width == 2 {
            assert_eq!(block, hit.tokens);
            assert_eq!(origin, StepOrigin::Lookup(hit.meta));
        } else {
            assert_eq!(block, draft[..width]);
            assert_eq!(origin, StepOrigin::Drafter);
        }
    }
    let competing = Proposal::Competing(draft, hit);
    assert!(prepare_step(7, false, 10, 4096, 8, &[40, 41, 50], competing, || unreachable!()).is_err());
    let last = prepare_step(
        0,
        true,
        10,
        4096,
        8,
        &[40, 41, 50],
        Proposal::Empty,
        || unreachable!(),
    )?;
    assert_eq!(last, (vec![50], StepOrigin::Plain));
    Ok(())
}

#[test]
fn prepare_step_enforces_lookup_invariants_and_never_reads_stale_blk_scores() -> Result<()> {
    let hit = lookup::LookupHit {
        tokens: vec![50, 51, 52, 53],
        meta: lookup::LookupMeta {
            match_len: 6,
            match_end: 10,
            width: 4,
        },
    };
    // Lookup proposal must NEVER invoke choose_width (blk_scores is stale under Mode::Context).
    let (inputs, origin) = prepare_step(
        7,
        true,
        10,
        4096,
        10,
        &[50],
        Proposal::Lookup(hit.clone()),
        || panic!("choose_width must never run on a lookup proposal"),
    )?;
    assert_eq!(inputs, vec![50, 51, 52, 53]);
    assert_eq!(origin, StepOrigin::Lookup(hit.meta));

    // Pinned k=7 (!adaptive) must reject a T=4 lookup proposal.
    assert!(prepare_step(
        7,
        false,
        10,
        4096,
        10,
        &[50],
        Proposal::Lookup(hit.clone()),
        || unreachable!(),
    )
    .is_err());

    // Wrong anchor or cursor must fail closed.
    assert!(prepare_step(
        7,
        true,
        10,
        4096,
        10,
        &[99],
        Proposal::Lookup(hit.clone()),
        || unreachable!(),
    )
    .is_err());
    assert!(prepare_step(
        7,
        true,
        11,
        4096,
        10,
        &[50],
        Proposal::Lookup(hit.clone()),
        || unreachable!(),
    )
    .is_err());

    // Out-of-vocab token in lookup proposal must fail closed.
    let mut bad_tok = hit.clone();
    bad_tok.tokens[2] = VOCAB as i32;
    assert!(prepare_step(
        7,
        true,
        10,
        4096,
        10,
        &[50],
        Proposal::Lookup(bad_tok),
        || unreachable!(),
    )
    .is_err());

    // Width exceeding max(k=1 -> 2) must fail closed.
    assert!(prepare_step(
        1,
        true,
        10,
        4096,
        10,
        &[50],
        Proposal::Lookup(hit.clone()),
        || unreachable!(),
    )
    .is_err());

    // Empty proposal when max > 1 must fail closed.
    assert!(prepare_step(7, true, 10, 4096, 10, &[50], Proposal::Empty, || Ok(4)).is_err());

    // At max == 1 (K=0 or near-4096 ceiling), always fall back to Plain T=1.
    let (plain_k0, origin_k0) =
        prepare_step(0, false, 10, 4096, 10, &[50], Proposal::Empty, || unreachable!())?;
    assert_eq!((plain_k0, origin_k0), (vec![50], StepOrigin::Plain));
    let (plain_4089, origin_4089) = prepare_step(
        7,
        true,
        4089,
        4096,
        4089,
        &[50],
        Proposal::Empty,
        || unreachable!(),
    )?;
    assert_eq!((plain_4089, origin_4089), (vec![50], StepOrigin::Plain));
    Ok(())
}

fn test_ple_cfg() -> crate::engine::qwen4_ple::PleConfig {
    crate::engine::qwen4_ple::PleConfig {
        vocab_size: VOCAB as u64,
        ngram_size: 3,
        heads_per_ngram: 8,
        ngram_vocab_size_base: 1024,
        vocab_divisor: 128,
        seed: 42,
        eos_token_id: 99_999,
        ple_embed_dim: 2048,
        conv_kernel_size: 4,
        split_ngram_parts: 1,
        ple_layer_ids: vec![1],
    }
}

#[derive(Debug)]
struct SimResult {
    generated: Vec<i32>,
    launches: u64,
    drafted: u64,
    draft_accepted: u64,
    context_only_decode_steps: u64,
    full_drafter_decode_steps: u64,
    lookup_stats: Option<lookup::Stats>,
    final_pos: usize,
    final_odd: bool,
    stopped_by_eos: bool,
    stopped_by_cancel: bool,
    previews: Vec<Vec<i32>>,
}

/// Production-like harness mirroring `Resident::generate` (prefill padding,
/// `Lane` parity/PLE state, drafter ring KV coverage, `blk_scores` freshness,
/// greedy & sampled `Reply::verify`, `SequenceBudget`, `eos`, `preview`
/// protocol checks, and overlapped `while_delivering` lookahead + cancel).
#[allow(clippy::too_many_arguments)]
fn simulate_generate(
    prompt: &[i32],
    oracle_greedy: &[i32],
    oracle_sampled: Option<&[i32]>,
    k: usize,
    adaptive: bool,
    enable_lookup: bool,
    max_new: u64,
    eos_id: Option<i32>,
    overlap_deliver: bool,
    cancel_after_emits: Option<usize>,
    cancel_during_overlap_step: Option<u64>,
    mut drafter_propose: impl FnMut(usize, i32) -> Vec<i32>,
    mut drafter_choose: impl FnMut(usize, usize) -> usize,
) -> Result<SimResult> {
    let sampled = oracle_sampled.is_some();
    let ple_cfg = test_ple_cfg();
    let mut lane = Lane::with_limit(&ple_cfg, KV_CHUNK as usize);
    let mut budget = SequenceBudget::admit(prompt.len() as u64, Some(max_new), KV_CHUNK)
        .map_err(|e| format!("budget: {e:?}"))?;
    let mut lookup = (enable_lookup && k > 0).then(|| lookup::SuffixLookup::new(sampled));
    let mut pending_proposal = Proposal::Empty;
    let mut generated = Vec::new();
    let mut previews = Vec::new();
    let mut launches = 0u64;
    let mut total_drafted = 0u64;
    let mut total_accepted = 0u64;
    let mut context_only_decode_steps = 0u64;
    let mut full_drafter_decode_steps = 0u64;
    let mut stopped_by_eos = false;
    let mut stopped_by_cancel = false;

    // Track exact drafter context KV cache coverage and blk_scores freshness.
    // Every committed position 0..lane.pos MUST have been written with its exact
    // committed token, and blk_scores is fresh ONLY after Mode::Full!
    let mut draft_kv_ring: Vec<Option<i32>> = vec![None; KV_CHUNK as usize];
    let mut blk_scores_fresh: Option<usize> = None;

    let is_eos = |id: i32| eos_id == Some(id);

    // Simulated target step: row i predicts token for sequence position `pos + i`,
    // matching oracle_greedy[out_idx] when the input prefix matches committed history.
    let mut committed_stream: Vec<i32> = Vec::new();
    let target_step = |lane: &Lane, input: &[i32], committed: &[i32]| -> Result<Reply> {
        assert!(lane.pos + input.len() <= KV_CHUNK as usize);
        assert!(lane.slot < lane.prev);
        let want_ple: Vec<i64> = match lane.pos {
            0 => vec![ple_cfg.eos_token_id, ple_cfg.eos_token_id],
            1 => vec![ple_cfg.eos_token_id, i64::from(committed[0])],
            p => vec![i64::from(committed[p - 2]), i64::from(committed[p - 1])],
        };
        assert_eq!(
            lane.ctx.tokens(),
            want_ple.as_slice(),
            "PLE context drift at logical cursor {}",
            lane.pos
        );
        let mut tokens = Vec::with_capacity(input.len());
        let mut prefix_ok = true;
        for (row, &inp) in input.iter().enumerate() {
            let seq_pos = lane.pos + row;
            if seq_pos < prompt.len() {
                // During prefill, row predicts next prompt token or oracle_greedy[0] on last prompt row.
                if seq_pos + 1 == prompt.len() {
                    tokens.push(oracle_greedy[0]);
                } else {
                    tokens.push(prompt[(seq_pos + 1).min(prompt.len() - 1)]);
                }
            } else {
                let gen_idx = seq_pos - prompt.len();
                if row == 0 {
                    assert_eq!(Some(&inp), committed.last());
                } else if prefix_ok {
                    let expected_inp = if let Some(s) = oracle_sampled {
                        s.get(gen_idx).copied()
                    } else {
                        oracle_greedy.get(gen_idx).copied()
                    };
                    if expected_inp != Some(inp) {
                        prefix_ok = false;
                    }
                }
                let out_idx = gen_idx + 1;
                let pred = if prefix_ok && out_idx < oracle_greedy.len() {
                    oracle_greedy[out_idx]
                } else {
                    // Divergent speculative row produces arbitrary valid token.
                    ((inp + 17) % 1000).abs()
                };
                tokens.push(pred);
            }
        }
        let count = 1 + tokens
            .iter()
            .zip(&input[1..])
            .take_while(|(a, b)| a == b)
            .count();
        Ok(Reply {
            tokens,
            count,
            repicked: false,
            running: crate::engine::direct_vit::room::Room::default().step(),
        })
    };

    let mut run_drafter = |lane: &Lane,
                           input: &[i32],
                           r: &Reply,
                           n: usize,
                           prime: bool,
                           context_only: bool,
                           draft_kv_ring: &mut [Option<i32>],
                           blk_scores_fresh: &mut Option<usize>|
     -> Result<Vec<i32>> {
        let t = r.tokens.len();
        assert!(matches!(t, 2 | 4 | 8 | 32 | 64));
        assert!(n > 0 && n <= t && lane.pos + t <= KV_CHUNK as usize);
        assert!(prime || r.count == n);
        // Mode::Context and Mode::Full write the exact same rows to the 5 ring KV caches.
        for (i, &tok) in input.iter().enumerate() {
            draft_kv_ring[lane.pos + i] = Some(tok);
        }
        if context_only {
            *blk_scores_fresh = None;
            if !prime {
                context_only_decode_steps += 1;
            }
            return Ok(Vec::new());
        }
        // Before running Mode::Full block pass, every committed position 0..(lane.pos + n)
        // MUST be populated in the drafter KV ring!
        for (p, slot) in draft_kv_ring[..lane.pos + n].iter().enumerate() {
            assert!(
                slot.is_some(),
                "drafter KV gap at position {p} before Mode::Full at {}",
                lane.pos + n
            );
        }
        *blk_scores_fresh = Some(t);
        if !prime {
            full_drafter_decode_steps += 1;
        }
        let anchor = r.tokens[n - 1];
        let next = drafter_propose(lane.pos + n, anchor);
        assert_eq!(next.len(), 8);
        assert_eq!(next[0], anchor);
        Ok(next)
    };

    // ---- Prefill ----
    while lane.pos < prompt.len() {
        let (input, n) = prompt_block(prompt, lane.pos, lane.limit, &[32, 64], lane.settled(), None, lane.edge)?;
        let last = lane.pos + n == prompt.len();
        let mut r = target_step(&lane, &input, &committed_stream)?;
        let committed = lane.pos + n;
        committed_stream.extend_from_slice(&input[..n]);
        if let Some(lu) = &mut lookup {
            lu.push_committed(&input[..n])?;
        }
        let anchor = if last && !budget.is_exhausted() {
            if let Some(s) = oracle_sampled {
                s[0]
            } else {
                r.tokens[n - 1]
            }
        } else {
            r.tokens[n - 1]
        };
        r.replace(n - 1, anchor);
        if last && !budget.is_exhausted() {
            committed_stream.push(anchor);
            if let Some(lu) = &mut lookup {
                lu.push_committed(&[anchor])?;
            }
        }
        if k > 0
            && (!last || (budget.remaining() > 1 && !is_eos(anchor) && width_for_ctx(k, committed, lane.limit) > 1))
        {
            if !last {
                let _ = run_drafter(
                    &lane,
                    &input,
                    &r,
                    n,
                    true,
                    true,
                    &mut draft_kv_ring,
                    &mut blk_scores_fresh,
                )?;
            } else if let Some(hit) = lookup
                .as_mut()
                .map(|lu| {
                    lu.propose_block(
                        anchor,
                        committed,
                        k,
                        adaptive,
                        budget.remaining() - 1,
                        is_eos,
                    )
                })
                .transpose()?
                .flatten()
            {
                let _ = run_drafter(
                    &lane,
                    &input,
                    &r,
                    n,
                    true,
                    true,
                    &mut draft_kv_ring,
                    &mut blk_scores_fresh,
                )?;
                pending_proposal = Proposal::Lookup(hit);
            } else {
                let drafted = run_drafter(
                    &lane,
                    &input,
                    &r,
                    n,
                    true,
                    false,
                    &mut draft_kv_ring,
                    &mut blk_scores_fresh,
                )?;
                pending_proposal = Proposal::Drafter(drafted);
            }
        }
        lane.advance(&input, n)?;
        if last && !budget.is_exhausted() {
            generated.push(anchor);
            stopped_by_eos = is_eos(anchor);
            budget.record_emitted(1);
        }
    }

    // Verify worker/dspine.rs preview contract: pin == u64::MAX when adaptive,
    // else pin == k as u64; drafted must be in {1, 3, 7} and start at anchor.
    let validate_preview = |inputs: &[i32], generated: &[i32]| {
        let drafted = (inputs.len() - 1) as u64;
        assert!(matches!(drafted, 1 | 3 | 7));
        if !adaptive {
            assert_eq!(drafted, k as u64);
        }
        assert_eq!(inputs.first(), generated.last());
        assert!(inputs.iter().all(|&id| (0..VOCAB as i32).contains(&id)));
    };

    // ---- Decode ----
    let mut next = Vec::new();
    let mut active_origin = StepOrigin::Plain;
    let mut ready: Option<Reply> = None;
    while !budget.is_exhausted() && !stopped_by_eos && !stopped_by_cancel {
        if cancel_after_emits.is_some_and(|c| generated.len() >= c) {
            stopped_by_cancel = true;
            break;
        }
        let mut r = match ready.take() {
            Some(verified) => verified,
            None => {
                let (inputs, origin) = prepare_step(
                    k,
                    adaptive,
                    lane.pos,
                    lane.limit,
                    prompt.len(),
                    &generated,
                    std::mem::replace(&mut pending_proposal, Proposal::Empty),
                    || {
                        assert_eq!(
                            blk_scores_fresh,
                            Some(lane.prev),
                            "choose() called with stale blk_scores!"
                        );
                        Ok(drafter_choose(lane.prev, budget.remaining() as usize))
                    },
                )?;
                next = inputs;
                active_origin = origin;
                if next.len() > 1 {
                    validate_preview(&next, &generated);
                    previews.push(next.clone());
                }
                target_step(&lane, &next, &committed_stream)?
            }
        };
        let block = next.as_slice();
        let t = block.len();
        let n = r.verify(block, |row, predicted| {
            if cancel_after_emits.is_some_and(|c| generated.len() >= c) {
                stopped_by_cancel = true;
                return Ok(None);
            }
            let out_idx = generated.len();
            let id = if let Some(s) = oracle_sampled {
                s[out_idx]
            } else {
                assert_eq!(predicted, oracle_greedy[out_idx]);
                predicted
            };
            generated.push(id);
            budget.record_emitted(1);
            stopped_by_eos = is_eos(id);
            let _ = row;
            Ok(Some((id, stopped_by_eos || budget.is_exhausted())))
        })?;
        if n == 0 {
            break;
        }
        launches += 1;
        total_drafted += (t - 1) as u64;
        total_accepted += (n - 1) as u64;
        let last = stopped_by_cancel || stopped_by_eos || budget.is_exhausted();
        let ids = &generated[generated.len() - n..];
        committed_stream.extend_from_slice(ids);
        if let Some(lu) = &mut lookup {
            lu.observe_step(active_origin, t, n, last)?;
            lu.push_committed(ids)?;
        }
        // Verify every committed prompt+generated position in drafter ring KV matches committed_stream!
        for (p, &want) in committed_stream[..lane.pos].iter().enumerate() {
            if k > 0 {
                assert_eq!(draft_kv_ring[p], Some(want), "KV mismatch at pos {p}");
            }
        }
        if overlap_deliver && !last {
            let next_pos = lane.pos + n;
            let proposal = if width_for_ctx(k, next_pos, lane.limit) > 1 {
                let anchor = *generated.last().unwrap();
                if let Some(hit) = lookup
                    .as_mut()
                    .map(|lu| {
                        lu.propose_block(anchor, next_pos, k, adaptive, budget.remaining(), is_eos)
                    })
                    .transpose()?
                    .flatten()
                {
                    let _ = run_drafter(
                        &lane,
                        block,
                        &r,
                        n,
                        false,
                        true,
                        &mut draft_kv_ring,
                        &mut blk_scores_fresh,
                    )?;
                    Proposal::Lookup(hit)
                } else {
                    let drafted = run_drafter(
                        &lane,
                        block,
                        &r,
                        n,
                        false,
                        false,
                        &mut draft_kv_ring,
                        &mut blk_scores_fresh,
                    )?;
                    Proposal::Drafter(drafted)
                }
            } else {
                Proposal::Empty
            };
            lane.advance(block, n)?;
            let (inputs, origin) = prepare_step(
                k,
                adaptive,
                lane.pos,
                lane.limit,
                prompt.len(),
                &generated,
                proposal,
                || {
                    assert_eq!(
                        blk_scores_fresh,
                        Some(lane.prev),
                        "choose() called with stale blk_scores in overlap!"
                    );
                    Ok(drafter_choose(lane.prev, budget.remaining() as usize))
                },
            )?;
            if cancel_during_overlap_step == Some(launches) {
                stopped_by_cancel = true;
                break;
            }
            if inputs.len() > 1 {
                validate_preview(&inputs, &generated);
                previews.push(inputs.clone());
            }
            let verified = target_step(&lane, &inputs, &committed_stream)?;
            next = inputs;
            active_origin = origin;
            ready = Some(verified);
        } else {
            if last || stopped_by_cancel {
                break;
            }
            let next_pos = lane.pos + n;
            pending_proposal = if width_for_ctx(k, next_pos, lane.limit) > 1 {
                let anchor = *generated.last().unwrap();
                if let Some(hit) = lookup
                    .as_mut()
                    .map(|lu| {
                        lu.propose_block(anchor, next_pos, k, adaptive, budget.remaining(), is_eos)
                    })
                    .transpose()?
                    .flatten()
                {
                    let _ = run_drafter(
                        &lane,
                        block,
                        &r,
                        n,
                        false,
                        true,
                        &mut draft_kv_ring,
                        &mut blk_scores_fresh,
                    )?;
                    Proposal::Lookup(hit)
                } else {
                    let drafted = run_drafter(
                        &lane,
                        block,
                        &r,
                        n,
                        false,
                        false,
                        &mut draft_kv_ring,
                        &mut blk_scores_fresh,
                    )?;
                    Proposal::Drafter(drafted)
                }
            } else {
                Proposal::Empty
            };
            lane.advance(block, n)?;
        }
    }
    assert_eq!(
        generated.len().saturating_sub(1) as u64,
        launches + total_accepted
    );
    Ok(SimResult {
        generated,
        launches,
        drafted: total_drafted,
        draft_accepted: total_accepted,
        context_only_decode_steps,
        full_drafter_decode_steps,
        lookup_stats: lookup.map(|lu| lu.stats()),
        final_pos: lane.pos,
        final_odd: lane.odd,
        stopped_by_eos,
        stopped_by_cancel,
        previews,
    })
}

#[test]
fn exact_copy_code_edit_and_repetition_are_token_identical_to_k0_greedy_and_sampled() -> Result<()>
{
    // Weak drafter that only predicts 1..2 tokens right (simulating hard verbatim IDs),
    // so lookup must do real heavy lifting while DFlash2 handles non-copy transitions.
    let weak_drafter = |_pos: usize, anchor: i32| vec![anchor, 1, 2, 3, 4, 5, 6, 7];
    let choose_t4 = |_prev: usize, rem: usize| if rem <= 2 { 2 } else { 4 };

    // 1. Exact verbatim copy (prompt = 0..120, reply copies 10..90).
    let prompt_copy: Vec<i32> = (1000..1120).collect();
    let reply_copy: Vec<i32> = (1010..1090).collect();
    // Sampled reply differs on two random positions to exercise repicked=true!
    let mut reply_copy_sampled = reply_copy.clone();
    reply_copy_sampled[25] = 55_555;
    reply_copy_sampled[60] = 66_666;

    for (sampled, overlap) in [(false, false), (true, false), (true, true)] {
        let samp = sampled.then_some(reply_copy_sampled.as_slice());
        let k0 = simulate_generate(
            &prompt_copy,
            &reply_copy,
            samp,
            0,
            false,
            false,
            80,
            None,
            false,
            None,
            None,
            weak_drafter,
            choose_t4,
        )?;
        for (k, adaptive) in [(7, true), (7, false), (3, false), (1, false)] {
            let dflash = simulate_generate(
                &prompt_copy,
                &reply_copy,
                samp,
                k,
                adaptive,
                false,
                80,
                None,
                overlap,
                None,
                None,
                weak_drafter,
                choose_t4,
            )?;
            let with_lu = simulate_generate(
                &prompt_copy,
                &reply_copy,
                samp,
                k,
                adaptive,
                true,
                80,
                None,
                overlap,
                None,
                None,
                weak_drafter,
                choose_t4,
            )?;
            assert_eq!(with_lu.generated, k0.generated);
            assert_eq!(with_lu.generated, dflash.generated);
            assert!(
                with_lu.context_only_decode_steps > 0,
                "expected Mode::Context skips on copy (k={k}, adaptive={adaptive}, sampled={sampled})"
            );
            assert!(
                with_lu.launches < dflash.launches,
                "expected fewer launches with lookup: {} vs {} (k={k}, adaptive={adaptive})",
                with_lu.launches,
                dflash.launches
            );
            assert!(
                with_lu.draft_accepted > dflash.draft_accepted,
                "expected more accepted drafts with lookup: {} vs {}",
                with_lu.draft_accepted,
                dflash.draft_accepted
            );
            assert!(!with_lu.previews.is_empty());
        }
    }

    // 2. Code edit: copy 120 tokens with a 2-token rename every 24 tokens.
    let prompt_code: Vec<i32> = (2000..2160).collect();
    let mut reply_code = Vec::new();
    for chunk in 0..5 {
        let base = 2010 + chunk * 24;
        reply_code.extend(base..base + 22);
        reply_code.extend([88_000 + chunk, 88_100 + chunk]); // renamed tokens
    }
    let k0_code = simulate_generate(
        &prompt_code,
        &reply_code,
        None,
        0,
        false,
        false,
        120,
        None,
        false,
        None,
        None,
        weak_drafter,
        choose_t4,
    )?;
    let lu_code = simulate_generate(
        &prompt_code,
        &reply_code,
        None,
        7,
        true,
        true,
        120,
        None,
        true,
        None,
        None,
        weak_drafter,
        choose_t4,
    )?;
    assert_eq!(lu_code.generated, k0_code.generated);
    // Must exercise BOTH Mode::Context (copied spans) AND Mode::Full (across edits).
    assert!(lu_code.context_only_decode_steps >= 8);
    assert!(lu_code.full_drafter_decode_steps >= 5);

    // 3. Periodic repetition: 4-token motif repeated 20 times.
    let prompt_rep = vec![500, 501, 502, 503, 504, 505];
    let mut reply_rep = Vec::new();
    for _ in 0..20 {
        reply_rep.extend([71, 72, 73, 74]);
    }
    let k0_rep = simulate_generate(
        &prompt_rep,
        &reply_rep,
        None,
        0,
        false,
        false,
        80,
        None,
        false,
        None,
        None,
        weak_drafter,
        choose_t4,
    )?;
    let lu_rep = simulate_generate(
        &prompt_rep,
        &reply_rep,
        None,
        7,
        true,
        true,
        80,
        None,
        false,
        None,
        None,
        weak_drafter,
        choose_t4,
    )?;
    assert_eq!(lu_rep.generated, k0_rep.generated);
    // 9 initial steps (reach period 4 + match 6 = 10 tokens) + 1 Cold T=4 + 8 Warm T=8 + 1 budget-clipped T=2 = 19 launches.
    assert_eq!(lu_rep.launches, 19);
    assert_eq!(lu_rep.context_only_decode_steps, 10);
    Ok(())
}

#[test]
fn non_copy_paths_stay_untouched_and_uncommitted_drafts_never_pollute_history() -> Result<()> {
    // Non-copy unique prose with one incidental 5-gram repeat.
    let prompt: Vec<i32> = (100..150).collect();
    let mut reply: Vec<i32> = (3000..3080).collect();
    reply[20..25].copy_from_slice(&[110, 111, 112, 113, 114]); // 5-gram only
                                                               // Drafter injects a 7-token speculative signature [77001..77007] at step 1
                                                               // that the target REJECTS! Later, reply[40..47] emits 77001..77007.
                                                               // If uncommitted drafts ever leaked into lookup history, lookup would match
                                                               // at reply[40..46] and fire!
    reply[40..47].copy_from_slice(&[77001, 77002, 77003, 77004, 77005, 77006, 77007]);

    let poisoned_drafter = |pos: usize, anchor: i32| {
        if pos == prompt.len() + 1 {
            vec![anchor, 77001, 77002, 77003, 77004, 77005, 77006, 77007]
        } else {
            vec![anchor, 901, 902, 903, 904, 905, 906, 907]
        }
    };
    let choose_t4 = |_prev: usize, rem: usize| if rem <= 2 { 2 } else { 4 };

    let baseline = simulate_generate(
        &prompt,
        &reply,
        None,
        7,
        true,
        false,
        80,
        None,
        false,
        None,
        None,
        poisoned_drafter,
        choose_t4,
    )?;
    let with_lu = simulate_generate(
        &prompt,
        &reply,
        None,
        7,
        true,
        true,
        80,
        None,
        false,
        None,
        None,
        poisoned_drafter,
        choose_t4,
    )?;
    assert_eq!(with_lu.generated, baseline.generated);
    assert_eq!(with_lu.launches, baseline.launches);
    assert_eq!(with_lu.drafted, baseline.drafted);
    assert_eq!(with_lu.draft_accepted, baseline.draft_accepted);
    assert_eq!(with_lu.final_odd, baseline.final_odd);
    assert_eq!(with_lu.final_pos, baseline.final_pos);
    assert_eq!(with_lu.context_only_decode_steps, 0);
    assert_eq!(with_lu.lookup_stats.unwrap().proposed_steps, 0);
    Ok(())
}

#[test]
fn adversarial_boundaries_ragged_padding_4096_eos_prefill_hit_and_cancel() -> Result<()> {
    let weak_drafter = |_pos: usize, anchor: i32| vec![anchor, 1, 2, 3, 4, 5, 6, 7];
    let choose_t4 = |_prev: usize, rem: usize| if rem <= 2 { 2 } else { 4 };

    // 1. Ragged prompt of length 5 (padded to 8 with 3 extra copies of token 555):
    //    padded copies must NEVER enter lookup history!
    let ragged_prompt = vec![551, 552, 553, 554, 555];
    // Reply starts with 555, 555, 555 (would be 7 copies of 555 if padding leaked!).
    let ragged_reply = vec![555, 555, 555, 9001, 9002, 9003];
    let r = simulate_generate(
        &ragged_prompt,
        &ragged_reply,
        None,
        7,
        true,
        true,
        6,
        None,
        false,
        None,
        None,
        weak_drafter,
        choose_t4,
    )?;
    assert_eq!(r.generated, ragged_reply);
    assert_eq!(
        r.lookup_stats.unwrap().proposed_steps,
        0,
        "padded prompt tail must never pollute lookup history"
    );

    // 2. Lookup hitting on the VERY LAST prompt tile (prompt ends with repeated 8-gram
    //    and anchor continues it), plus EOS inside matched continuation!
    let mut p_hit: Vec<i32> = (4000..4020).collect();
    p_hit.extend(4000..4008); // prompt ends with 8-gram matching 4000..4008
    let eos_tok = 4011; // cont(2) after anchor=4008 is 4011 -> stops cleanly at EOS!
    let reply_eos = vec![4008, 4009, 4010, 4011, 4012, 4013];
    let k0_eos = simulate_generate(
        &p_hit,
        &reply_eos,
        None,
        0,
        false,
        false,
        10,
        Some(eos_tok),
        false,
        None,
        None,
        weak_drafter,
        choose_t4,
    )?;
    let lu_eos = simulate_generate(
        &p_hit,
        &reply_eos,
        None,
        7,
        true,
        true,
        10,
        Some(eos_tok),
        false,
        None,
        None,
        weak_drafter,
        choose_t4,
    )?;
    assert_eq!(lu_eos.generated, vec![4008, 4009, 4010, 4011]);
    assert_eq!(lu_eos.generated, k0_eos.generated);
    assert!(lu_eos.stopped_by_eos);
    // Decode step 1 fired directly from last prompt tile lookup, clipped to T=4 by EOS!
    assert_eq!(lu_eos.launches, 1);
    assert_eq!(lu_eos.previews[0].len(), 4);

    // 3. Near-4096 ceiling transition (prompt len 3960, max_new 8 => pos 3960..3968)
    //    and direct max-ctx boundary check via SequenceBudget on 3960 + 8 = 3968.
    let long_prompt: Vec<i32> = (0..3960).map(|i| (i % 64) as i32).collect();
    let long_reply: Vec<i32> = (3960..3968).map(|i| (i % 64) as i32).collect();
    let k0_long = simulate_generate(
        &long_prompt,
        &long_reply,
        None,
        0,
        false,
        false,
        8,
        None,
        false,
        None,
        None,
        weak_drafter,
        choose_t4,
    )?;
    let lu_long = simulate_generate(
        &long_prompt,
        &long_reply,
        None,
        7,
        true,
        true,
        8,
        None,
        true,
        None,
        None,
        weak_drafter,
        choose_t4,
    )?;
    assert_eq!(lu_long.generated, k0_long.generated);
    assert_eq!(lu_long.launches, 1); // 1 anchor + 7 drafts verified in 1 launch!

    // 4. Mid-verify cancellation and overlapped while_delivering cancellation.
    let prompt_c: Vec<i32> = (1000..1080).collect();
    let reply_c: Vec<i32> = (1000..1060).collect();
    let canc_mid = simulate_generate(
        &prompt_c,
        &reply_c,
        None,
        7,
        true,
        true,
        60,
        None,
        false,
        Some(12),
        None,
        weak_drafter,
        choose_t4,
    )?;
    assert!(canc_mid.stopped_by_cancel);
    assert_eq!(canc_mid.generated, reply_c[..12]);

    let canc_ov = simulate_generate(
        &prompt_c,
        &reply_c,
        None,
        7,
        true,
        true,
        60,
        None,
        true,
        None,
        Some(2),
        weak_drafter,
        choose_t4,
    )?;
    assert!(canc_ov.stopped_by_cancel);
    assert_eq!(canc_ov.generated, reply_c[..canc_ov.generated.len()]);
    Ok(())
}

#[test]
fn lookup_uses_the_loaded_lane_through_its_last_complete_block() -> Result<()> {
    for limit in [4096, 8192, 32768, 131072, 262144, 1_048_576] {
        let prompt: Vec<i32> = (0..limit - 8).map(|i| (i % 31) as i32).collect();
        let mut index = SuffixLookup::from_prompt(false, limit, 5, &prompt, &[], &[])?;
        for pos in limit - 8..limit {
            let anchor = (pos % 31) as i32;
            index.push_committed(&[anchor])?;
            for k in [1, 3, 7] {
                let hit = index.propose_block(anchor, pos, k, false, 8, |_| false)?;
                let width = if pos + k < limit { k + 1 } else { 1 };
                assert_eq!(hit.as_ref().map_or(1, |h| h.tokens.len()), width);
                let proposal = hit.map_or(Proposal::Empty, Proposal::Lookup);
                let (block, _) = prepare_step(k, false, pos, limit, pos, &[anchor], proposal, || unreachable!())?;
                assert_eq!(block.len(), width);
                for (i, &token) in block.iter().enumerate() {
                    assert_eq!(token, ((pos + i) % 31) as i32);
                }
            }
        }
        assert!(prepare_step(0, false, limit, limit, limit, &[1], Proposal::Empty, || unreachable!()).is_err());
        assert!(prepare_step(7, true, usize::MAX, limit, 0, &[1], Proposal::Empty, || unreachable!()).is_err());
    }
    Ok(())
}

#[test]
fn auxiliary_code_and_pictures_preserve_the_live_cursor() -> Result<()> {
    use crate::engine::shared::prefix_cache::ImageId;

    let corpus: Vec<_> = (1..=20).collect();
    let prompt = &corpus[..8];
    let mut lookup = SuffixLookup::from_prompt(true, 16, 5, prompt, &[], &corpus)?;
    let hit = lookup.propose_block(8, 7, 7, true, 8, |_| false)?.unwrap();
    // A cold sampled match of eight tokens takes T4. T8 needs nine.
    assert_eq!(hit.tokens, &corpus[7..11]);
    let mut strict = SuffixLookup::from_prompt(true, 16, 9, prompt, &[], &corpus)?;
    assert!(strict.propose_block(8, 7, 7, true, 8, |_| false)?.is_none());
    let mut short = SuffixLookup::from_prompt(false, 16, 5, prompt, &[], &corpus[..11])?;
    assert!(short.propose_block(8, 7, 7, true, 8, |_| false)?.is_none());
    let image = ImageId { start: 10, len: 2, rows: 1, cols: 2, pixels: [7, 7] };
    let text = [corpus.as_slice(), prompt].concat();
    let mut masked = SuffixLookup::from_prompt(false, 64, 5, &text, &[image], &[])?;
    assert!(masked.propose_block(8, 27, 7, true, 8, |_| false)?.is_none());
    let mut beside = SuffixLookup::from_prompt(false, 64, 5, &text, &[ImageId { start: 16, ..image }], &[])?;
    assert_eq!(beside.propose_block(8, 27, 7, true, 8, |_| false)?.unwrap().tokens, &corpus[7..15]);
    assert!(SuffixLookup::from_prompt(false, 64, 5, prompt, &[image], &[]).is_err());
    assert!(SuffixLookup::from_prompt(false, 7, 5, prompt, &[], &[]).is_err());
    Ok(())
}
