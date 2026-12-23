use super::*;

#[test]
fn prefill_commit_env_parser_is_fail_closed_and_default_off() {
    assert!(!parse_prefill_commit(None).unwrap());
    assert!(!parse_prefill_commit(Some("0")).unwrap());
    assert!(!parse_prefill_commit(Some(" 0\n")).unwrap());
    assert!(parse_prefill_commit(Some("1")).unwrap());
    assert!(parse_prefill_commit(Some(" 1 ")).unwrap());
    for bad in ["", "true", "false", "yes", "no", "2", "-1", "01", "on"] {
        assert!(parse_prefill_commit(Some(bad)).is_err(), "accepted {bad:?}");
    }
}

#[test]
fn rp_control_encoding_and_fail_safe_decoding() {
    for &rows in &WIDTHS {
        let r = rows as usize;
        for first in [0usize, 1, 7, 32, 64, 4095, 4096, RP_FIRST_MASK as usize] {
            for capable in [false, true] {
                let plain = encode_rp_control(first, 0, r, capable).unwrap();
                assert_eq!(plain, first as i32);
                assert_eq!(decode_rp_control(plain, r), (first as i32, 0));
            }
        }
        if matches!(rows, 32 | 64) {
            for commit_n in [1usize, 2, 17, 31, 32, r - 1, r] {
                for first in [0usize, 32, 64, 109, 4032, RP_FIRST_MASK as usize] {
                    let word = encode_rp_control(first, commit_n, r, true).unwrap();
                    assert!(word > 0, "packed word must keep sign bit 0");
                    assert_eq!(decode_rp_control(word, r), (first as i32, commit_n));
                }
                // Non-capable mode must refuse commit_n > 0 even on T32/T64.
                assert!(encode_rp_control(0, commit_n, r, false).is_err());
            }
            assert!(encode_rp_control(0, r + 1, r, true).is_err());
            assert!(encode_rp_control(0, 65, r, true).is_err());
        } else {
            // T1/T2/T4/T8 must never encode commit_n > 0 (unmodified gdn_f32r_gaudi2.o).
            for commit_n in 1..=r {
                assert!(encode_rp_control(0, commit_n, r, true).is_err());
                assert!(encode_rp_control(0, commit_n, r, false).is_err());
            }
        }
        // Cursor overflow past 24 bits is rejected.
        assert!(encode_rp_control(RP_FIRST_MASK as usize + 1, 0, r, true).is_err());
        assert!(encode_rp_control(RP_FIRST_MASK as usize + 1, 1, 64, true).is_err());
    }

    // Fail-safe kernel decode: negative words and out-of-range commit_n fall back to classic mode.
    for bad in [
        -1i32,
        -64,
        i32::MIN,
        0x8100_0000u32 as i32,
        0xFFFF_FFFFu32 as i32,
    ] {
        assert_eq!(decode_rp_control(bad, 64), (bad, 0));
        assert_eq!(decode_rp_control(bad, 32), (bad, 0));
    }
    // commit_n = 33 on T=32, commit_n = 65 or 127 on T=64 fail safe to commit_n = 0.
    assert_eq!(decode_rp_control(((33u32 << 24) | 64) as i32, 32), (64, 0));
    assert_eq!(
        decode_rp_control(((65u32 << 24) | 128) as i32, 64),
        (128, 0)
    );
    assert_eq!(decode_rp_control(((127u32 << 24) | 9) as i32, 64), (9, 0));
}

#[test]
fn prefill_commit_contracts_only_swap_gdn_on_t32_and_t64_preserving_all_pins() {
    let plans = plans();
    for plan in &plans {
        let b = bind(plan);
        let rows = plan.rows;
        for node in plan.graph.node_io_views() {
            let Some(classic) = contract_with_mode(node.guid, rows, false) else {
                continue;
            };
            let fast = contract_with_mode(node.guid, rows, true).unwrap();
            assert_eq!(fast.spec.operands, classic.spec.operands, "{}", node.name);
            assert_eq!(fast.scalars, classic.scalars, "{}", node.name);
            assert_eq!(fast.space, classic.space, "{}", node.name);
            if node.guid == "gaudium_gdn_f32r" && matches!(rows, 32 | 64) {
                assert_eq!(classic.file, "gdn_f32r_gaudi2.o");
                assert_eq!(fast.file, GDN_F32RC_FILE);
                // The block form: the same operands, two half-head points a head, whole blocks.
                let block = contract_as(node.guid, rows, true, true).unwrap();
                assert!(is_commit_build(block.file) && is_commit_build(fast.file) && !is_commit_build(classic.file));
                assert_eq!((block.file, block.scalars), (GDN_F32BC_FILE, classic.scalars));
                assert_eq!(block.spec.operands, classic.spec.operands);
                assert_eq!(block.space.grid, [64, 1, 1, 1, 1]);
                assert!(rows.is_multiple_of(4) && contract_as(node.guid, rows, false, true).is_none());
                // Validate fast contract on real graph spans at both parities.
                for parity in [false, true] {
                    let args: Vec<_> = node
                        .inputs
                        .iter()
                        .chain(&node.outputs)
                        .map(|t| {
                            let sp = b.tensor(t.name, parity).unwrap();
                            let dims: Vec<_> =
                                t.dims.iter().map(|&d| u32::try_from(d).unwrap()).collect();
                            Tensor::dense(sp, &dims).unwrap()
                        })
                        .collect();
                    for form in [&fast, &block] {
                        (form.spec.validate)(&args, form.scalars, &form.space)
                            .unwrap_or_else(|e| panic!("{} T{rows}: {e}", node.name));
                    }
                }
            } else {
                assert_eq!(fast.file, classic.file, "{} T{rows}", node.name);
                assert_eq!(
                    fast.spec.text_sha384, classic.spec.text_sha384,
                    "{} T{rows}",
                    node.name
                );
            }
        }
    }
}

fn prompt_block_model(prompt: &[u64], pos: usize) -> (Vec<u64>, usize) {
    let left = prompt.len() - pos;
    let rows = prompt_width(left);
    let n = left.min(rows);
    let mut block = prompt[pos..pos + n].to_vec();
    block.resize(rows, block[n - 1]);
    (block, n)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PrefillFault {
    None,
    ForgetAdvanceRpFirst,
    AdvanceRpFirstOnUncommitted,
    CommitFullWidthOnPartial,
    StaleConvPleSlot,
    WrongParity,
}

impl Bench {
    fn width_index(&self, rows: usize) -> usize {
        self.steps
            .iter()
            .position(|s| s.rows as usize == rows)
            .unwrap()
    }

    /// Run a full prompt (via exact `prompt_block` decomposition) + randomized speculative
    /// T1/2/4/8 decode on the 40-layer graph-bound model with T32/T64 prefill commit enabled.
    /// Returns `Ok(total_prefill_replayed_rows)` if every accepted prompt and decode row matches
    /// the 1-token `Reference`, or `Err(first_mismatch_position)`.
    fn run_prefill_and_decode(
        &self,
        prompt_len: usize,
        decode_steps: usize,
        fault: PrefillFault,
        mut seed: u64,
    ) -> Result<(u64, u64), usize> {
        let max_total = (prompt_len + decode_steps * 8).min(4096);
        let ids: Vec<u64> = (0..max_total).map(|i| mix(i as u64, 31)).collect();
        let mut reference = Reference::new(&self.order);
        let mut m = Memory::new();
        // Zero-initialize initial state (slot 0 on parity false) just like `reset.run(s)`.
        let step0 = &self.steps[0];
        for (i, (stage, at)) in step0.nodes.iter().enumerate() {
            let zero_state = reference.state[i];
            let inputs = &at[0].0;
            match stage {
                Stage::Ple => {
                    m.insert((inputs[3].address(), 0), zero_state);
                }
                Stage::Prep => {
                    m.insert((inputs[2].address(), 0), zero_state);
                }
                Stage::Recurrence => {
                    m.insert((inputs[0].address(), 0), zero_state);
                }
                Stage::Gate | Stage::Attention => {}
            }
        }
        for &id in &ids {
            reference.token(id);
        }

        let prompt = &ids[..prompt_len];
        let mut pos = 0usize;
        let mut slot = 0usize;
        let mut parity = false;
        let mut rp_first = 0usize;
        let mut prefill_replays = 0u64;
        let mut first_decode_replay = u64::MAX;
        let mut prev_committed = false;

        // ---- Prefill via exact prompt_block widths ----
        while pos < prompt_len {
            let (block, n) = prompt_block_model(prompt, pos);
            let w = block.len();
            let commit_capable = prefill_commit_width(w as u64);
            let commit_n = if commit_capable {
                if fault == PrefillFault::CommitFullWidthOnPartial && n < w {
                    w
                } else {
                    n
                }
            } else {
                0
            };
            let cur0 = encode_rp_control(rp_first, commit_n, w, commit_capable).unwrap();
            let used_slot = if fault == PrefillFault::StaleConvPleSlot && pos > 0 {
                0
            } else {
                slot
            };
            let used_parity = if fault == PrefillFault::WrongParity && pos > 0 {
                !parity
            } else {
                parity
            };
            m.insert((self.cursor, 0), pos as u64);
            m.insert((self.slot, 0), used_slot as u64);
            m.insert((self.first, 0), (cur0 as u32) as u64);

            let step = &self.steps[self.width_index(w)];
            let (out, replayed, dr_writes) =
                step.launch_with_commit(used_parity, &mut m, &block, commit_capable);
            if fault == PrefillFault::None && prev_committed {
                assert_eq!(replayed, 0, "prompt_len={prompt_len} pos={pos} T{w}");
            }
            if commit_n > 0 {
                assert_eq!(dr_writes, 0);
            }
            prefill_replays += replayed;
            for t in 0..n {
                if out[t] != reference.out[pos + t] {
                    return Err(pos + t);
                }
            }
            pos += n;
            slot = n - 1;
            parity = !parity;
            prev_committed = commit_n > 0;
            if commit_n > 0 && fault != PrefillFault::ForgetAdvanceRpFirst {
                rp_first = pos;
            } else if commit_n == 0 && fault == PrefillFault::AdvanceRpFirstOnUncommitted {
                rp_first = pos;
            }
        }

        // ---- Speculative T1/2/4/8 decode ----
        let decode_widths = [0usize, 1, 2, 3]; // T=1, 2, 4, 8
        for dstep in 0..decode_steps {
            if pos >= max_total {
                break;
            }
            let max_w = (4096 - pos).min(max_total - pos);
            let mut wi = decode_widths[lcg(&mut seed) as usize % decode_widths.len()];
            while self.steps[wi].rows as usize > max_w {
                wi -= 1;
            }
            let step = &self.steps[wi];
            let w = step.rows as usize;
            let accepted = (lcg(&mut seed) as usize) % w; // 0 = full reject, w-1 = full accept
            let rows: Vec<u64> = (0..w)
                .map(|t| ids[pos + t] ^ u64::from(t > accepted))
                .collect();
            let cur0 = encode_rp_control(rp_first, 0, w, false).unwrap();
            m.insert((self.cursor, 0), pos as u64);
            m.insert((self.slot, 0), slot as u64);
            m.insert((self.first, 0), (cur0 as u32) as u64);

            let (out, replayed, dr_writes) = step.launch_with_commit(parity, &mut m, &rows, false);
            assert_eq!(dr_writes, w as u64);
            if dstep == 0 {
                first_decode_replay = replayed;
                if fault == PrefillFault::None && prev_committed {
                    assert_eq!(
                        replayed, 0,
                        "first decode replayed after committed T32/T64 panel (prompt_len={prompt_len})"
                    );
                }
            }
            for t in 0..=accepted {
                if out[t] != reference.out[pos + t] {
                    return Err(pos + t);
                }
            }
            pos += accepted + 1;
            slot = accepted;
            parity = !parity;
            prev_committed = false;
            if fault == PrefillFault::AdvanceRpFirstOnUncommitted {
                rp_first = pos;
            }
        }
        Ok((prefill_replays, first_decode_replay))
    }
}

#[test]
fn graph_bound_prefill_commit_matches_one_token_reference_across_all_prompt_shapes_and_handoffs() {
    let bench = Bench::new();
    // Cover all tile remainders and the last available context positions.
    let lengths: Vec<usize> = (1..=140)
        .chain([
            255, 256, 257, 512, 1025, 3967, 4031, 4032, 4033, 4064, 4065, 4094,
        ])
        .collect();
    for (idx, &len) in lengths.iter().enumerate() {
        let decode_steps = (4096 - len).min(12);
        let (prefill_replays, first_decode_replay) = bench
            .run_prefill_and_decode(len, decode_steps, PrefillFault::None, 100 + idx as u64)
            .unwrap_or_else(|pos| panic!("mismatch at pos {pos} for prompt_len={len}"));
        // Exact prefill replay count:
        // - Every T64/T32 panel commits directly, so the next panel (T64, T32, or T2/4/8) sees NR = 0.
        // - Only a tail with `len % 64 in 9..=16` runs two small panels (`T8` + `T2/4/8`), where
        //   the final small panel replays the 8 rows of the uncommitted `T8` tail (never T32/T64).
        let rem64 = len % 64;
        let expected_prefill_replays = if (9..=16).contains(&rem64) { 8 } else { 0 };
        assert_eq!(
            prefill_replays, expected_prefill_replays,
            "prompt_len={len} unexpected prefill GDN replay count"
        );
        // A committed final panel eliminates replay in the first decode.
        let ends_with_wide_panel =
            len >= 17 && (rem64 == 0 || (17..=32).contains(&rem64) || (41..=63).contains(&rem64));
        if ends_with_wide_panel && decode_steps > 0 {
            assert_eq!(
                first_decode_replay, 0,
                "prompt_len={len} expected 0 replay on first decode"
            );
        }
    }

    // Continuation from a plain T=1 prefix (odd and even prefix lengths) into T64/T32 commit + decode.
    let plan0 = RowsPlan::build(&spec_35b(), WIDTHS[0]).unwrap();
    let b0 = bind(&plan0);
    let stages0 = stages(&plan0);
    for prefix_len in [9usize, 10, 63, 64] {
        let total = prefix_len + 180;
        let ids: Vec<u64> = (0..total).map(|i| mix(i as u64, 97)).collect();
        let mut reference = Reference::new(&bench.order);
        let mut m = Memory::new();
        for &x in &ids[..prefix_len] {
            reference.token(x);
        }
        let plain_odd = (prefix_len - 1) % 2 == 1;
        for (i, (stage, node)) in stages0.iter().enumerate() {
            match stage {
                Stage::Attention => {
                    let cache = span(&b0, node, true, 1, false).address();
                    for (pos, &v) in reference.caches[i].iter().enumerate() {
                        m.insert((cache, pos as u64), v);
                    }
                }
                Stage::Ple => {
                    let name = node.inputs[3].name.strip_suffix("_in").unwrap();
                    let addr = b0
                        .plain(&format!("{name}_out"), plain_odd)
                        .unwrap()
                        .address();
                    m.insert((addr, 0), reference.state[i]);
                }
                Stage::Prep => {
                    let name = node.inputs[2].name.strip_suffix("_in").unwrap();
                    let addr = b0
                        .plain(&format!("{name}_out"), plain_odd)
                        .unwrap()
                        .address();
                    m.insert((addr, 0), reference.state[i]);
                }
                Stage::Recurrence => {
                    let name = node.inputs[0].name.strip_suffix("_in").unwrap();
                    let addr = b0
                        .plain(&format!("{name}_out"), plain_odd)
                        .unwrap()
                        .address();
                    m.insert((addr, 0), reference.state[i]);
                }
                Stage::Gate => {}
            }
        }
        for &x in &ids[prefix_len..] {
            reference.token(x);
        }
        // A partial prompt followed by speculation and a new prompt.
        let mut pos = prefix_len;
        let mut slot = 0usize;
        let mut parity = !plain_odd;
        let mut rp_first = prefix_len;
        let schedule = [
            (64usize, 64usize, true, 0u64),
            (64, 45, true, 0),
            (8, 3, false, 0),
            (4, 1, false, 3),
            // Multi-turn continuation: uncommitted decode (slot=0, cur != rp_first) -> T32 commit!
            (32, 32, true, 1),
            (8, 2, false, 0),
        ];
        for (w, n, commit_mode, want_replays) in schedule {
            let commit_capable = prefill_commit_width(w as u64);
            let commit_n = if commit_mode && commit_capable { n } else { 0 };
            let mut rows: Vec<u64> = (0..n).map(|t| ids[pos + t]).collect();
            for t in n..w {
                rows.push(if commit_mode {
                    rows[n - 1]
                } else {
                    ids[pos + t] ^ 1
                });
            }
            let cur0 = encode_rp_control(rp_first, commit_n, w, commit_capable).unwrap();
            m.insert((bench.cursor, 0), pos as u64);
            m.insert((bench.slot, 0), slot as u64);
            m.insert((bench.first, 0), (cur0 as u32) as u64);
            let (out, replayed, _) = bench.steps[bench.width_index(w)].launch_with_commit(
                parity,
                &mut m,
                &rows,
                commit_capable,
            );
            assert_eq!(replayed, want_replays, "prefix={prefix_len} pos={pos} T{w}");
            for t in 0..n {
                assert_eq!(
                    out[t],
                    reference.out[pos + t],
                    "prefix={prefix_len} pos={}",
                    pos + t
                );
            }
            pos += n;
            slot = n - 1;
            parity = !parity;
            if commit_n > 0 {
                rp_first = pos;
            }
        }
    }
}

#[test]
fn adversarial_prefill_commit_faults_are_detected() {
    let bench = Bench::new();
    for (len, fault) in [
        (128, PrefillFault::ForgetAdvanceRpFirst),
        (12, PrefillFault::AdvanceRpFirstOnUncommitted),
        (109, PrefillFault::CommitFullWidthOnPartial),
        (128, PrefillFault::StaleConvPleSlot),
        (128, PrefillFault::WrongParity),
    ] {
        assert!(
            bench.run_prefill_and_decode(len, 6, fault, 7).is_err(),
            "{fault:?}"
        );
    }
}
