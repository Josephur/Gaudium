//! Tests of the commit of a prompt tile's state.

use super::*;

#[test]
fn prefill_commit_env_parser_is_fail_closed_and_default_on() {
    assert!(parse_prefill_commit(None).unwrap());
    assert!(!parse_prefill_commit(Some("0")).unwrap());
    assert!(!parse_prefill_commit(Some(" 0\n")).unwrap());
    assert!(parse_prefill_commit(Some("1")).unwrap());
    assert!(parse_prefill_commit(Some(" 1 ")).unwrap());
    for bad in ["", "true", "false", "yes", "no", "2", "-1", "01", "on"] {
        assert!(parse_prefill_commit(Some(bad)).is_err(), "accepted {bad:?}");
    }
}

#[test]
fn the_control_word_holds_the_prompt_rows_of_a_step() {
    for &rows in &WIDTHS {
        let r = rows as usize;
        for valid in 0..=r {
            let word = encode_rp_control(valid, r).unwrap();
            assert!(word >= 0 && word & 0x00ff_ffff == 0);
            assert_eq!(decode_rp_control(word, r), valid);
        }
        assert!(encode_rp_control(r + 1, r).is_err());
    }
    assert!(encode_rp_control(65, 128).is_err());
    // A negative word, or more rows than the step has, trims nothing.
    for bad in [-1i32, -64, i32::MIN, 0x8100_0000u32 as i32] {
        assert_eq!(decode_rp_control(bad, 64), 0);
    }
    assert_eq!((decode_rp_control(33 << 24, 32), decode_rp_control(65 << 24, 64), decode_rp_control(127 << 24, 64)), (0, 0, 0));
    // The cursor of a tile above 64 rows, bound in place of the word, names no row.
    assert_eq!(decode_rp_control(262_143, 128), 0);
}

#[test]
fn a_wide_tile_starts_on_an_even_chunk_and_holds_whole_ones() {
    for rows in [1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
        for cursor in (0..200).chain([32_704, 32_760, 32_767, 32_768, 131_072]) {
            for valid in 0..=rows {
                let fits = match rows {
                    ..=16 => true,
                    32 | 64 => valid > 0,
                    _ => valid == rows && cursor % (2 * GDN_CHUNK) == 0,
                };
                assert_eq!(chunk_step(cursor, rows, valid).is_ok(), fits, "T{rows} {valid} at {cursor}");
            }
            assert!(chunk_step(cursor, rows, rows + 1).is_err());
        }
    }
    assert!(chunk_step(0, 192, 192).is_err() && chunk_step(0, 0, 0).is_err());
}

#[test]
fn a_step_of_the_recurrence_is_one_launch_over_all_its_rows() {
    // (that of one row is in the launch of its layer)
    for plan in plans().iter().filter(|p| p.rows > 1) {
        let (p, args) = &cases(plan)["gaudium_gdn_grid"];
        assert_eq!(p.file, if plan.rows > 16 { GDN_TILE_FILE } else { GDN_STEP_FILE });
        let rows = plan.rows as u32;
        (p.spec.validate)(args, &[rows], &p.space).unwrap();
        for bad in [&[rows + 1][..], &[rows, 0], &[0], &[]] {
            assert!((p.spec.validate)(args, bad, &p.space).is_err());
        }
        assert!((p.spec.validate)(&args[1..], &[rows], &p.space).is_err());
        let mut space = p.space;
        space.grid[0] += 1;
        assert!((p.spec.validate)(args, &[rows], &space).is_err());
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
    /// T1/2/4/8 decode on the 40-layer graph-bound model.
    /// `Err(first_mismatch_position)`: an accepted row differs from the 1-token `Reference`.
    fn run_prefill_and_decode(
        &self,
        prompt_len: usize,
        decode_steps: usize,
        fault: PrefillFault,
        mut seed: u64,
    ) -> Result<(), usize> {
        let max_total = (prompt_len + decode_steps * 8).min(4096);
        let ids: Vec<u64> = (0..max_total).map(|i| mix(i as u64, 31)).collect();
        let mut reference = Reference::new(&self.order);
        let mut m = self.fresh(&reference);
        for &id in &ids {
            reference.token(id);
        }

        let prompt = &ids[..prompt_len];
        let (mut pos, mut slot, mut parity) = (0usize, 0usize, false);
        while pos < prompt_len {
            let (block, n) = prompt_block_model(prompt, pos);
            let w = block.len();
            let used_slot = if fault == PrefillFault::StaleConvPleSlot { 0 } else { slot };
            let used_parity = parity ^ (fault == PrefillFault::WrongParity && pos > 0);
            self.control(&mut m, pos, used_slot, n, w);
            let out = self.steps[self.width_index(w)].launch(used_parity, &mut m, &block);
            for t in 0..n {
                if out[t] != reference.out[pos + t] {
                    return Err(pos + t);
                }
            }
            pos += n;
            slot = n - 1;
            parity = !parity;
        }

        let decode_widths = [0usize, 1, 2, 3]; // T=1, 2, 4, 8
        for _ in 0..decode_steps {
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
            self.control(&mut m, pos, slot, 0, w);
            let out = step.launch(parity, &mut m, &rows);
            for t in 0..=accepted {
                if out[t] != reference.out[pos + t] {
                    return Err(pos + t);
                }
            }
            pos += accepted + 1;
            slot = accepted;
            parity = !parity;
        }
        Ok(())
    }
}

#[test]
fn a_prompt_in_tiles_matches_one_token_reference_across_all_prompt_shapes_and_handoffs() {
    let bench = Bench::new();
    // Cover all tile remainders and the last available context positions.
    let lengths: Vec<usize> = (1..=140)
        .chain([
            255, 256, 257, 512, 1025, 3967, 4031, 4032, 4033, 4064, 4065, 4094,
        ])
        .collect();
    for (idx, &len) in lengths.iter().enumerate() {
        let decode_steps = (4096 - len).min(12);
        bench
            .run_prefill_and_decode(len, decode_steps, PrefillFault::None, 100 + idx as u64)
            .unwrap_or_else(|pos| panic!("mismatch at pos {pos} for prompt_len={len}"));
    }

    // One row a step up to `prefix`, then tiles from the middle of a chunk, then drafts.
    for prefix in [9usize, 10, 63, 64] {
        let ids: Vec<u64> = (0..prefix + 180).map(|i| mix(i as u64, 97)).collect();
        let mut reference = Reference::new(&bench.order);
        let mut m = bench.fresh(&reference);
        for &x in &ids {
            reference.token(x);
        }
        let (mut pos, mut slot, mut parity) = (0usize, 0usize, false);
        let single = std::iter::repeat_n((1usize, 1usize, false), prefix);
        let then = [(64, 64, true), (64, 45, true), (8, 3, false), (4, 1, false), (32, 32, true), (8, 2, false)];
        for (w, n, tile) in single.chain(then) {
            let n = if tile { n.min(64 - pos % 64) } else { n };
            let rows: Vec<u64> = (0..w).map(|t| if t < n { ids[pos + t] } else if tile { ids[pos + n - 1] } else { ids[pos + t] ^ 1 }).collect();
            bench.control(&mut m, pos, slot, if tile { n } else { 0 }, w);
            let out = bench.steps[bench.width_index(w)].launch(parity, &mut m, &rows);
            assert_eq!(out[..n], reference.out[pos..pos + n], "prefix={prefix} pos={pos} T{w}");
            pos += n;
            slot = n - 1;
            parity = !parity;
        }
    }
}

#[test]
fn a_prompt_with_a_wrong_slot_or_parity_is_detected() {
    let bench = Bench::new();
    for fault in [PrefillFault::StaleConvPleSlot, PrefillFault::WrongParity] {
        assert!(bench.run_prefill_and_decode(128, 6, fault, 7).is_err(), "{fault:?}");
    }
}
