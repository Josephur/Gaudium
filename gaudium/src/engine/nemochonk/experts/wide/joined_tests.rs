//! Joined exact experts against the routed programs they stand in for.

use super::*;
use crate::engine::direct_abi::host_table;
use crate::engine::direct_experts::routes::{Routes, ROUTE_ARENA};
use crate::engine::nemochonk::experts::direct_kernels::{HostLauncher, DEFS};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
use g2cf_exec::arena::Arena;
use g2cf_exec::packets::dag::{Dag, Node, Operation};
use g2cf_exec::tpc::KERNEL_BYTES;
use g2cf_mme_desc::{Bf16Matrix, Gemm};

fn configs() -> [(&'static str, MoeBlockConfig); 2] {
    [("Flash", flash_spec_for_tests()), ("Nano", nano_spec_for_tests())].map(|(name, spec)| {
        let block = spec.blocks.iter().find(|b| b.kind.has_moe()).unwrap();
        (name, MoeBlockConfig::from_block(&spec, block).unwrap())
    })
}

/// With the same scratch, banks and words, every kernel launch and every product outside the experts
/// is the same one, and each routed train becomes the products its slots stand for: slot `i` with
/// matrix `i`, the template of the train otherwise.
#[test]
fn joined_experts_are_the_routed_programs_with_every_route_written_out() {
    let auth = host_table(&DEFS, None).unwrap();
    let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES).unwrap().backing();
    let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().backing();
    let words = Arena::hbm(0x1001_60f0_0000_0000, ROUTE_ARENA).unwrap().backing();
    for (name, cfg) in configs() {
        let mut arena = Arena::hbm(0x1001_6008_0000_0000, 40 << 30).unwrap();
        let weights = cfg.weights_plan.bind(arena.persistent(cfg.weights_plan.total_bytes, 256).unwrap()).unwrap();
        let [r_in, r_mid, r_out] = [(); 3].map(|()| {
            arena.persistent(u64::from(JOINED_BF16_MAX_ROWS) * u64::from(cfg.dim) * u64::from(cfg.num_streams) * 2, 256).unwrap()
        });
        let scratch = arena.persistent(4 << 30, 256).unwrap();
        let pair_buffer = arena.persistent(4 << 20, 256).unwrap();
        let data = [arena.backing(), words, sram];
        let buffers = [arena.backing(), words, sram, code];
        let host = HostLauncher { buffers: &buffers, code_base: code, auth: &auth };
        for rows in 1..=JOINED_BF16_MAX_ROWS {
            for scales_normal in [[true; 2], [false, true]] {
                let what = format!("{name} T={rows}");
                let opts = WideMoeOptions { storage: BankStorage::SramBDoubleBuffer { sram_arena: sram }, scales_normal };
                let mut routes = Routes::new(words);
                let routed = WideMoeSchedule::for_writing(
                    &cfg, scratch, Some(&mut routes), rows, opts, WideMoeBackend::Bf16Fallback(None),
                )
                .unwrap();
                let joined =
                    WideMoeSchedule::for_joined_writing(&cfg, |bytes| {
                        assert_eq!(bytes, routed.scratch_layout.total_bytes);
                        Ok(scratch)
                    }, routed.routed_span, sram, rows, scales_normal).unwrap();
                assert_eq!((joined.plan, joined.scratch_layout), (routed.plan, routed.scratch_layout), "{what}");
                assert_eq!(joined.banks, routed.banks);
                // The pieces decide the arithmetic. They are those of the served HBM programs.
                let served = WidePlan::derive(cfg.latent_dim, cfg.expert_hidden_dim, cfg.num_experts, cfg.top_k, rows, false).unwrap();
                assert_eq!((served.p_w1, served.p_w2, served.slot_rows), (joined.plan.p_w1, joined.plan.p_w2, joined.plan.slot_rows));

                let mut nodes = Vec::new();
                let tail = joined.emit_bf16_into_stage(&host, &cfg, &weights, r_in, r_mid, r_out, None, &mut nodes).unwrap();
                assert_eq!(tail + 1, nodes.len());
                // The shared products moved forward. Find them by their actual B spans,
                // check both new waits and put only those pairs back for the comparison.
                let product = |weight: g2cf_exec::arena::Span| nodes.iter().position(|n| {
                    matches!(&n.op, Operation::Gemm(g) if g.matrix_spans()[1] == (weight.address(), weight.bytes()))
                }).unwrap();
                let first = product(weights.shared_w1);
                let second = product(weights.shared_w2);
                let phase = (joined.plan.n_waves * joined.plan.p_w1 * (1 + joined.plan.w_exp)) as usize;
                assert_eq!(second, first + phase + 2);
                assert_eq!(nodes[first].after, [first - 1]);
                assert_eq!(nodes[second - 1].after, [first]);
                assert_eq!(nodes[second].after, [second - 1]);
                assert_eq!(nodes[tail].after, [tail - 1, second]);
                let mut plain = nodes[..first - 1].iter()
                    .chain(&nodes[first + 1..second - 1])
                    .chain(&nodes[second + 1..tail])
                    .chain(&nodes[first - 1..=first])
                    .chain(&nodes[second - 1..=second])
                    .chain(&nodes[tail..])
                    .map(|n| &n.op);
                let mut trains = 0;
                // Every routed program starts with the first bank again. Joined, the banks go on in
                // turn, so after an odd number of trains the other one is next.
                let mut turned = routed.clone();
                turned.banks.swap(0, 1);
                for pi in 0..routed.program_count() {
                    let routed = if trains % 2 == 0 { &routed } else { &turned };
                    for node in routed.emit_program(pi, &host, &cfg, &weights, r_in, r_mid, r_out).unwrap() {
                        let Operation::CompactMme(t) = &node.op else {
                            match (&node.op, plain.next().unwrap()) {
                                (Operation::Tpc(a), Operation::Tpc(b)) => {
                                    assert!(a.program() == b.program() && a.context() == b.context(), "{what} part {pi}")
                                }
                                (Operation::Gemm(a), Operation::Gemm(b)) => assert_eq!(format!("{a:?}"), format!("{b:?}"), "{what}"),
                                (Operation::Fp32(a), Operation::Fp32(b)) => assert_eq!(format!("{a:?}"), format!("{b:?}"), "{what}"),
                                (Operation::DenseF32(a), Operation::DenseF32(b)) => assert_eq!(format!("{a:?}"), format!("{b:?}"), "{what}"),
                                _ => panic!("{what} part {pi}: another kind of step"),
                            }
                            continue;
                        };
                        trains += 1;
                        let [a_step, c_step] = [t.k(), t.n()].map(|row| u64::from(t.rows()) * u64::from(row) * 2);
                        for i in 0..u64::from(t.slots()) {
                            let b_bytes = u64::from(t.k()) * u64::from(t.n()) * 2;
                            let g = Gemm::bf16(
                                t.rows(), t.k(), t.n(),
                                Bf16Matrix::new(t.a().address() + i * a_step, a_step, t.k()),
                                Bf16Matrix::new(t.b().address() + i * u64::from(t.stride_bytes()), b_bytes, t.n()),
                                Bf16Matrix::new(t.c().address() + i * c_step, c_step, t.n()),
                            )
                            .unwrap();
                            assert_eq!(g.tile_count(), 1);
                            let Operation::Gemm(p) = plain.next().unwrap() else { panic!("{what}: not a BF16 product") };
                            assert_eq!(format!("{p:?}"), format!("{g:?}"), "{what} part {pi} slot {i}");
                        }
                    }
                }
                assert!(plain.next().is_none());
                assert_eq!(trains, joined.plan.total_trains());
                every_bank_waits_for_its_readers(&nodes, &data, joined.joined_banks(), joined.plan.w_exp as usize, &what);
                let bytes = joined.plan.pair_bytes();
                assert_eq!(bytes > 0, name == "Nano" && rows == 4);
                if bytes != 0 {
                    let run = |len, out: &mut Vec<Node>| {
                        let tmp = pair_buffer.subspan(0, len).unwrap();
                        joined.emit_bf16_into_stage(&host, &cfg, &weights, r_in, r_mid, r_out, Some(tmp), out)
                    };
                    let mut paired = vec![];
                    assert!(run(bytes - 256, &mut paired).is_err());
                    assert!(paired.is_empty());
                    let last = run(bytes, &mut paired).unwrap();
                    assert_eq!(last + 1, paired.len());
                    assert_eq!(paired.len(), nodes.len() + 2 - trains as usize);
                    let mut count = 0;
                    for node in &paired {
                        let Operation::Gemm(g) = &node.op else { continue };
                        let [a, b, c] = g.matrix_spans();
                        if !joined.joined_banks().iter().any(|bank| bank.address() == b.0) { continue; }
                        let [m, k, n] = g.dimensions();
                        assert!(matches!([m, k, n], [8, 768, 8192] | [8, 4096, 1536]));
                        assert_eq!([a.1, b.1, c.1], [m*k, k*n, m*n].map(|x| 2 * u64::from(x)));
                        count += 1;
                    }
                    assert_eq!(count, trains);
                    every_bank_waits_for_its_readers(&paired, &data, joined.joined_banks(), 1, &what);
                }
            }
        }
    }
}

/// The program binds with its two banks written in turn, and not without any one of the waits that
/// keep an unpack behind the last products of its bank.
fn every_bank_waits_for_its_readers(nodes: &[Node], data: &[g2cf_exec::arena::Span], banks: &[g2cf_exec::arena::Span], width: usize, what: &str) {
    Dag::with_tiled_reuse(nodes.to_vec(), data, banks).unwrap_or_else(|e| panic!("{what}: {e:?}"));
    assert!(Dag::with_tiled_reuse(nodes.to_vec(), data, &[]).is_err(), "{what}: the banks are written once only");
    let is_product = |n: &Node| matches!(n.op, Operation::Gemm(_));
    let rewrites: Vec<usize> = (0..nodes.len())
        .filter(|&i| matches!(nodes[i].op, Operation::Tpc(_)) && nodes.get(i + 1).is_some_and(|n| n.after.first() == Some(&i)))
        .filter(|&i| nodes[i].after.len() == width && nodes[i].after.iter().all(|&p| is_product(&nodes[p])))
        .collect();
    assert!(rewrites.len() > 4, "{what}: {} rewrites", rewrites.len());
    for &i in rewrites.iter().take(3).chain(rewrites.last()) {
        for gone in 0..width {
            let mut cut = nodes.to_vec();
            cut[i].after.remove(gone);
            assert!(Dag::with_tiled_reuse(cut, data, banks).is_err(), "{what}: step {i} without wait {gone}");
        }
    }
}

/// The words `nc_wave_plan` writes for these experts, by the rule in its source.
fn table(plan: &WidePlan, ids: &[u32]) -> Vec<u8> {
    let mut counts = vec![0u32; plan.num_experts as usize];
    ids.iter().for_each(|&e| counts[e as usize] += 1);
    let used: Vec<u32> = counts.into_iter().filter(|&n| n > 0).collect();
    let mut waves = vec![0u32; (plan.n_waves * plan.s_wave) as usize];
    for (at, rows) in used.into_iter().enumerate() {
        waves[at] = rows << 16 | at as u32 % plan.w_exp;
    }
    let mut words = Vec::new();
    for pieces in [plan.p_w1, plan.p_w2] {
        for wave in waves.chunks_exact(plan.s_wave as usize) {
            (0..pieces).for_each(|_| words.extend(wave.iter().flat_map(|w| w.to_le_bytes())));
        }
    }
    words
}

#[test]
fn the_host_accepts_the_words_of_a_good_plan_and_no_others() {
    let far = Arena::hbm(0x1001_6008_0000_0000, 1 << 20).unwrap().backing();
    for (name, cfg) in configs() {
        for rows in 1..=JOINED_BF16_MAX_ROWS {
            let plan = joined_bf16_plan(&cfg, rows).unwrap();
            let words = JoinedWords { plan, blocks: 2, span: far.subspan(0, JoinedWords::bytes(&plan, 2)).unwrap() };
            assert!(!words.table(0).unwrap().overlaps(words.table(1).unwrap()) && words.table(2).is_err());
            // Every row takes top_k different experts: all the same ones, none in common, or some.
            let picks = |shift: u32| -> Vec<u32> {
                (0..rows).flat_map(|r| (0..plan.top_k).map(move |k| r * shift + k)).collect()
            };
            let step = (words.table(1).unwrap().address() - words.table(0).unwrap().address()) as usize;
            for shift in [0, 1, 3, plan.top_k] {
                let mut raw = table(&plan, &picks(shift));
                raw.resize(step, 0xa5);
                let other = table(&plan, &picks(plan.top_k - shift.min(plan.top_k)));
                raw.extend(other);
                raw.resize(2 * step, 0xa5);
                words.check(&raw).unwrap_or_else(|e| panic!("{name} T={rows} shift {shift}: {e}"));
                assert!(words.check(&raw[1..]).is_err());

                let refused = |at: usize, word: u32| {
                    let mut bad = raw.clone();
                    bad[at..at + 4].copy_from_slice(&word.to_le_bytes());
                    assert!(words.check(&bad).is_err(), "{name} T={rows} shift {shift}: {word:#x} at {at}");
                };
                let first = u32::from_le_bytes(raw[..4].try_into().unwrap());
                let last = 4 * (plan.total_route_words() - plan.s_wave) as usize;
                for base in [0, step] {
                    refused(base, 0x0001_ffff);
                    refused(base, first ^ 1);
                    refused(base, first ^ 1 << 16);
                    refused(base, 0);
                    refused(base + last, 0x0001_0001);
                }
                // What the kernel leaves when it refuses the experts.
                let mut none = raw.clone();
                none[..4 * plan.total_route_words() as usize].fill(0);
                assert!(words.check(&none).is_err());
                none[..4].copy_from_slice(&0x0001_ffffu32.to_le_bytes());
                assert!(words.check(&none).is_err());
            }
        }
    }
}

#[test]
fn joined_experts_refuse_long_steps_and_short_memory() {
    let (_, cfg) = &configs()[0];
    for rows in [0, 9, 16, 64] {
        assert!(joined_bf16_plan(cfg, rows).is_err(), "{rows}");
    }
    let plan = joined_bf16_plan(cfg, 4).unwrap();
    let need = WideMoeScratchLayout::from_plan(cfg, plan).unwrap().total_bytes;
    let mut arena = Arena::hbm(0x1001_6008_0000_0000, 1 << 30).unwrap();
    let words = arena.persistent(4 * u64::from(plan.total_route_words()), 256).unwrap();
    let scratch = arena.persistent(need, 256).unwrap();
    let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().backing();
    let open = |scratch, words, sram| WideMoeSchedule::for_joined_writing(cfg, |_| Ok(scratch), words, sram, 4, [true; 2]).map(|_| ());
    open(scratch, words, sram).unwrap();
    assert!(open(scratch.subspan(0, need - 128).unwrap(), words, sram).is_err());
    assert!(open(scratch, words.subspan(0, 128).unwrap(), sram).is_err());
    assert!(open(scratch, scratch.subspan(0, words.bytes()).unwrap(), sram).is_err());
    assert!(open(scratch, words, sram.subspan(0, 2 * plan.bank_bytes - 128).unwrap()).is_err());
    assert!(open(scratch, words, scratch).is_err());
}
