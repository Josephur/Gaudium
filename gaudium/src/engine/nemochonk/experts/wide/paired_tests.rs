//! Tests of the wide prompt programs that lay the activation of one part of a chunk over the
//! products of the other (`GAUDIUM_NEMO_V2_OVERLAP`).

use super::paired_v2::{needs_v2, paired_parts, parse_v2_overlap};
use super::pieces::SubProg;
use super::tests::v2_weights;
use super::*;
use crate::engine::direct_abi::host_table;
use crate::engine::nemochonk::experts::direct_kernels::{HostLauncher, KernelLauncher, DEFS, K};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::{DensePrecision, MoeWeightSpans};
use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
use crate::engine::nemochonk::spec::NemoChonkSpec;
use g2cf_exec::{
    arena::{Arena, CACHE_LINE},
    packets::dag::{Dag, Node, Operation},
    tpc::{IndexSpace, Launch, KERNEL_BYTES},
};
use g2cf_proto::mem_map::SRAM_SIZE;
use std::cell::RefCell;
use std::collections::BTreeMap;

/// One launch as the plan asked for it.
#[derive(Clone, Debug)]
struct Asked {
    k: usize,
    views: Vec<(Span, Vec<u32>)>,
    scalars: Vec<u32>,
}

/// Notes every launch in the order of the plan, which is the order of the nodes.
struct Noting<'a> {
    host: HostLauncher<'a>,
    seen: RefCell<Vec<Asked>>,
}

impl KernelLauncher for Noting<'_> {
    fn launch(&self, k: K, views: &[(Span, &[u32])], scalars: &[u32], space: IndexSpace) -> Result<Launch, String> {
        let launch = self.host.launch(k, views, scalars, space)?;
        let views = views.iter().map(|(s, dims)| (*s, dims.to_vec())).collect();
        self.seen.borrow_mut().push(Asked { k: k as usize, views, scalars: scalars.to_vec() });
        Ok(launch)
    }
}

/// One expert block with places for everything its programs touch.
struct Block {
    cfg: MoeBlockConfig,
    w: MoeWeightSpans,
    v2: V2Fp8WeightSpans,
    scratch: Span,
    residuals: [Span; 3],
    hbm: Span,
    sram: Span,
    code: Span,
    slot_h: u32,
}

type Program = (Vec<Node>, Vec<Asked>);

impl Block {
    fn new(spec: &NemoChonkSpec, shared: DensePrecision, d_exp_live: u32, expanded: bool) -> Self {
        Self::for_tile(spec, shared, d_exp_live, expanded, 1024, DEFAULT_PREFILL_SLOT_H)
    }

    /// Room for prompt pieces of up to `tile` rows, in slots of up to `slot_h` rows.
    fn for_tile(
        spec: &NemoChonkSpec,
        shared: DensePrecision,
        d_exp_live: u32,
        expanded: bool,
        tile: u32,
        slot_h: u32,
    ) -> Self {
        let block = spec.blocks.iter().find(|b| b.kind.has_moe()).unwrap();
        let cfg = MoeBlockConfig::from_block_with_precision(spec, block, shared).unwrap();
        let mut hbm = Arena::hbm(0x1001_6008_0000_0000, 40 << 30).unwrap();
        let w = cfg.weights_plan.bind(hbm.persistent(cfg.weights_plan.total_bytes, CACHE_LINE).unwrap()).unwrap();
        let v2 = v2_weights(&mut hbm, &cfg, d_exp_live, expanded);
        let row = u64::from(cfg.dim) * u64::from(cfg.num_streams) * 2;
        // What a stage sets aside: enough for the widest experts, whatever is living here.
        let room = WideMoeScratchLayout::max_bytes_for_v2_as(&cfg, tile, false, cfg.expert_hidden_dim, true, slot_h).unwrap();
        Self {
            w,
            v2,
            scratch: hbm.persistent(room, CACHE_LINE).unwrap(),
            residuals: [(); 3].map(|()| hbm.persistent(row * u64::from(tile), CACHE_LINE).unwrap()),
            hbm: hbm.backing(),
            sram: Arena::sram(SRAM_SIZE).unwrap().backing().subspan(0, EXPERT_SRAM_ARENA_BYTES).unwrap(),
            code: Arena::hbm(0x1001_60f8_0000_0000, DEFS.len() as u64 * KERNEL_BYTES).unwrap().backing(),
            cfg,
            slot_h,
        }
    }

    fn schedule(&self, rows: u32, overlap: bool, in_sram: bool) -> WideMoeSchedule {
        let sram_arena = self.sram;
        let storage = if in_sram { BankStorage::SramBDoubleBuffer { sram_arena } } else { BankStorage::HbmDoubleBuffer };
        let opts = WideMoeOptions { storage, scales_normal: [true; 2] };
        WideMoeSchedule::new_v2_as(&self.cfg, self.scratch, rows, opts, self.v2, MoeExecClass::Reading, overlap, self.slot_h).unwrap()
    }

    /// Every program of `sched`, with the residuals at `at`.
    fn programs(&self, sched: &WideMoeSchedule, rows: u32, at: [usize; 3]) -> Vec<Result<Program, String>> {
        let auth = host_table(&DEFS, None).unwrap();
        let buffers = [self.hbm, self.sram, self.code];
        let bytes = u64::from(self.cfg.dim) * u64::from(self.cfg.num_streams) * 2 * u64::from(rows);
        let [r_in, r_mixer, r_out] = at.map(|i| self.residuals[i].subspan(0, bytes).unwrap());
        (0..sched.program_count())
            .map(|pi| {
                let host = HostLauncher { buffers: &buffers, code_base: self.code, auth: &auth };
                let noting = Noting { host, seen: RefCell::default() };
                let nodes = sched.emit_program(pi, &noting, &self.cfg, &self.w, r_in, r_mixer, r_out)?;
                Ok((nodes, noting.seen.into_inner()))
            })
            .collect()
    }

    /// Follows every slot through the programs in the order of their lists: its rows meet the first
    /// matrix of its own expert, that result is activated once and into the place of the slot, and
    /// meets the second matrix of the same expert. The matrices are named by the slot they were
    /// unpacked for, which is how the kernels name them.
    fn follow_slots(&self, sched: &WideMoeSchedule, programs: &[Program], what: &str) {
        let (vp, sc, _) = sched.v2.unwrap();
        let (d_lat, d_el, m) = (vp.d_lat, vp.d_exp_live, 2 * vp.slot_rows);
        let slot_of = |at: u64, all: Span, bytes: u64| {
            assert!(at >= all.address() && (at - all.address()) % bytes == 0, "{what}: a slot begins elsewhere");
            ((at - all.address()) / bytes) as u32
        };
        let [a1, a2, y] = [sc.a1_fp8, sc.s_a2, sc.s_y].map(|s| s.bind(self.scratch).unwrap());
        let [a1_slot, a2_slot] = [d_lat, d_el].map(|n| u64::from(m) * u64::from(n));
        let (y_slot, hidden_slot) = (4 * a1_slot, 4 * a2_slot);
        // What each place holds, by address.
        let mut banks: BTreeMap<u64, (bool, u32)> = BTreeMap::new();
        let mut hidden: BTreeMap<u64, u32> = BTreeMap::new();
        let mut done = vec![[0u32; 3]; vp.n_slots as usize];
        for (nodes, asked) in programs {
            let mut asked = asked.iter();
            for n in nodes {
                match &n.op {
                    Operation::Tpc(_) => {
                        let l = asked.next().unwrap();
                        let first_matrix = [K::V2DeqFp8W1, K::V2CopyFp8W1].iter().any(|&k| k as usize == l.k);
                        if first_matrix || [K::V2DeqFp8W2, K::V2CopyFp8W2].iter().any(|&k| k as usize == l.k) {
                            let bank = l.views.last().unwrap().0;
                            for i in 0..vp.w_exp {
                                banks.insert(bank.address() + u64::from(i) * vp.slot_bank_bytes, (first_matrix, l.scalars[0] + i));
                            }
                        } else if l.k == K::V2Relu2Split as usize {
                            let (from, to, first) = (l.views[0].0, l.views[4].0, l.scalars[1]);
                            assert_eq!(from.bytes() / hidden_slot, to.bytes() / a2_slot, "{what}");
                            for i in 0..(to.bytes() / a2_slot) as u32 {
                                assert_eq!(hidden[&(from.address() + u64::from(i) * hidden_slot)], first + i, "{what}");
                                assert_eq!(slot_of(to.address() + u64::from(i) * a2_slot, a2, a2_slot), first + i, "{what}");
                                done[(first + i) as usize][1] += 1;
                            }
                        }
                    }
                    Operation::Fp32(g) if g.dimensions() == [m, d_lat, d_el] => {
                        let [a, b, c] = g.matrix_spans();
                        let slot = slot_of(a.0, a1, a1_slot);
                        assert_eq!(banks[&b.0], (true, slot), "{what}");
                        hidden.insert(c.0, slot);
                        done[slot as usize][0] += 1;
                    }
                    Operation::Fp32(g) if g.dimensions() == [m, d_el, d_lat] => {
                        let [a, b, c] = g.matrix_spans();
                        let slot = slot_of(a.0, a2, a2_slot);
                        assert_eq!((banks[&b.0], slot_of(c.0, y, y_slot)), ((false, slot), slot), "{what}");
                        assert_eq!(done[slot as usize], [1, 1, 0], "{what}: slot {slot} is not activated");
                        done[slot as usize][2] += 1;
                    }
                    _ => {}
                }
            }
            assert!(asked.next().is_none(), "{what}: a launch without a node");
        }
        assert!(done.iter().all(|d| *d == [1; 3]), "{what}");
    }
}

/// Kernels and plain products of all programs, by kind, sizes and numbers, without unpacks, waves
/// and activations. Those are followed slot by slot.
fn rest(programs: &[Program], [m, wide]: [u32; 2]) -> Vec<String> {
    let waves = [K::V2DeqFp8W1, K::V2CopyFp8W1, K::V2DeqFp8W2, K::V2CopyFp8W2, K::V2Relu2Split].map(|k| k as usize);
    let mut all = Vec::new();
    for (nodes, asked) in programs {
        for l in asked.iter().filter(|l| !waves.contains(&l.k)) {
            let dims: Vec<_> = l.views.iter().map(|(_, dims)| dims).collect();
            all.push(format!("{} {dims:?} {:?}", l.k, l.scalars));
        }
        for n in nodes {
            match &n.op {
                Operation::Gemm(g) => all.push(format!("bf16 {:?}", g.dimensions())),
                Operation::DenseF32(g) => all.push(format!("dense {:?}", g.matrix_spans().map(|(_, bytes)| bytes))),
                Operation::Fp32(g) if g.dimensions()[0] != m || !g.dimensions().contains(&wide) => {
                    all.push(format!("fp32 {:?}", g.dimensions()));
                }
                _ => {}
            }
        }
    }
    all.sort_unstable();
    all
}

#[test]
fn the_overlap_setting_is_off_by_default_and_needs_v2_experts() {
    assert_eq!((parse_v2_overlap(None), parse_v2_overlap(Some("0"))), (Ok(false), Ok(false)));
    assert_eq!(parse_v2_overlap(Some("1")), Ok(true));
    for bad in ["", "2", "true", "1 ", "on"] {
        assert!(parse_v2_overlap(Some(bad)).is_err(), "{bad:?}");
    }
    assert!(needs_v2(true, false).is_err());
    assert!([(true, true), (false, true), (false, false)].iter().all(|&(set, v2)| needs_v2(set, v2).is_ok()));
}

/// All widths, all numbers of living channels, both precisions of the shared expert, banks in SRAM
/// and HBM, and the bank sizes of both SRAM arenas.
#[test]
fn paired_chunks_hold_every_wave_once_and_their_scratch_is_what_a_stage_sets_aside() {
    std::thread::scope(|s| {
        for spec in [nano_spec_for_tests(), flash_spec_for_tests()] {
            for shared in [DensePrecision::Bf16, DensePrecision::Fp8] {
                let spec = spec.clone();
                s.spawn(move || {
                    let block = spec.blocks.iter().find(|b| b.kind.has_moe()).unwrap();
                    let cfg = MoeBlockConfig::from_block_with_precision(&spec, block, shared).unwrap();
                    let widest = cfg.expert_hidden_dim;
                    // Every width of the default tile, and a sample of the opt-in tiles and slots.
                    for (tile, slot_h, every) in [(1024, 32, 1), (4096, 32, 41), (1024, 64, 13), (4096, 64, 41)] {
                        for (sram, budget) in [(true, 21 << 20), (true, V2_SRAM_BANK_MAX_BYTES), (false, V2_SRAM_BANK_MAX_BYTES)] {
                            let most = |rows| WideMoeScratchLayout::max_bytes_for_v2_as(&cfg, rows, sram, widest, true, slot_h).unwrap();
                            let (all, short) = (most(tile), most(64));
                            let plain_all = WideMoeScratchLayout::max_bytes_for_v2_as(&cfg, tile, sram, widest, false, slot_h).unwrap();
                            for live in (256..=widest).step_by(256) {
                                for rows in (1..=tile).step_by(every) {
                                    let what = format!("{} wide, {live} living, T={rows} of {tile} in slots of {slot_h}, SRAM {sram} {budget}", cfg.latent_dim);
                                    let [plain, on] = [false, true]
                                        .map(|on| V2ScratchLayout::plan_as(&cfg, rows, sram, live, budget, on, slot_h).unwrap());
                                    assert!(on.total_bytes <= if rows <= 64 { short } else { all }, "{what}: {} B", on.total_bytes);
                                    assert!(!plain.plan.paired && plain.total_bytes <= plain_all, "{what}: {} B", plain.total_bytes);
                                    if rows <= 64 {
                                        assert_eq!(on, plain, "{what}");
                                        continue;
                                    }
                                    let p = on.plan;
                                    assert!(p.paired && p.n_chunks() > 1 && p.n_chunks() <= plain.plan.n_chunks(), "{what}");
                                    assert!(p.c_slots % p.w_exp == 0 && p.c_slots <= 222, "{what}");
                                    let parts = paired_parts(&p);
                                    assert_eq!(parts.len() as u32, p.n_chunks(), "{what}");
                                    let (mut front, mut back) = (0, parts[0].back.0);
                                    for (at, part) in parts.iter().enumerate() {
                                        assert_eq!((part.front.0, part.back.0, part.with_pre), (front, back, at == 0), "{what}");
                                        assert!(part.front.1 > 0 && (part.front.1 + part.back.1) * p.w_exp <= p.c_slots, "{what}");
                                        (front, back) = (front + part.front.1, back + part.back.1);
                                    }
                                    assert_eq!((front, back), (parts[0].back.0, p.n_waves), "{what}");
                                }
                            }
                        }
                    }
                });
            }
        }
    });
}

/// All plain V2 programs of one full-width block, including its final reduction.
pub(crate) fn reading_pages(spec: &NemoChonkSpec, shared: DensePrecision, rows: u32) -> usize {
    let block = Block::new(spec, shared, spec.moe.expert_hidden_dim as u32, false);
    let sched = block.schedule(rows, false, true);
    block.programs(&sched, rows, [0, 1, 2]).into_iter().enumerate().map(|(pi, program)| {
        let reuse = sched.reuse_spans(pi);
        let wired = Dag::with_tiled_reuse(program.unwrap().0, &[block.hbm, block.sram], reuse).unwrap();
        Dag::tiled_window_pages(&wired, reuse, 128).unwrap()
    }).sum()
}

/// Paired programs do for every slot what plain ones do, wait for all they need, and stay within
/// the command pages of a compilation.
fn check_pairs(name: &str, block: &Block, all_rows: &[u32], in_sram: bool) {
    let data = [block.hbm, block.sram];
    for &rows in all_rows {
        let what = format!("{name} T={rows} SRAM {in_sram}");
        let mut shown = Vec::new();
        let [plain, paired] = [false, true].map(|overlap| {
            let sched = block.schedule(rows, overlap, in_sram);
            let programs: Vec<Program> =
                block.programs(&sched, rows, [0, 1, 2]).into_iter().map(|p| p.unwrap_or_else(|e| panic!("{what}: {e}"))).collect();
            block.follow_slots(&sched, &programs, &what);
            let (mut pages, mut most) = (0, 0);
            for (pi, (nodes, asked)) in programs.iter().enumerate() {
                let reuse = sched.reuse_spans(pi);
                assert_eq!(reuse.len(), if pi + 1 < programs.len() || programs.len() == 1 { 2 } else { 0 }, "{what}");
                assert!(nodes.iter().all(|n| n.after.len() <= 64), "{what}: too many edges");
                let wired = Dag::with_tiled_reuse(nodes.clone(), &data, reuse).unwrap_or_else(|e| panic!("{what} {pi}: {e:?}"));
                pages += Dag::tiled_window_pages(&wired, reuse, 128).unwrap();
                most = most.max(Dag::command_pages_upper_bound(&wired).unwrap());
                if overlap && rows > 64 {
                    // No edge was left for the check to find.
                    assert!(wired.iter().zip(nodes).all(|(w, n)| w.after == n.after), "{what} {pi}: an edge is missing");
                    check_front(nodes, asked, sched.subprogs[pi].clone(), &what);
                }
            }
            assert!(most < 4096, "{what}: up to {most} pages in one program");
            shown.push(format!("{} programs {pages} pages (bound {most}) {} MiB", programs.len(), sched.v2.unwrap().1.total_bytes >> 20));
            (sched, programs)
        });
        let key = [2 * plain.0.v2.unwrap().0.slot_rows, block.v2.d_exp_live];
        assert_eq!(rest(&plain.1, key), rest(&paired.1, key), "{what}");
        if rows <= 64 {
            for (a, b) in plain.1.iter().zip(&paired.1) {
                assert!(format!("{:?}", a.1) == format!("{:?}", b.1) && a.0.len() == b.0.len(), "{what}: a short piece changed");
            }
        } else {
            // The write must not land on what it still reads.
            let last = block.programs(&paired.0, rows, [0, 1, 1]).pop().unwrap();
            assert!(last.is_err(), "{what}");
        }
        eprintln!("V2 overlap {what}: {} -> {}", shown[0], shown[1]);
    }
}

/// The activation of a front waits for vector work only, wherever its back has two waves.
fn check_front(nodes: &[Node], asked: &[Asked], program: SubProg, what: &str) {
    let SubProg::V2Paired(part) = program else { return };
    let vector: Vec<_> = (0..nodes.len()).filter(|&i| matches!(nodes[i].op, Operation::Tpc(_))).collect();
    let activations: Vec<_> = vector.iter().zip(asked).filter(|(_, l)| l.k == K::V2Relu2Split as usize).map(|(&i, _)| i).collect();
    let slices = part.back.1.div_ceil(2).min(part.front.1) as usize;
    assert_eq!(activations.len(), if part.back.1 == 0 { 1 } else { 1 + slices }, "{what}");
    if part.back.1 >= 2 {
        for &at in &activations[1..] {
            assert!(nodes[at].after.iter().all(|p| vector.contains(p)), "{what}: an activation waits for a product");
        }
    }
}

const TAILS: [u32; 16] = [16, 27, 31, 64, 65, 96, 129, 255, 256, 300, 513, 768, 816, 880, 1000, 1024];

#[test]
fn paired_programs_of_nano_do_what_plain_ones_do() {
    let spec = nano_spec_for_tests();
    std::thread::scope(|s| {
        s.spawn(|| check_pairs("Nano", &Block::new(&spec, DensePrecision::Bf16, 4096, false), &TAILS, true));
        s.spawn(|| check_pairs("Nano 3584", &Block::new(&spec, DensePrecision::Bf16, 3584, true), &TAILS, true));
        s.spawn(|| check_pairs("Nano FP8 shared", &Block::new(&spec, DensePrecision::Fp8, 4096, true), &[65, 880, 1024], true));
        s.spawn(|| check_pairs("Nano 256", &Block::new(&spec, DensePrecision::Fp8, 256, false), &[65, 1024], false));
    });
    let sched = Block::new(&spec, DensePrecision::Bf16, 4096, false).schedule(1024, true, true);
    assert_eq!(sched.program_count(), 5);
}

#[test]
fn paired_programs_of_flash_do_what_plain_ones_do() {
    let spec = flash_spec_for_tests();
    std::thread::scope(|s| {
        s.spawn(|| check_pairs("Flash 7168", &Block::new(&spec, DensePrecision::Bf16, 7168, false), &TAILS, true));
        s.spawn(|| check_pairs("Flash 2560", &Block::new(&spec, DensePrecision::Bf16, 2560, true), &TAILS, true));
        s.spawn(|| check_pairs("Flash FP8 shared", &Block::new(&spec, DensePrecision::Fp8, 5120, true), &[65, 880, 1024], true));
        s.spawn(|| check_pairs("Flash 256", &Block::new(&spec, DensePrecision::Fp8, 256, false), &[65, 1024], false));
    });
    let sched = Block::new(&spec, DensePrecision::Bf16, 7168, false).schedule(1024, true, true);
    assert_eq!(sched.program_count(), 8);
}

/// Prompt pieces of `GAUDIUM_NEMO_PREFILL_TILE=2048|4096` and slots of
/// `GAUDIUM_NEMO_PREFILL_SLOT_H=64` rows keep all that holds for the default pieces.
#[test]
fn paired_programs_hold_with_large_tiles_and_64_row_slots() {
    let bf16 = DensePrecision::Bf16;
    let (nano, flash) = (nano_spec_for_tests(), flash_spec_for_tests());
    std::thread::scope(|s| {
        for slot_h in [32, 64] {
            let (nano, flash) = (&nano, &flash);
            let rows = [48, 65, 1024, 1500, 2048, 3000, 4096];
            s.spawn(move || check_pairs(&format!("Nano H={slot_h}"), &Block::for_tile(nano, bf16, 4096, false, 4096, slot_h), &rows, true));
            s.spawn(move || check_pairs(&format!("Flash H={slot_h}"), &Block::for_tile(flash, bf16, 7168, false, 4096, slot_h), &rows, true));
        }
    });
}
