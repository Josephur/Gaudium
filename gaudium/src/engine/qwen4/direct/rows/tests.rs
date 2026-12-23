use super::super::resident::{STOCK_WDS, WIDTH};
use super::*;
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use g2cf_exec::arena::Arena;
use std::collections::BTreeSet;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix(self.0)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    // In [-1, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// Eight distinct ascending IDs per row, as the router emits them. Every
/// row draws from the same `pool` experts of a shuffled bank.
fn routes(rng: &mut Rng, t: usize, pool: usize) -> Vec<i32> {
    let mut bank: Vec<i32> = (0..BANK as i32).collect();
    for i in (1..bank.len()).rev() {
        bank.swap(i, rng.below(i + 1));
    }
    let mut ids = Vec::with_capacity(8 * t);
    for _ in 0..t {
        let mut pick = bank[..pool].to_vec();
        for i in 0..8 {
            pick.swap(i, i + rng.below(pool - i));
        }
        pick.truncate(8);
        pick.sort_unstable();
        ids.extend(pick);
    }
    ids
}

fn run(rows: Rows) -> G2cfMmeCompactRun {
    G2cfMmeCompactRun {
        end: rows.slots(),
        count: BANK,
        stride_bytes: 2 * H * 2 * EF,
        k: H,
        n: 2 * EF,
        max_rows: rows.get(),
        ..Default::default()
    }
}

#[test]
fn geometry_follows_the_publisher_and_worker_limits() {
    for refused in [0, 5, 6, 7, 9, 16] {
        assert!(Rows::new(refused).is_err());
    }
    let shape = |t| {
        let r = Rows::new(t).unwrap();
        (
            r.slots(),
            r.positions(),
            r.words(),
            r.route_bytes(),
            r.scratch_bytes(),
        )
    };
    assert_eq!(shape(1), (8, 8, 16, 64, 90_112));
    assert_eq!(shape(2), (16, 32, 32, 128, 360_448));
    assert_eq!(shape(4), (32, 128, 64, 256, 1_441_792));
    assert_eq!(shape(8), (64, 512, 128, 512, 5_767_168));
    for t in [1, 2, 3, 4, 8] {
        let rows = Rows::new(t).unwrap();
        let space = rows.slot_space();
        assert!(rows.slice().words <= 64);
        assert_eq!(
            rows.slice().words * if t == 8 { 2 } else { 1 },
            rows.words()
        );
        assert_eq!(space.grid[0], rows.slots());
        assert!(space.grid[0].is_multiple_of(space.box_size[0]));
        assert!(space.grid[0] / space.box_size[0] <= 24);
        assert_eq!(rows.row_space().grid[0], t);
    }
    assert_eq!(Rows::new(1).unwrap().slot_space(), experts::ALL);
    assert_eq!(Rows::new(1).unwrap().row_space(), experts::ONE);

    // The resident route span keeps one 64-word interval per layer.
    let words = |t, group: usize| {
        Rows::new(t)
            .unwrap()
            .body_words(STOCK_WDS[group], WIDTH as u32)
    };
    let span = WIDTH as u32 * 64;
    assert_eq!([words(1, 0), words(1, 1)], [708, 705]);
    assert_eq!([words(2, 0), words(4, 0)], [1028, 1668]);
    assert!(words(2, 0) <= span && words(4, 0) > span && words(4, 0) <= 2 * span);
}

#[test]
fn every_assignment_owns_one_position_of_one_expert_slot() -> Result<()> {
    let mut rng = Rng(1);
    for t in [1, 2, 3, 4, 8] {
        let rows = Rows::new(t)?;
        for pool in [8, 9, 16, 64, 256] {
            for _ in 0..200 {
                let ids = routes(&mut rng, t as usize, pool);
                let plan = Plan::new(rows, &ids)?;
                plan.check(&ids)?;
                let distinct = ids.iter().collect::<BTreeSet<_>>().len() as u32;
                let traffic = plan.traffic();
                assert!((8..=8 * t).contains(&distinct));
                assert_eq!(traffic.active, 2 * distinct);
                assert_eq!(traffic.active + traffic.null, traffic.descriptors);
                assert_eq!(traffic.descriptors, rows.words());
                assert_eq!(traffic.weight_bytes, u64::from(distinct) * (6 << 20));
                assert_eq!(traffic.activation_bytes, u64::from(8 * t) * 11_264);
                if pool == 8 {
                    assert!(plan.count[..8].iter().all(|&n| n == t as i32));
                    assert!(plan.count[8..].iter().all(|&n| n == 0));
                }
            }
        }
    }
    // A moved, shared or missing position is always refused.
    let rows = Rows::new(2)?;
    let ids = routes(&mut rng, 2, 12);
    let plan = Plan::new(rows, &ids)?;
    for i in 0..ids.len() {
        let mut moved = plan.clone();
        moved.pos[i] = plan.pos[(i + 1) % ids.len()];
        assert!(moved.check(&ids).is_err());
        let mut lost = plan.clone();
        lost.pos[i] = -1;
        assert!(lost.check(&ids).is_err());
        let mut other = ids.clone();
        other[i] = (ids[i] + 1) % BANK as i32;
        assert!(plan.check(&other).is_err());
    }
    let mut split = plan.clone();
    split.words[16] ^= 1;
    assert!(split.check(&ids).is_err());
    Ok(())
}

#[test]
fn one_row_matches_the_pinned_single_row_publisher() -> Result<()> {
    let ids = [3, 17, 40, 41, 99, 128, 200, 255];
    let plan = Plan::new(Rows::new(1)?, &ids)?;
    let words: Vec<u32> = ids.iter().map(|&id| id as u32 | 0x1_0000).collect();
    assert_eq!(plan.pos, (0..8).collect::<Vec<_>>());
    assert_eq!(plan.count, [1; 8]);
    assert_eq!(plan.words, [words.clone(), words].concat());
    Ok(())
}

#[test]
fn a_full_slot_opens_another_slot_for_the_same_expert() -> Result<()> {
    let ids = [7; 16];
    let plan = Plan::new(Rows::new(2)?, &ids)?;
    plan.check(&ids)?;
    assert_eq!(plan.words[..8], [0x0002_0007; 8]);
    assert_eq!(plan.words[8..16], [0; 8]);
    assert_eq!(plan.pos, (0..16).collect::<Vec<_>>());
    Ok(())
}

#[test]
fn firmware_rule_patches_owned_rows_and_refuses_everything_else() -> Result<()> {
    let mut rng = Rng(2);
    for t in [1, 2, 4] {
        let rows = Rows::new(t)?;
        let run = run(rows);
        let ids = routes(&mut rng, t as usize, 24);
        let plan = Plan::new(rows, &ids)?;
        for (i, &word) in plan.words.iter().enumerate() {
            let slot = i % rows.slots() as usize;
            match dispatch(&run, word) {
                Dispatch::Patch { expert, rows: live } => {
                    assert_eq!(i32::from(live), plan.count[slot]);
                    assert!(ids.contains(&i32::from(expert)));
                }
                Dispatch::Null => assert_eq!(plan.count[slot], 0),
                Dispatch::Fault(code) => panic!("fault {code} in slot {slot}"),
            }
        }
        // Table bound (4) and row or word shape (9).
        assert_eq!(dispatch(&run, REFUSED), Dispatch::Fault(4));
        assert_eq!(dispatch(&run, 0x0001_0100), Dispatch::Fault(4));
        assert_eq!(dispatch(&run, (t + 1) << 16), Dispatch::Fault(9));
        assert_eq!(dispatch(&run, 5), Dispatch::Fault(9));
        for bad in [-1, 256, i32::MIN] {
            let mut ids = ids.clone();
            *ids.last_mut().unwrap() = bad;
            let plan = Plan::new(rows, &ids)?;
            assert!(plan.pos.iter().all(|&p| p == -1));
            assert!(plan.count.iter().all(|&n| n == 0));
            assert!(plan.words.iter().all(|&w| w == 0 || w == REFUSED));
            let faults = plan
                .words
                .iter()
                .filter(|&&w| dispatch(&run, w) == Dispatch::Fault(4))
                .count();
            assert_eq!((faults, plan.traffic().active), (2, 0));
            assert!(plan.check(&ids).is_err());
        }
    }
    Ok(())
}

struct Site {
    storage: Span,
    layers: Vec<Layer>,
}

fn site(rows: Rows, layers: usize) -> Result<Site> {
    let mut data = Arena::hbm(0x1001_6000_0000_0000, 8 << 30)?;
    let storage = Arena::hbm(0x1001_6018_0000_0000, 1 << 20)?.persistent(8192, CACHE_LINE)?;
    let (t, slots, all) = (
        u64::from(rows.get()),
        u64::from(rows.slots()),
        u64::from(rows.positions()),
    );
    let mut take = |bytes: u64| data.persistent(bytes, CACHE_LINE);
    let layers = (0..layers)
        .map(|_| {
            Ok(Layer {
                rid: take(32 * t)?,
                rw: take(32 * t)?,
                x: take(4096 * t)?,
                add: take(4096 * t)?,
                out: take(4096 * t)?,
                pos: take(32 * t)?,
                count: take(4 * slots)?,
                xg: take(4096 * all)?,
                gu: take(2048 * all)?,
                act: take(1024 * all)?,
                yb: take(4096 * all)?,
                w12: take(256 * (4 << 20))?,
                w3: take(256 * (2 << 20))?,
                fp8: None,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Site { storage, layers })
}

#[test]
fn sdk_admits_grouped_trains_and_their_single_publication() -> Result<()> {
    // Stock descriptors precede each routed interval, so no cursor is aligned.
    let stock = 4 * 19;
    for t in [1, 2, 4] {
        let rows = Rows::new(t)?;
        let site = site(rows, 2)?;
        let mut cursor = stock;
        let mut written = Vec::new();
        for layer in &site.layers {
            let steps = lower(rows, layer, site.storage, cursor)?;
            let [Step::Publish(plan, offset), Step::Tpc(gather, _), Step::Compact(w12), Step::Tpc(swiglu, _), Step::Compact(w3), Step::Tpc(reduce, _)] =
                steps.as_slice()
            else {
                panic!("unexpected layer order");
            };
            assert_eq!(u64::from(*offset), cursor / 4 % 32);
            assert_eq!(plan[2].size[0], offset + rows.words());
            for train in [w12, w3] {
                assert_eq!(
                    (train.rows(), train.slots(), train.count()),
                    (t, rows.slots(), BANK)
                );
            }
            assert_eq!((w12.k(), w12.n(), w3.k(), w3.n()), (2048, 1024, 512, 2048));
            assert_eq!(w12.routes().address(), site.storage.address() + cursor);
            assert_eq!(
                w3.routes().address(),
                w12.routes().address() + w12.routes().bytes()
            );
            assert!(w12.a() == layer.xg && w12.c() == layer.gu);
            assert!(w3.a() == layer.act && w3.c() == layer.yb);
            // The same objects and pins as the one-row path.
            let pinned = point::contract("gaudium_moe_mgather").ok_or("gather")?;
            assert_eq!(
                [gather.file, swiglu.file, reduce.file],
                [pinned.file, "moe_wave_swiglu_gaudi2.o", combine::NAME]
            );
            assert!(gather.spec.text_sha384 == pinned.spec.text_sha384);
            assert!(swiglu.spec.text_sha384 == experts::SWIGLU.text_sha384);
            assert!(reduce.spec.text_sha384 == combine::KERNEL.text_sha384);
            written.extend([
                layer.pos,
                layer.count,
                layer.xg,
                layer.gu,
                layer.act,
                layer.yb,
                layer.out,
                w12.routes(),
                w3.routes(),
            ]);
            cursor += rows.route_bytes() + stock;
        }
        // Every output byte of the two layers has one writer.
        for (i, a) in written.iter().enumerate() {
            assert!(written[i + 1..].iter().all(|b| !a.overlaps(*b)));
        }
        let layer = &site.layers[0];
        assert!(lower(rows, layer, site.storage, 2).is_err());
        assert!(lower(rows, layer, site.storage, 8192).is_err());
        let other = Rows::new(t % 4 + 1)?;
        assert!(lower(other, layer, site.storage, stock).is_err());
        let shared = Layer {
            gu: layer.xg,
            ..*layer
        };
        assert!(lower(rows, &shared, site.storage, stock).is_err());
    }
    Ok(())
}

#[test]
fn one_row_views_satisfy_the_admitted_single_row_contracts() -> Result<()> {
    let rows = Rows::new(1)?;
    let site = site(rows, 1)?;
    let mut seen = 0;
    for step in lower(rows, &site.layers[0], site.storage, 4 * 19)? {
        match step {
            Step::Publish(args, offset) => {
                let plan = point::contract("gaudium_moe_wave_plan").ok_or("plan")?;
                (plan.spec.validate)(&args, &[offset], &plan.space)?;
                assert_eq!(point::SLICE.words, rows.slice().words);
            }
            Step::Tpc(p, args) if p.file == combine::NAME => {
                (combine::KERNEL.validate)(&args, &[8], &experts::ONE)?
            }
            Step::Tpc(p, args) if p.file == "moe_wave_swiglu_gaudi2.o" => {
                (experts::SWIGLU.validate)(&args, &[], &experts::ALL)?
            }
            Step::Tpc(_, args) => {
                let gather = point::contract("gaudium_moe_mgather").ok_or("gather")?;
                (gather.spec.validate)(&args, gather.scalars, &gather.space)?;
            }
            Step::Compact(_) => continue,
            Step::Words(..) => unreachable!("BF16 layer"),
        }
        seen += 1;
    }
    assert_eq!(seen, 4);
    Ok(())
}

#[test]
fn eight_rows_are_limited_by_the_publication_not_by_the_train() -> Result<()> {
    let mut data = Arena::hbm(0x1001_6000_0000_0000, 2 << 30)?;
    let words = Arena::hbm(0x1001_6018_0000_0000, 1 << 20)?.persistent(512, CACHE_LINE)?;
    let a = data.persistent(64 * 8 * 4096, CACHE_LINE)?;
    let c = data.persistent(64 * 8 * 2048, CACHE_LINE)?;
    let b = data.persistent(1 << 30, CACHE_LINE)?;
    let train = CompactTrain::new(
        H,
        2 * EF,
        8,
        64,
        &[(64, Input::Bf16)],
        a,
        b,
        BANK,
        2 * H * 2 * EF,
        c,
        words.subspan(0, 256)?,
    )?;
    assert_eq!((train.rows(), train.slots()), (8, 64));
    let slice = |words| U32Slice {
        output: 2,
        offset_scalar: 0,
        words,
    };
    assert!(slice(64).descriptor(words, words.subspan(0, 256)?).is_ok());
    assert!(slice(128).descriptor(words, words).is_err());
    Ok(())
}

// A reduced layer with the exact control flow and reduction of the device
// path. Each expert product depends only on its expert and its own row.
const MH: usize = 16;
const MF: usize = 4;
const NAN: u16 = 0x7fc0;

fn weight(expert: u16, projection: u64, i: usize, j: usize) -> f32 {
    let key = u64::from(expert) << 40 | projection << 32 | (i as u64) << 16 | j as u64;
    (mix(key) >> 40) as f32 / (1u64 << 23) as f32 - 1.0
}

fn product(expert: u16, projection: u64, row: &[u16], width: usize) -> Vec<u16> {
    (0..width)
        .map(|j| {
            let mut sum = 0.0f32;
            for (i, &x) in row.iter().enumerate() {
                sum += bf16_to_f32(x) * weight(expert, projection, i, j);
            }
            f32_to_bf16_rne(sum)
        })
        .collect()
}

fn swiglu(gu: &[u16]) -> Vec<u16> {
    (0..MF)
        .map(|j| {
            let (g, u) = (bf16_to_f32(gu[j]), bf16_to_f32(gu[MF + j]));
            f32_to_bf16_rne(g / (1.0 + (-g).exp()) * u)
        })
        .collect()
}

// One train: every slot reads its word, then clips A and C to its rows.
fn project(
    run: &G2cfMmeCompactRun,
    words: &[u32],
    t: usize,
    projection: u64,
    width: usize,
    a: &[Vec<u16>],
    c: &mut [Vec<u16>],
) -> std::result::Result<(), u32> {
    for (slot, &word) in words.iter().enumerate() {
        match dispatch(run, word) {
            Dispatch::Patch { expert, rows } => {
                for p in slot * t..slot * t + usize::from(rows) {
                    c[p] = product(expert, projection, &a[p], width);
                }
            }
            Dispatch::Null => {}
            Dispatch::Fault(code) => return Err(code),
        }
    }
    Ok(())
}

/// FP32, routes ascending, separate multiply and add, one final rounding.
/// A zero weight contributes zero whatever its position holds.
fn reduce(pos: &[i32], w: &[f32], yb: &[Vec<u16>], add: &[u16]) -> Vec<u16> {
    (0..add.len())
        .map(|c| {
            let mut sum = bf16_to_f32(add[c]);
            for (&p, &w) in pos.iter().zip(w) {
                let term = w * bf16_to_f32(yb[p as usize][c]);
                sum += if w == 0.0 { 0.0 } else { term };
            }
            f32_to_bf16_rne(sum)
        })
        .collect()
}

struct Case {
    ids: Vec<i32>,
    w: Vec<f32>,
    x: Vec<Vec<u16>>,
    add: Vec<Vec<u16>>,
}

fn case(rng: &mut Rng, t: usize, pool: usize) -> Case {
    let ids = routes(rng, t, pool);
    let mut row = || {
        (0..MH)
            .map(|_| f32_to_bf16_rne(2.0 * rng.unit()))
            .collect::<Vec<_>>()
    };
    let x = (0..t).map(|_| row()).collect();
    let add = (0..t).map(|_| row()).collect();
    let w = (0..8 * t)
        .map(|_| if rng.below(5) == 0 { 0.0 } else { rng.unit() })
        .collect();
    Case { ids, w, x, add }
}

/// Publisher, gather, W12, SwiGLU, W3 and combine over scratch that starts
/// as `fill`. No step sees anything but device tensors of this layer.
fn layer(rows: Rows, case: &Case, fill: u16) -> std::result::Result<Vec<Vec<u16>>, u32> {
    let (t, slots) = (rows.get() as usize, rows.slots() as usize);
    let plan = Plan::new(rows, &case.ids).unwrap();
    let firmware = run(rows);
    let scratch = |width: usize| vec![vec![fill; width]; slots * t];
    let (mut xg, mut gu, mut act, mut yb) =
        (scratch(MH), scratch(2 * MF), scratch(MF), scratch(MH));
    let mut out = vec![vec![fill; MH]; t];
    let live: Vec<usize> = (0..t).filter(|&r| plan.pos[8 * r] >= 0).collect();
    for &r in &live {
        for k in 0..8 {
            xg[plan.pos[k + 8 * r] as usize] = case.x[r].clone();
        }
    }
    project(&firmware, &plan.words[..slots], t, 0, 2 * MF, &xg, &mut gu)?;
    for slot in 0..slots {
        for p in slot * t..slot * t + plan.count[slot].clamp(0, t as i32) as usize {
            act[p] = swiglu(&gu[p]);
        }
    }
    project(&firmware, &plan.words[slots..], t, 1, MH, &act, &mut yb)?;
    for &r in &live {
        let routes = 8 * r..8 * r + 8;
        out[r] = reduce(
            &plan.pos[routes.clone()],
            &case.w[routes],
            &yb,
            &case.add[r],
        );
    }
    Ok(out)
}

#[test]
fn grouped_rows_equal_independent_rows_bit_for_bit() -> Result<()> {
    let mut rng = Rng(3);
    let single = Rows::new(1)?;
    for t in [2usize, 3, 4, 8] {
        let rows = Rows::new(t as u32)?;
        for pool in [8, 9, 16, 64, 256] {
            for _ in 0..40 {
                let c = case(&mut rng, t, pool);
                let grouped = layer(rows, &c, NAN).map_err(|code| format!("fault {code}"))?;
                // No result depends on a position its row does not own.
                assert_eq!(grouped, layer(rows, &c, 0x3f80).unwrap());
                for r in 0..t {
                    let routes = 8 * r..8 * r + 8;
                    let one = Case {
                        ids: c.ids[routes.clone()].to_vec(),
                        w: c.w[routes].to_vec(),
                        x: vec![c.x[r].clone()],
                        add: vec![c.add[r].clone()],
                    };
                    let alone = layer(single, &one, NAN).unwrap();
                    assert_eq!(grouped[r], alone[0], "row {r} of {t}, pool {pool}");
                    assert!(grouped[r].iter().all(|&v| bf16_to_f32(v).is_finite()));
                }
            }
        }
    }
    // A refused layer does no expert work and reports the table fault.
    let mut c = case(&mut rng, 2, 16);
    c.ids[9] = 256;
    assert_eq!(layer(Rows::new(2)?, &c, NAN), Err(4));
    Ok(())
}

#[test]
fn reduction_is_route_ascending_fp32_with_one_final_rounding() {
    let bf = f32_to_bf16_rne;
    let column = |values: [f32; 8]| values.iter().map(|&v| vec![bf(v)]).collect::<Vec<_>>();
    let ascending: Vec<i32> = (0..8).collect();
    let descending: Vec<i32> = (0..8).rev().collect();
    // 2^24 + 1 is not an FP32 value, so the route order is visible.
    let yb = column([16_777_216.0, 1.0, -16_777_216.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(reduce(&ascending, &[1.0; 8], &yb, &[bf(0.0)]), [bf(1.0)]);
    assert_eq!(reduce(&descending, &[1.0; 8], &yb, &[bf(0.0)]), [bf(2.0)]);
    // A zero weight hides its position, including a stale NaN.
    let mut stale = yb.clone();
    stale[4] = vec![NAN];
    let mut w = [1.0; 8];
    w[4] = 0.0;
    assert_eq!(reduce(&ascending, &w, &stale, &[bf(0.0)]), [bf(1.0)]);
    assert!(bf16_to_f32(reduce(&ascending, &[1.0; 8], &stale, &[bf(0.0)])[0]).is_nan());
    // Four terms of 2^-9 reach the next BF16 value above one only when
    // the sum stays in FP32 until the end.
    let small = column([
        0.001_953_125,
        0.001_953_125,
        0.001_953_125,
        0.001_953_125,
        0.0,
        0.0,
        0.0,
        0.0,
    ]);
    assert_eq!(reduce(&ascending, &[1.0; 8], &small, &[bf(1.0)]), [0x3f81]);
}

#[test]
fn completion_counters_admit_null_slots_and_keep_a_floor() -> Result<()> {
    let mut rng = Rng(4);
    for t in [1, 2, 4] {
        let rows = Rows::new(t)?;
        let (mut patched, mut skipped) = (0, 0);
        for _ in 0..40 {
            let traffic = Plan::new(rows, &routes(&mut rng, t as usize, 32))?.traffic();
            patched += u64::from(traffic.active);
            skipped += u64::from(traffic.null);
        }
        let routed = 640 * u64::from(t);
        assert_eq!(patched + skipped, routed);
        assert!(counters(rows, 40, patched, skipped));
        // The one-row rule of today is the case without a null slot.
        assert_eq!(t == 1, (patched, skipped) == (640, 0));
        assert!(!counters(rows, 40, patched - 2, skipped));
        assert!(!counters(rows, 40, patched + 1, skipped - u64::from(t > 1)));
        assert!(!counters(rows, 40, 638, routed - 638));
        assert!(counters(rows, 40, 640, routed - 640));
        assert!(!counters(rows, 39, patched, skipped));
    }
    Ok(())
}

#[test]
fn uniform_routing_bounds_the_expected_expert_reads() -> Result<()> {
    // With independent uniform rows a layer reads 256 (1 - (31 / 32)^T)
    // distinct experts. Real traces overlap more and read fewer.
    let mut rng = Rng(5);
    for (t, expected) in [(2, 15.75), (4, 30.51)] {
        let rows = Rows::new(t)?;
        let layers = 4000;
        let mut active = 0;
        for _ in 0..layers {
            active += u64::from(
                Plan::new(rows, &routes(&mut rng, t as usize, 256))?
                    .traffic()
                    .active,
            );
        }
        let mean = active as f64 / f64::from(2 * layers);
        assert!((mean - expected).abs() < 0.15, "{t} rows: {mean}");
    }
    Ok(())
}

#[test]
fn every_eight_row_slice_ends_where_the_next_consumer_begins() -> Result<()> {
    let rows = Rows::new(8)?;
    let site = site(rows, 1)?;
    let layer = &site.layers[0];
    let mirror = Arena::hbm(0x1001_6015_0000_0000, 8192)?.persistent(512, CACHE_LINE)?;
    for off in 0u32..32 {
        let start = 4 * u64::from(off);
        let steps = lower_with_mirror(rows, layer, site.storage, start, Some(mirror))?;
        let [Step::Publish(a, x), Step::Publish(b, y), Step::Tpc(_, _), Step::Compact(first), Step::Tpc(_, _), Step::Compact(last), Step::Tpc(_, _)] =
            steps.as_slice()
        else {
            panic!("wrong paired publication count")
        };
        assert_eq!((*x, *y), (off, off));
        assert_eq!(a[0], b[0]);
        for (p, c) in [(a, first), (b, last)] {
            assert_eq!(c.slots(), 64);
            assert_eq!(c.rows(), 8);
            assert_eq!(c.routes().bytes(), 256);
            assert_eq!(p[2].size[0], 64 + off);
            assert_eq!(p[2].buffer.address() + start, c.routes().address());
            assert_eq!(p[2].buffer.bytes(), start + 256);
        }
        assert_eq!(last.routes().address(), first.routes().address() + 256);
        assert!(!a[1].buffer.overlaps(b[1].buffer) && !a[3].buffer.overlaps(b[3].buffer));
        assert!(mirror.contains(b[1].buffer) && mirror.contains(b[3].buffer));
        assert!(!b[1].buffer.overlaps(b[3].buffer));
        assert!(lower(rows, layer, site.storage, start).is_err());
        for bad in [
            mirror.subspan(0, 256)?,
            layer.x.subspan(0, 512)?,
            site.storage.subspan(0, 512)?,
        ] {
            assert!(lower_with_mirror(rows, layer, site.storage, start, Some(bad)).is_err());
        }
    }
    Ok(())
}

// The FP8 layer keeps the BF16 step order, binds half-width codes and
// passes every pinned FP8 validator at each admitted width.
#[test]
fn fp8_layers_bind_codes_scales_and_route_words() -> Result<()> {
    for t in [1, 2, 4, 8] {
        let rows = Rows::new(t)?;
        let site = site(rows, 1)?;
        let mut data = Arena::hbm(0x1001_6010_0000_0000, 1 << 30)?;
        let all = u64::from(rows.positions());
        let mut take = |bytes: u64| data.persistent(bytes, CACHE_LINE);
        let f = Fp8 {
            xs: take(4 * all)?,
            scale: take(4 * all)?,
            s12: take(4 * 1024 * 256)?,
            s3: take(4 * 2048 * 256)?,
            words: take(WORDS_BYTES)?,
        };
        let base = site.layers[0];
        let layer = Layer {
            xg: base.xg.subspan(0, 2048 * all)?,
            act: base.act.subspan(0, 512 * all)?,
            w12: base.w12.subspan(0, 256 * (2 << 20))?,
            w3: base.w3.subspan(0, 256 * (1 << 20))?,
            fp8: Some(f),
            ..base
        };
        let mirror = (t == 8).then(|| take(rows.route_bytes()).unwrap());
        let steps = lower_with_mirror(rows, &layer, site.storage, 4 * 19, mirror)?;
        let tail = &steps[if t == 8 { 2 } else { 1 }..];
        let [Step::Publish(own, 0), Step::Tpc(g, _), Step::Compact(_), Step::Words(sw, args, word0), Step::Compact(_), Step::Tpc(c, _)] =
            tail
        else {
            panic!("FP8 step order at T{t}");
        };
        assert_eq!((g.file, sw.file, c.file), (GATHER_FP8, SWIGLU_FP8, COMB_FP8));
        (sw.spec.validate)(args, &[*word0], &sw.space)?;
        // The SwiGLU reads exactly the words the private publisher writes.
        assert_eq!((*word0, args[4].buffer), (0, own[2].buffer));
        assert_eq!(args[4].size[0], rows.slice().words);
        assert!(!own[2].buffer.overlaps(site.storage));
        // A BF16-sized activation no longer fits the FP8 contract.
        let wide = Layer { act: base.act, ..layer };
        assert!(lower_with_mirror(rows, &wide, site.storage, 4 * 19, mirror).is_err());
    }
    Ok(())
}
