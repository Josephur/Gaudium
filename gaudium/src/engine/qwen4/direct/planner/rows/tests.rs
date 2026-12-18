use super::*;
use crate::engine::qwen4::tests::spec_35b;
use g2cf_exec::arena::Arena;
use g2cf_mme_desc::{Descriptor, PairedReduction};

const MODEL: u64 = 0x1001_6000_0000_0000;
const SLAB: u64 = 96 << 30;

fn plans() -> Vec<RowsPlan> {
    WIDTHS
        .iter()
        .map(|&rows| RowsPlan::build(&spec_35b(), rows).unwrap())
        .collect()
}

fn hbm() -> Span {
    Arena::hbm(MODEL, 128 << 30).unwrap().backing()
}

fn bind(plan: &RowsPlan) -> RowsBindings<'_> {
    let model = hbm().subspan(0, plan.layout.bytes()).unwrap();
    let scratch = hbm().subspan(SLAB, plan.scratch_bytes).unwrap();
    plan.bind(model, scratch).unwrap()
}

#[test]
fn one_model_layout_serves_the_plain_row_and_every_width() {
    let spec = spec_35b();
    for rows in [0, 3, 5, 6, 7, 9, 17] {
        assert!(RowsPlan::build(&spec, rows).is_err());
    }
    let mut fp8 = spec.clone();
    fp8.fp8_moe_experts = true;
    assert!(RowsPlan::build(&fp8, 2).is_err());

    let plans = plans();
    let plain = DecodePlan::build(&spec).unwrap();
    for p in &plans {
        assert_eq!(p.layout, plans[0].layout);
        // Three state pairs and three replay rings per recurrent layer, the embedding history.
        assert_eq!(p.layout.pairs(), 30 * 5 + 1);
        assert_eq!(
            (
                p.attention.len(),
                p.dense.iter().filter(|d| d.sequence).count()
            ),
            (30, 142)
        );
        assert!(
            p.sequence_bytes <= p.scratch_bytes && p.peak_bytes <= p.scratch_bytes + p.gather_bytes
        );
        assert!(p.layout.bytes() <= SLAB);
        let offset = p.layout.gather_offset;
        assert_eq!(p.layout.bytes() - offset, p.gather_bytes / p.rows * RING);
        for (name, r) in &p.layout.fixed {
            assert_eq!(r.offset >= offset, gather(name), "{name}");
            assert!(r.offset >= offset || r.offset + r.bytes <= offset);
        }
        for r in p.layout.pairs.values().flatten() {
            assert!(r.offset + r.bytes <= offset);
        }
        let b = bind(p);
        // The slab and the model must be disjoint and aligned.
        let model = hbm().subspan(0, p.layout.bytes()).unwrap();
        assert!(p.bind(model, model).is_err());
        assert!(p
            .bind(model, hbm().subspan(SLAB + 1, p.scratch_bytes).unwrap())
            .is_err());
        assert!(p
            .bind(model, hbm().subspan(SLAB, p.scratch_bytes - 1).unwrap())
            .is_err());
        // Routed expert banks stay with the expert path.
        assert!(b.tensor("L0_EW12_s0", false).is_err());
        assert!(b.tensor("L0_cs_in", false).is_ok());
        assert!(b.plain("L0_cs_ckpt", false).is_ok());
    }
    let sizes = |f: fn(&RowsPlan) -> u64| -> Vec<u64> { plans.iter().map(f).collect() };
    eprintln!(
        "slab {:?} sequence {:?} leveled {:?} gathers {:?} recurrent {} plain recurrent {} model {}",
        sizes(|p| p.scratch_bytes),
        sizes(|p| p.sequence_bytes),
        sizes(|p| p.peak_bytes),
        sizes(|p| p.gather_bytes),
        plans[0].layout.recurrent,
        plain.storage.recurrent,
        plans[0].layout.bytes(),
    );
    // Whole-step slabs: one and two rows fit on chip, the larger widths do not.
    assert_eq!(
        sizes(|p| p.scratch_bytes),
        [
            15_002_880,
            37_219_584,
            103_228_672,
            321_774_848,
            4_054_627_584,
            9_954_712_960
        ]
    );
    assert_eq!(
        sizes(|p| p.peak_bytes),
        [
            4_657_792,
            9_307_648,
            18_614_784,
            37_229_312,
            149_045_504,
            298_091_008
        ]
    );
    assert_eq!(
        sizes(|p| p.gather_bytes),
        [
            44_564_480,
            89_128_960,
            178_257_920,
            356_515_840,
            1_426_063_360,
            2_852_126_720
        ]
    );
    assert_eq!(
        plans.iter().map(RowsPlan::fits_sram).collect::<Vec<_>>(),
        [true, true, false, false, false, false]
    );
    // Sixty-four ring rows of keys, deltas and decays, and sixty-four checkpoint rows, per layer.
    // The plain plan already includes the two one-row convolution histories.
    let convolution = 8192 * (30 * 3 + 9) * 4;
    let replay = 30 * (128 * 32 + 64 * 8 * 32 + 64) * 4;
    let extra = 2 * (RING - 1) * convolution + 2 * RING * replay + CACHE_LINE;
    assert_eq!(plans[0].layout.recurrent, plain.storage.recurrent + extra);
    assert_eq!(plans[0].layout.recurrent, 922_779_776);
    assert_eq!(plain.storage.recurrent, 198_475_776);
}

// Gaudi 2 `Mme::Desc` register order, as the pinned SDK encodes it: the A
// and C tensor blocks, the input and output address generators, and the two
// spatial sizes. A tensor block holds, in order, the row width, the valid
// extent, three plane sizes, two loop steps, three more plane sizes, the
// two region sizes, two plane sizes, the spatial step, three plane sizes
// and the start offset.
const TENSOR_A: usize = 14;
const TENSOR_B: usize = 36;
const TENSOR_C: usize = 58;
const AGU_IN: usize = 85;
const AGU_OUT: usize = 137;

/// The words that describe how many rows a product has: valid extent,
/// plane sizes and padded region of A and C, the offset of the clipped
/// second plane in every address generator, and the spatial sizes of A and
/// C. Addresses, the B tensor, routing, the K reduction, the N loop and
/// its reuse are outside this set.
fn row_extent(word: usize) -> bool {
    let tensor = |base: usize| {
        word.checked_sub(base)
            .is_some_and(|i| matches!(i, 1..=4 | 7..=9 | 11..=13 | 15..=17))
    };
    let plane = |base: usize, ports: usize| {
        (0..ports).any(|port| (0..2).any(|side| word == base + 10 * port + 5 * side + 2))
    };
    tensor(TENSOR_A)
        || tensor(TENSOR_C)
        || plane(AGU_IN, 1)
        || word == AGU_IN + 42
        || word == AGU_IN + 47
        || plane(AGU_OUT, 2)
        || word == 135
        || word == 157
}

// Compare one row and packed rows of the same product at the same addresses.
fn row_words(wide: &[Descriptor], one: &[Descriptor]) -> BTreeSet<usize> {
    assert_eq!(wide.len(), one.len());
    let mut words = BTreeSet::new();
    for (a, b) in wide.iter().zip(one) {
        words.extend((0..a.words().len()).filter(|&i| a.words()[i] != b.words()[i]));
    }
    assert!(words.iter().all(|&w| row_extent(w)), "{words:?}");
    words
}

fn descriptors(g: &Gemm, include_pair: bool) -> Vec<Descriptor> {
    let mut all = vec![];
    for tile in 0..g.tile_count() {
        for engine in 0..2 {
            all.push(g.descriptor(tile, engine, 0).unwrap());
        }
    }
    // The resident path runs the 4096-to-2048 projection as two K slices
    // with one store, which the SDK admits for at most 16 rows.
    if let Some(pair) = PairedReduction::bf16(*g).filter(|_| include_pair) {
        for engine in 0..2 {
            all.extend(pair.descriptors(engine).unwrap());
        }
    }
    all
}

#[test]
fn packed_rows_keep_the_one_row_weight_tiles_and_reduction() {
    let (token, _) = DecodePlan::token(&spec_35b()).unwrap();
    let banks = token.bind_storage(hbm()).unwrap();
    let mut all = BTreeSet::new();
    for plan in plans() {
        let rows = plan.rows;
        let b = bind(&plan);
        let mut products = 0;
        for d in plan.dense.iter().filter(|d| d.sequence) {
            let [a, weight, c] = &d.operands;
            let (a, c) = (b.tensor(a, false).unwrap(), b.tensor(c, false).unwrap());
            let tiles: Vec<_> = token
                .tiles
                .iter()
                .filter(|t| {
                    t.weight == *weight || t.second.as_ref().is_some_and(|s| s.1 == *weight)
                })
                .collect();
            assert!(!tiles.is_empty(), "{}", d.node);
            let mut columns = 0;
            for tile in tiles {
                let bank = banks.tensor(&tile.weight, false).unwrap();
                let wide = tile.rows(weight, rows, a, c, bank).unwrap();
                let first = tile
                    .rows(
                        weight,
                        1,
                        a.subspan(0, a.bytes() / rows).unwrap(),
                        c.subspan(0, c.bytes() / rows).unwrap(),
                        bank,
                    )
                    .unwrap();
                assert_eq!(wide.dimensions()[0] as u64, rows);
                assert_eq!(wide.dimensions()[1..], first.dimensions()[1..]);
                assert_eq!(wide.row_strides(), first.row_strides());
                let [_, k, n] = wide.dimensions();
                let short_walk = rows == 64 && k > 1024 && k <= 2048;
                if short_walk {
                    assert_eq!(wide.tile_count(), n.div_ceil(1024));
                    assert_eq!(wide.matrix_spans()[1], first.matrix_spans()[1]);
                } else {
                    assert_eq!(wide.tile_count(), first.tile_count());
                }
                assert_eq!(
                    PairedReduction::bf16(wide).is_some(),
                    rows <= 16 && d.node.ends_with("_attn_gemm")
                );
                columns += u64::from(wide.dimensions()[2]);
                // Compare like-for-like descriptor forms. T64 may cover
                // N in more tiles, while retaining the same full K.
                let descriptors_wide = descriptors(&wide, rows <= 16);
                if short_walk {
                    assert_eq!(descriptors_wide.len(), 2 * n.div_ceil(1024) as usize);
                } else {
                    all.extend(row_words(
                        &descriptors_wide,
                        &descriptors(&first, rows <= 16),
                    ));
                }
                if tile.second.is_none() {
                    // The plain plan binds exactly this K, N, stride and tile count.
                    let plain = tile.bind(bank, None).unwrap();
                    assert_eq!(plain.dimensions(), first.dimensions());
                    assert_eq!(plain.row_strides()[..2], first.row_strides()[..2]);
                    assert_eq!(plain.tile_count(), first.tile_count());
                } else {
                    // A half of a paired bank: its own 512 columns at the bank's stride.
                    assert_eq!(first.dimensions(), [1, 2048, 512]);
                    assert_eq!(first.row_strides()[1], 1024);
                }
                // Refuse a foreign weight, a short bank and an unplanned width.
                assert!(tile.rows("L0_W_router", rows, a, c, bank).is_err());
                assert!(tile
                    .rows(
                        weight,
                        rows,
                        a,
                        c,
                        bank.subspan(0, bank.bytes() - 64).unwrap()
                    )
                    .is_err());
                assert!(tile.rows(weight, 3, a, c, bank).is_err());
                products += 1;
            }
            assert_eq!(columns, d.shape.n, "{}", d.node);
        }
        // 90 recurrent, 2 embedding and 50 attention projections over 213 one-row tiles.
        assert_eq!(products, 213);
        assert_eq!(all.is_empty(), rows == 1);
    }
    // Every row word occurs, and no word of B, the reduction or the N loop.
    assert_eq!(all.len(), 36);
    assert!(!(8..TENSOR_A)
        .chain(TENSOR_B..TENSOR_C)
        .chain(158..182)
        .any(row_extent));
}

#[test]
fn attention_planes_keep_their_one_row_shape() {
    let plans = plans();
    let one = bind(&plans[0]);
    for plan in &plans {
        let rows = plan.rows as u32;
        let b = bind(plan);
        for name in plan.attention.keys() {
            let planes = b.attention(name).unwrap();
            let reference = one.attention(name).unwrap();
            if name.ends_with("_qsa_dot") {
                // Four indexer heads per row against the block keys of the whole chunk.
                assert_eq!(planes.len(), 1);
                assert_eq!(planes[0].dimensions(), [4 * rows, 128, 1024]);
                assert_eq!(reference[0].dimensions(), [4, 128, 1024]);
            } else {
                // One plane per row and KV head, each with the one-row geometry.
                assert_eq!(planes.len() as u32, 2 * rows);
                for p in &planes {
                    assert_eq!(p.dimensions(), reference[0].dimensions());
                    assert_eq!(p.dimensions()[0], 8);
                }
            }
            for p in &planes {
                assert_eq!(p.row_strides(), reference[0].row_strides());
                let groups = if name.ends_with("_qsa_dot") {
                    (rows * 4).div_ceil(64)
                } else {
                    1
                };
                assert_eq!(p.tile_count(), reference[0].tile_count() * groups);
                assert_eq!(p.b_layout(), reference[0].b_layout());
            }
        }
    }
}
