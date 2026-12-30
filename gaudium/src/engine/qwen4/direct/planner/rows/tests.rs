//! Tests of the layouts of steps of several rows.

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
    fp8.lm_head = crate::engine::lm_head::LmHeadPrecision::Fp8;
    assert!(RowsPlan::build(&fp8, 2).is_err());

    let plans = plans();
    let plain = DecodePlan::build(&spec).unwrap();
    for p in &plans {
        assert_eq!(p.layout, plans[0].layout);
        // The convolution state of each recurrent layer, the embedding history.
        assert_eq!(p.layout.pairs(), 30 + 1);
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
        assert!(b.plain("L0_cs_out", false).is_ok());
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
            13_541_120,
            38_258_944,
            105_307_392,
            325_932_288,
            4_071_257_344,
            9_987_972_480
        ]
    );
    assert_eq!(
        sizes(|p| p.peak_bytes),
        [
            4_657_792,
            9_300_224,
            18_600_192,
            37_200_128,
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
    // The recurrence keeps the same states at every width, two slots each of sums, pending keys and
    // pending parts. A replay step adds the other sixty-three rows of both convolution histories.
    let convolution = 8192 * (30 * 3 + 9) * 4;
    let chunks = 30 * (128 * 128 * 32 + 64 * 256 * 16 + 64 * 192 * 32) * 2 * 4;
    let extra = 2 * (RING - 1) * convolution;
    // (a plain row keeps its state on the other side and no checkpoint of the recurrent layers' beside it,
    // whose last line of padding goes with them)
    let checkpoint = 8192 * 30 * 3 * 4;
    assert_eq!(plans[0].layout.recurrent, plain.storage.recurrent + checkpoint + CACHE_LINE + extra);
    assert_eq!(plans[0].layout.recurrent, 701_595_776);
    assert_eq!(plain.storage.recurrent, 289_898_496);
    assert_eq!(plain.storage.recurrent, chunks + 3 * convolution - checkpoint);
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

fn long(chunks: u64) -> Vec<RowsPlan> {
    WIDTHS
        .iter()
        .map(|&rows| RowsPlan::build_ctx(&spec_35b(), rows, chunks * KV_CHUNK).unwrap())
        .collect()
}

#[test]
fn a_context_is_whole_chunks_and_one_chunk_is_the_original_plan() {
    let spec = spec_35b();
    for ctx in [0, 1, 4095, 4097, 6144, MAX_CTX + KV_CHUNK, u64::MAX] {
        assert!(RowsPlan::build_ctx(&spec, 1, ctx).is_err(), "{ctx}");
    }
    assert!(RowsPlan::build_ctx(&spec, 3, 2 * KV_CHUNK).is_err());
    for rows in [1, 64] {
        let a = RowsPlan::build(&spec, rows).unwrap();
        let b = RowsPlan::build_ctx(&spec, rows, KV_CHUNK).unwrap();
        assert_eq!((a.max_ctx, b.max_ctx, b.batched), (KV_CHUNK, KV_CHUNK, false));
        assert_eq!(a.layout, b.layout);
        assert_eq!(
            (a.scratch_bytes, a.sequence_bytes, a.peak_bytes, a.gather_bytes),
            (b.scratch_bytes, b.sequence_bytes, b.peak_bytes, b.gather_bytes)
        );
        assert_eq!((&a.sizes, &a.plain, &a.activations), (&b.sizes, &b.plain, &b.activations));
        assert_eq!((&a.attention, &a.dense, &a.shapes), (&b.attention, &b.dense, &b.shapes));
    }
}

#[test]
fn a_long_context_grows_only_the_caches_the_tables_and_the_block_scores() {
    let base = RowsPlan::build(&spec_35b(), 1).unwrap();
    let slabs: Vec<_> = plans().iter().map(|p| p.scratch_bytes).collect();
    for chunks in [2, 33, 256] {
        let ctx = chunks * KV_CHUNK;
        let plans = long(chunks);
        let l = &plans[0].layout;
        // Per attention layer: K and V of two heads, an indexer key per
        // token and one per four-token block.
        let layer = 2 * (256 * KV_CHUNK * 2 * chunks * 2) + 128 * ctx * 2 + 128 * (ctx / 4) * 2;
        assert_eq!(l.kv, 10 * layer);
        // Both rotary tables hold every position.
        assert_eq!(l.weights, base.layout.weights + 2 * 128 * (ctx - KV_CHUNK) * 4);
        assert_eq!(
            (l.recurrent, l.step_io),
            (base.layout.recurrent, base.layout.step_io)
        );
        assert_eq!(l.bytes(), l.weights + l.kv + l.recurrent + l.step_io);
        eprintln!(
            "context {ctx}: model {} weights {} kv {} recurrent {} step {} slab {:?} leveled {:?}",
            l.bytes(),
            l.weights,
            l.kv,
            l.recurrent,
            l.step_io,
            plans.iter().map(|p| p.scratch_bytes).collect::<Vec<_>>(),
            plans.iter().map(|p| p.peak_bytes).collect::<Vec<_>>(),
        );
        for (p, slab) in plans.iter().zip(&slabs) {
            let rows = p.rows;
            assert_eq!((p.max_ctx, &p.layout), (ctx, l));
            assert_eq!(p.layout.pairs(), 30 + 1);
            assert_eq!(
                (
                    p.attention.len(),
                    p.dense.iter().filter(|d| d.sequence).count(),
                    p.gather_bytes
                ),
                (30, 142, 44_564_480 * rows)
            );
            // Ten layers of FP32 scores of four heads, their sums, and one
            // selection word per 32 tokens and per 32 blocks, for each row.
            let grown = p.scratch_bytes - slab;
            let scores = 10 * rows * (ctx - KV_CHUNK) * 5;
            assert!(grown >= scores && grown <= scores * 21 / 20, "T{rows} {grown}");
            // The graph keeps one node per kernel and layer at every context.
            let nodes = p.graph.node_io_views();
            for guid in [
                "gaudium_attn_prep",
                "gaudium_qsa_prep",
                "gaudium_qsa_score",
                "gaudium_qsa_select",
                "gaudium_qsa_gather",
            ] {
                assert_eq!(nodes.iter().filter(|n| n.guid == guid).count(), 10, "{guid}");
            }
            let b = bind(p);
            for (name, bytes) in [
                ("rope_c", 128 * ctx * 4),
                ("rope_s", 128 * ctx * 4),
                ("L3_kcache", 256 * KV_CHUNK * 2 * chunks * 2),
                ("L39_vcache", 256 * KV_CHUNK * 2 * chunks * 2),
                ("L3_ikcache", 128 * ctx * 2),
                ("L3_ibcache", 128 * (ctx / 4) * 2),
            ] {
                assert_eq!(b.tensor(name, false).unwrap().bytes(), bytes, "{name}");
                assert_eq!(b.tensor(name, false), b.tensor(name, true), "{name}");
            }
            // The plain row binds the first chunk of the same regions.
            assert_eq!(
                b.plain("L3_kcache", false).unwrap().address(),
                b.tensor("L3_kcache", false).unwrap().address()
            );
            for name in p.attention.keys().filter(|n| n.ends_with("_qsa_dot")) {
                let [a, key, c] = &p.attention[name].operands;
                let [a, key, c] = [a, key, c].map(|t| b.tensor(t, false).unwrap());
                let panels = b.attention(name).unwrap();
                // One tile per 64 score rows and 4096 blocks, in lists of at most 64.
                let tiles = (4 * rows).div_ceil(64) * (ctx / 4).div_ceil(4096);
                if let Some(planes) = p.score_planes(ctx) {
                    assert!(panels.iter().all(|g| g.tile_count() == 1));
                    let height = u64::from(crate::engine::qwen4::direct::planner::INDEX_ROWS);
                    assert_eq!(panels.len() as u64, (4 * rows).div_ceil(height) * u64::from(planes), "T{rows}");
                    assert_eq!(u64::from(planes), ctx / 16_384);
                    let written: u64 = panels.iter().map(|g| g.matrix_spans()[2].1).sum();
                    assert_eq!(written, c.bytes());
                    continue;
                }
                assert_eq!(panels.iter().map(|g| u64::from(g.tile_count())).sum::<u64>(), tiles);
                assert_eq!(panels.len() as u64, tiles.div_ceil(64), "T{rows}");
                let mut at = [a.address(), c.address()];
                for g in &panels {
                    assert!(g.tile_count() <= LIST_TILES);
                    let [m, k, n] = g.dimensions().map(u64::from);
                    assert_eq!((k, n), (128, ctx / 4));
                    assert_eq!(
                        g.matrix_spans(),
                        [
                            (at[0], m * k * 2),
                            (key.address(), key.bytes()),
                            (at[1], m * n * 4)
                        ]
                    );
                    at = [at[0] + m * k * 2, at[1] + m * n * 4];
                }
                // The panels cover every score row exactly once.
                assert_eq!(at, [a.address() + a.bytes(), c.address() + c.bytes()]);
            }
        }
    }
}

// At the longest context the model alone takes 92.9 GiB of the card's 95 GiB.
// An owner of at most eight rows per step returns 2.3 GiB of gather planes.
#[test]
fn a_narrow_owner_reserves_narrow_gather_planes() {
    let spec = spec_35b();
    let wide = RowsPlan::build_ctx(&spec, 8, MAX_CTX).unwrap();
    let [one, eight] =
        [1, 8].map(|rows| RowsPlan::build_ctx_capped(&spec, rows, MAX_CTX, 8).unwrap());
    assert_eq!(one.layout, eight.layout);
    assert_ne!(wide.layout, eight.layout);
    assert_eq!(
        (eight.scratch_bytes, eight.gather_bytes, &eight.activations),
        (wide.scratch_bytes, wide.gather_bytes, &wide.activations)
    );
    let planes = |p: &RowsPlan| p.layout.bytes() - p.layout.gather_offset;
    assert_eq!((planes(&wide), planes(&eight)), (44_564_480 * RING, 44_564_480 * 8));
    assert_eq!(wide.layout.bytes() - eight.layout.bytes(), 44_564_480 * (RING - 8));
    assert_eq!(wide.layout.gather_offset, eight.layout.gather_offset);
    assert_eq!(
        (wide.layout.bytes(), eight.layout.bytes(), eight.scratch_bytes),
        (99_560_164_224, 97_064_553_344, 756_770_048)
    );
    // The eight-row slab and the model fit the card with 3.7 GiB to spare.
    assert!(eight.layout.bytes() + eight.scratch_bytes < (95 << 30) - (3 << 30));
    for (rows, widest) in [(32, 8), (64, 32), (8, 3), (8, 16), (2, 1)] {
        assert!(RowsPlan::build_ctx_capped(&spec, rows, MAX_CTX, widest).is_err());
    }
    let b = bind(&eight);
    let model = hbm().subspan(0, eight.layout.bytes()).unwrap();
    for name in ["L3_kg", "L39_vg"] {
        let plane = b.tensor(name, false).unwrap();
        assert!(model.contains(plane));
        assert!(plane.address() >= model.address() + eight.layout.gather_offset);
    }
}

// The host writes the rows of pictures behind the three tables, and a cursor has two words.
#[test]
fn rows_of_pictures_follow_their_tables_and_every_cursor_has_two_words() {
    let spec = spec_35b();
    let one = RowsPlan::build_ctx(&spec, 8, 8192).unwrap();
    let wide = RowsPlan::build_wide_prompt_ctx(&spec, 512, 8192).unwrap();
    let lanes = RowsPlan::build_batched_ctx(&spec, 4, 8192).unwrap().beside(&one.layout, 4).unwrap();
    for (p, cursors) in [(&one, &["cursor"][..]), (&wide, &["cursor"]), (&lanes, &["s0_cursor", "s3_cursor"])] {
        let b = bind(p);
        for (name, own, more) in [("embed_table", 248_320 * TOKEN_ROW, PLACED_ROWS * TOKEN_ROW), ("rope_c", 8192 * ROPE_ROW, PLACED_SLOTS * ROPE_ROW), ("rope_s", 8192 * ROPE_ROW, PLACED_SLOTS * ROPE_ROW)] {
            let (bank, table) = (b.bank(name).unwrap(), b.table(name).unwrap());
            assert_eq!((bank.address(), bank.bytes(), table.bytes()), (table.address(), own, own + more), "{name}");
            // no other weight lies there
            for (other, _) in p.layout.weights_iter().filter(|(n, _)| *n != name) {
                assert!(!b.bank(other).unwrap().overlaps(table), "{name} {other}");
            }
        }
        for name in cursors {
            let (word, line) = (b.tensor(name, true).unwrap(), b.cursor(name, true).unwrap());
            assert_eq!((word.address(), word.bytes(), line.bytes()), (line.address(), 4, 8), "{name}");
        }
        assert!(b.table("W_lm").is_err() && b.cursor("tokens", false).is_err());
    }
}

#[test]
fn prompt_buffers_keep_every_live_view_disjoint() {
    let spec = spec_35b();
    // One attention layer a section: gather scratch of one layer at a time, with every buffer
    // apart from the others of its section and from what crosses into the next.
    let wide = [(128, 12_288), (128, 266_240), (128, 1_048_576), (256, 4096), (256, 12_288), (256, 36_864), (256, 49_152)];
    for (rows, ctx) in wide {
        let p = RowsPlan::build_wide_prompt_ctx(&spec, rows, ctx).unwrap();
        for (a, b) in [
            ("L3_kg", "L3_vg"),
            ("L3_isc", "L3_iss"),
            ("L3_R_out", "L4_R_out"),
            ("L7_R_out", "L8_R_out"),
            ("L35_R_out", "L36_R_out"),
            ("L1_ple_emb", "L3_qsel"),
            ("L3_kg", "L3_R_out"),
        ] {
            let x = p.activations[a];
            let y = p.activations[b];
            assert!(
                x.offset + x.bytes <= y.offset || y.offset + y.bytes <= x.offset,
                "T{rows} ctx={ctx}: {a} overlaps {b}"
            );
        }
        for region in p.activations.values() {
            assert!(region.offset.checked_add(region.bytes).unwrap() <= p.scratch_bytes);
        }
        assert!(p.scratch_bytes < p.gather_bytes);
        assert!(
            p.scratch_bytes < (3u64 << 30),
            "T{rows} ctx={ctx}: scratch {} exceeded 3 GiB",
            p.scratch_bytes
        );
    }
}

/// A prompt tile writes the state of every layer and the drafter's residuals, and leaves out only
/// what the last layer computes for a next token.
#[test]
fn a_wide_prompt_tile_writes_all_state_and_computes_no_next_token() {
    let spec = spec_35b();
    let wide = graphs::build_q4_direct_prompt_step_graph(&spec, 8192, 2, 256).unwrap();
    let nodes = wide.node_io_views();
    let written: BTreeSet<&str> = nodes.iter().flat_map(|n| &n.outputs)
        .filter(|t| t.persistent && !t.name.contains("_mme_")).map(|t| t.name).collect();
    let mut state = BTreeSet::from(["L1_ps_out".to_owned(), "L1_ps_ck".to_owned()]);
    for l in 0..40 {
        let of: &[&str] = if spec.is_full_attention_layer(l) { &["kcache", "vcache", "ikcache", "ibcache"] } else { &["gs_out", "cs_out"] };
        state.extend(of.iter().map(|n| format!("L{l}_{n}")));
    }
    assert_eq!(written, state.iter().map(String::as_str).collect());
    for tap in graphs::Q4_DRAFT_TAPS {
        assert!(nodes.iter().any(|n| n.outputs.iter().any(|t| t.name == tap)), "{tap}");
    }
    let last: Vec<&str> = nodes.iter().map(|n| n.name).filter(|n| split_layer(n).is_some_and(|(l, _)| l == 39)).collect();
    assert!(!last.is_empty() && !last.iter().any(|n| n.contains("_mw_") || n.contains("softmax")));
    assert!(!nodes.iter().any(|n| n.name.starts_with("F_") || matches!(n.name, "logits_gemm" | "argmax")));
}

#[test]
fn prompt_lifetimes_include_aliased_readers_and_host_access() {
    use super::super::Block;
    let spec = spec_35b();
    let graph = graphs::build_q4_direct_prompt_step_graph(&spec, 4096, 1, 128).unwrap();
    let mut nodes = graph.node_io_views();
    let block = |members| Block { first: 0, last: 0, bytes: 256, members, offset: 0 };
    let mut blocks = [
        block(vec![("L3_kg", 0, 128), ("L23_vg", 128, 128)]),
        block(vec![("L9_R_out", 0, 128)]),
        block(vec![("L1_ple_emb", 0, 128)]),
        block(vec![("x0", 0, 128)]),
    ];
    prompt_lifetimes(&nodes, &mut blocks, 4).unwrap();
    assert_eq!(blocks.map(|b| (b.first, b.last)), [(0, 2), (0, 1), (0, 3), (0, 3)]);
    let graph256 = graphs::build_q4_direct_prompt_step_graph(&spec, 4096, 1, 256).unwrap();
    let nodes256 = graph256.node_io_views();
    let mut blocks256 = [
        block(vec![("L3_kg", 0, 128), ("L23_vg", 128, 128)]),
        block(vec![("L3_R_out", 0, 128)]),
        block(vec![("L1_ple_emb", 0, 128)]),
        block(vec![("x0", 0, 128)]),
    ];
    prompt_lifetimes(&nodes256, &mut blocks256, DRAINED_SECTIONS).unwrap();
    assert_eq!(
        blocks256.map(|b| (b.first, b.last)),
        [(0, 5), (0, 1), (0, 9), (0, 9)]
    );
    assert!(prompt_lifetimes(&nodes, &mut [block(vec![("L2_unknown", 0, 128)])], 4).is_err());
    let mut empty = [block(vec![])];
    assert!(prompt_lifetimes(&nodes, &mut empty, 4).is_err());
    assert!(prompt_lifetimes(&nodes, &mut [], 0).is_err());
    assert!(prompt_lifetimes(&nodes, &mut [], 41).is_err());
    nodes[0].name = "L40_invalid";
    assert!(prompt_lifetimes(&nodes, &mut [], 4).is_err());
}

#[test]
fn a_wide_prompt_plan_refuses_an_unknown_expert_layout_with_an_error() {
    // A wide prompt plan is built before the card is opened: an expert layout the grouped
    // routed MoE has no geometry for must come back as an error, not a panic.
    for (k, ne) in [(4, 256), (8, 128), (10, 512)] {
        let mut spec = spec_35b();
        (spec.experts_per_tok, spec.n_experts) = (k, ne);
        for rows in [128, 256] {
            let err = graphs::build_q4_direct_prompt_step_graph(&spec, 4096, 1, rows).err().unwrap();
            assert!(err.contains(&format!("K={k}, NE={ne}")), "{err}");
            assert!(RowsPlan::build_wide_prompt_ctx(&spec, rows, 4096).is_err());
        }
    }
    // A load asks for a wide tile exactly where its plan can be built, in every weight format.
    use super::super::super::{decode::resolved_fp8_spec, wide_prompt::reads_wide};
    let mut unrouted = spec_35b();
    unrouted.moe_routed = false;
    let fp8 = |dense| (resolved_fp8_spec(dense), true);
    for (spec, wide) in [(spec_35b(), true), fp8(false), fp8(true), (unrouted, false)] {
        assert_eq!(reads_wide(&spec), wide);
        assert_eq!(RowsPlan::build_wide_prompt_ctx(&spec, 256, 8192).is_ok(), wide);
    }
    assert!(graphs::build_q4_direct_prompt_step_graph(&spec_35b(), 4096, 1, 64).is_err());
}

/// A 64-row prompt tile takes no memory at the longest context: its scratch stays below that of
/// the 8-row step every load holds, because only one attention layer's is live at a time.
#[test]
fn a_wide_replay_step_at_the_longest_context_needs_no_scratch_of_its_own() {
    let spec = crate::engine::qwen4::tests::spec_35b();
    let scratch = |rows| {
        let p = RowsPlan::build_replay_ctx(&spec, rows, 1_048_576).unwrap();
        assert_eq!(p.striped_indexer, rows > 8);
        p.scratch_bytes
    };
    let verify = scratch(8);
    assert!(scratch(32) <= verify && scratch(64) <= verify);
}

/// A step that lanes share reads and writes each lane's own tensors where that lane's steps have them.
#[test]
fn a_shared_step_binds_each_slot_to_its_lane() {
    let spec = spec_35b();
    let ctx = 2 * KV_CHUNK;
    let one = RowsPlan::build_replay_ctx(&spec, 64, ctx).unwrap().layout;
    for bad in [(2, 3), (3, 2), (1, 4), (32, 4), (128, 1)] {
        assert!(RowsPlan::build_shared_ctx(&spec, [bad.0; 2], bad.1, ctx, &one).is_err(), "{bad:?}");
    }
    for bad in [[4, 0], [4, 5]] {
        assert!(RowsPlan::build_shared_ctx(&spec, bad, 1, ctx, &one).is_err(), "{bad:?}");
    }
    let own = one.own_bytes();
    // (addresses alone: 64 lanes need more than a card has)
    let all = Arena::hbm(MODEL, 1 << 40).unwrap().backing();
    for (slots, lanes, rows) in [(2, 2, 1), (2, 2, 4), (4, 4, 1), (4, 4, 2), (4, 3, 4), (8, 8, 4), (8, 5, 2), (16, 16, 4), (16, 9, 4), (64, 33, 1), (64, 40, 1)] {
        let shared = RowsPlan::build_shared_ctx(&spec, [slots, lanes], rows, ctx, &one).unwrap();
        // (a slot without a lane has no memory)
        assert_eq!((shared.rows, shared.lanes(), shared.layout.bytes()), (slots * rows, lanes, one.bytes() + (lanes - 1) * own));
        assert_eq!(shared.gathering().len() as u64, 10 * lanes);
        // (its kernels, products and routes are those of a step the engine can lower)
        assert!(crate::engine::qwen4::direct::multi::route_bytes(&shared).unwrap() > 0);
        // the parts of the lanes, with other bytes between them
        let stride = own + 4 * CACHE_LINE;
        let model = all.subspan(0, one.bytes() + lanes * stride).unwrap();
        let parts = Parts::new(model.subspan(one.bytes(), (lanes - 1) * stride + own).unwrap(), lanes, own).unwrap();
        assert_eq!(parts.len(), lanes);
        let alone = RowsPlan::build_replay_ctx(&spec, rows, ctx).unwrap();
        let scratch = all.subspan(1 << 39, shared.scratch_bytes.max(alone.scratch_bytes)).unwrap();
        let bound = shared.bind_lanes(model, parts, scratch).unwrap();
        let mut seen = vec![0; lanes as usize];
        for name in shared.sizes.keys() {
            let Some((j, rest)) = crate::core::lanes::slot_bound(name) else { continue };
            if shared.idle(name) {
                assert!(j as u64 >= lanes);
                // (its scratch, which nothing uses, but no place among the caches)
                assert!(bound.tensor(name, false).map_or(true, |at| !model.overlaps(at)), "{name}");
                continue;
            }
            let part = model.subspan(one.bytes() + j as u64 * stride, own).unwrap();
            assert_eq!(parts.get(j).unwrap(), part);
            if rest == "tokens" {
                // (scratch in either step)
                let at = bound.tensor(name, false).unwrap();
                assert!(at.bytes() == 4 * rows && at.overlaps(scratch) && !model.overlaps(at), "{name}");
                assert!(shared.activations.iter().all(|(n, _)| n == name || !bound.tensor(n, false).unwrap().overlaps(at)), "{name}");
                continue;
            }
            let lane = alone.bind_lane(model, part, scratch, None).unwrap();
            for odd in [false, true] {
                assert_eq!(bound.tensor(name, odd).unwrap(), lane.tensor(of_one_lane(rest), odd).unwrap(), "{name} {odd}");
            }
            seen[j] += 1;
        }
        assert!(seen.iter().all(|&n| n == seen[0] && n > 190), "{seen:?}");
        assert!(parts.get(lanes as usize).is_err());
        assert!(shared.bind_lanes(model, Parts::new(model.subspan(one.bytes(), own).unwrap(), 1, own).unwrap(), scratch).is_err());
    }
    assert!(Parts::new(hbm().subspan(0, 3 * own).unwrap(), 4, own).is_err());
}
