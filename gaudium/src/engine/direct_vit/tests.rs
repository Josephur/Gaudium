use super::*;
use crate::engine::direct_graph::{credits_of, tests::{told, Launches}, COPY_BYTES, CREDITS};
use crate::fp8::f32_to_bf16_rne;
use crate::synapse::recipe_cache::sha256_hex;
use g2cf_exec::{arena::Arena, tpc::Tensor};
use std::cell::RefCell;

/// Every size of a tower with its buffers.
fn sizes(t: &Tower) -> Vec<(Tower, Layout)> {
    let arena = Arena::hbm(0x1001_6000_8000_0000, DirectVit::hbm_bytes(t).unwrap()).unwrap();
    t.sizes().into_iter().zip(Layout::build(arena.backing(), t).unwrap()).collect()
}

/// The buffers of its largest size.
fn layout(t: &Tower) -> Layout {
    sizes(t).pop().unwrap().1
}

/// Every program of a tower, as text: its launches, products, edges and cuts.
fn programs(t: &Tower) -> String {
    sizes(t).iter().map(|(t, l)| programs_of(t, l)).collect()
}

fn programs_of(t: &Tower, l: &Layout) -> String {
    let mode = super::mode(t);
    let mut out = String::new();
    let mut add = |what: &str, build: &dyn Fn(&Bind<'_, '_>, &mut Graph) -> Result<()>| out += &told(kernels::table(t), mode, what, build);
    add("start", &|b, g| first_rows(b, g, t, l));
    match l.head {
        None => add("layer", &|b, g| whole_layer(b, g, t, l)),
        Some(head) => {
            add("front", &|b, g| project_rows(b, g, t, l));
            add("head", &|b, g| attend(b, g, t, l, head, &mut 0));
            add("back", &|b, g| finish_rows(b, g, t, l));
        }
    }
    if let Some(merged) = l.merged {
        add("adapter", &|b, g| adapter(b, g, t, l, merged));
    }
    out
}

/// Every launch of the second layer form meets its kernel's contract, on either firmware.
#[test]
fn a_tower_with_norms_on_both_sides_has_its_programs() {
    for routed in [false, true] {
        let t = Tower { routed, ..sandwich() };
        let all = programs_of(&t, &layout(&t));
        let count = |file: &str| all.matches(file).count();
        let blocks = (t.slots / t.score_rows() * if routed { 1 } else { t.heads }) as usize;
        assert_eq!(["vit_normheads", "vit_softmax", "vit_join", "vit_sandwich", "ga_gelu"].map(count), [3, blocks, 1, 3, 1]);
        assert!(!all.contains("vit_heads") && !all.contains("adapter"));
    }
    // with bounds, the kernels that touch a projection's rows take a table more, and nothing else changes
    for t in [with_slots(2560), with_slots(8192), Tower { routed: true, ..sandwich() }] {
        let [plain, clips] = [false, true].map(|clips| Tower { clips, ..t.clone() });
        let l = layout(&clips);
        let (without, all) = (programs_of(&plain, &layout(&plain)), programs_of(&clips, &l));
        assert_eq!((all.matches("_clip_").count(), without.matches("_clip_").count()), (3 + 1 + 3 + 1, 0));
        assert_eq!(all.lines().count(), without.lines().count());
        let table = l.live.bounds.unwrap();
        assert_eq!(all.matches(&format!("{:?}", Tensor::dense(table, &[BOUNDS]).unwrap())).count(), 7, "every launch of the layer");
        assert_eq!(l.layers[1].bounds.unwrap().address() - l.layers[1].block.address(), table.address() - l.live.block.address());
        assert!(l.layers.iter().all(|w| w.block.contains(w.bounds.unwrap())));
    }
    assert!(DirectVit::hbm_bytes(&Tower { clips: true, ..towers()[0].clone() }).is_err());
    // the exact form of GELU has no gated kernel
    assert!(DirectVit::hbm_bytes(&Tower { gelu_tanh: false, ..sandwich() }).is_err());
    assert!(DirectVit::hbm_bytes(&Tower { turns: 5, ..sandwich() }).is_err());
}

/// Every kernel finds its bounds where the load wrote them.
#[test]
fn a_table_holds_the_bounds_of_a_layer_and_of_the_rows_behind_it() {
    let pair = |v: f32| [-v, v];
    let b = Bounds { heads_in: pair(1.0), heads: [2.0, 3.0, 4.0].map(pair), out: [5.0, 6.0].map(pair), mlp_in: pair(7.0), gate: pair(8.0), up: pair(9.0), down: [10.0, 11.0].map(pair) };
    let read = |table: Vec<u8>, i: u32| [0, 4].map(|at| f32::from_le_bytes(table[8 * i as usize + at..][..4].try_into().unwrap()));
    let next = Bounds { heads_in: pair(12.0), ..b };
    let of = |i| read(load::bounds_table(Some(&b), Some(&next)).unwrap(), i);
    assert_eq!([0, 1, 2].map(of), b.heads);
    assert_eq!([of(PAIR_JOINED), of(PAIR_ATTENDED), of(PAIR_ATTENDED + 1)], [b.out[0], b.out[1], b.mlp_in]);
    assert_eq!([of(PAIR_GATE), of(PAIR_GATE + 1), of(PAIR_GATE + 2)], [b.gate, b.up, b.down[0]]);
    assert_eq!([of(PAIR_DOWN), of(PAIR_DOWN + 1)], [b.down[1], next.heads_in]);
    // in front of the first layer: no output, and the first layer's input
    let first = |i| read(load::bounds_table(None, Some(&b)).unwrap(), i);
    assert_eq!([first(PAIR_DOWN), first(PAIR_DOWN + 1)], [pair(0.0), b.heads_in]);
    assert_eq!(load::bounds_table(Some(&b), None).unwrap().len() as u64, layout(&Tower { clips: true, ..sandwich() }).live.bounds.unwrap().bytes());
    assert!(load::bounds_table(Some(&Bounds { gate: [0.5, 1.0], ..b }), None).is_err());
}

#[test]
fn rows_come_back_from_lane_order() {
    let row: Vec<f32> = (0..256).map(|v| v as f32).collect();
    let mut bytes = vec![0; 1024];
    load::lanes(&row, &mut bytes);
    let lanes: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
    assert_ne!(lanes, row);
    assert!(load::channels(&lanes).eq(row.iter().map(|&v| f32_to_bf16_rne(v))));
}

/// The programs of the towers that were qualified on the card. A change here needs that again.
#[test]
fn qualified_towers_keep_their_programs() {
    let all: Vec<String> = towers().iter().flat_map(|t| [false, true].map(|routed| programs(&Tower { routed, ..t.clone() }))).collect();
    let digest = |p: &String| sha256_hex(p.as_bytes())[..16].to_string();
    assert_eq!(all.iter().map(digest).collect::<Vec<_>>(), ["90b522648b1fb23c", "be0b95abcf672fe0", "2a31ba9d56fbb0b3", "4dabc74c3e735cdb"]);
    // the tower of Gemma 4 E2B and E4B
    let clipped = Tower { width: 768, heads: 12, head_dim: 64, mlp: 3072, whole: vec![true; 16], clips: true, slots: 2560, ..sandwich() };
    assert_eq!(digest(&programs(&clipped)), "e399c6967254a01f");
}

/// Two towers of different shape: windows and exact GELU, and neither.
fn towers() -> [Tower; 2] {
    let a = Tower {
        form: Form::PreNorm,
        width: 1536,
        heads: 16,
        head_dim: 96,
        turns: 1,
        mlp: 8960,
        whole: (0..5).map(|i| i == 3).collect(),
        eps: 1e-5,
        gelu_tanh: false,
        clips: false,
        slots: 4096,
        merge: 4,
        adapter: vec![6144, 4096, 4096, 6656],
        adapter_tanh: false,
        taps: vec![],
        activations: 2,
        routed: false,
    };
    let b = Tower {
        width: 1152,
        head_dim: 72,
        mlp: 4304,
        whole: vec![true; 3],
        gelu_tanh: true,
        slots: 8192,
        adapter: vec![4608, 4608, 5120],
        activations: 1,
        ..a.clone()
    };
    [a, b]
}

/// A tower with norms on both sides, a gated MLP and no adapter.
pub(super) fn sandwich() -> Tower {
    Tower { form: Form::Sandwich, turns: 2, eps: 1e-6, slots: 4096, merge: 9, adapter: vec![], activations: 0, ..towers()[1].clone() }
}

/// [`sandwich`] for `slots`.
pub(super) fn with_slots(slots: u32) -> Tower {
    Tower { slots, ..sandwich() }
}

/// A layer on row loops is a few commands, for slots close to the image.
#[test]
fn row_loops_need_few_commands() {
    let tiles = |t: &Tower| -> u32 {
        let l = layout(t);
        let mut g = Graph::default();
        let all = Launches { table: kernels::table(t), all: RefCell::default() };
        whole_layer(&Bind::Host(&all), &mut g, t, &l).unwrap();
        g.nodes.iter().map(|n| match &n.op {
            Operation::Gemm(g) => g.tile_count(),
            Operation::Fp32(g) => g.tile_count(),
            _ => 0,
        }).sum()
    };
    assert_eq!(tiles(&with_slots(2560)), 67);
    // more keys than a loop takes leave the attention, and it alone, on tiles
    assert_eq!(tiles(&with_slots(8192)), 6256);
    let slots = |merge| [1, 2520, 2561, 1 << 20].map(|patches| Tower::slots_for(patches, merge, false));
    assert_eq!((slots(1), slots(4)), ([1024, 2560, 3072, 8192], [1024, 3072, 3072, 8192]));
    for bad in [with_slots(512), with_slots(2600), Tower { slots: 2560, ..towers()[0].clone() }] {
        assert!(DirectVit::hbm_bytes(&bad).is_err());
    }
}

/// Every program of the row loops meets its kernels' contracts.
#[test]
fn row_loops_have_their_programs() {
    for t in towers().into_iter().chain([with_slots(2560)]) {
        let all = programs(&t);
        // a whole head at a time, its softmax and the join in the forms for that
        let small = t.sizes().iter().filter(|t| t.whole_heads()).count();
        assert_eq!((all.matches("vit_softmax_held").count(), all.matches("vit_join_wide").count()), (small * t.heads as usize, small));
    }
}

/// A small image runs on programs for few slots, beside the weights and uploads of the largest.
#[test]
fn every_size_shares_the_weights_and_what_the_host_writes() {
    let slots = |t: &Tower| t.sizes().iter().map(|t| t.slots).collect::<Vec<_>>();
    assert_eq!((slots(&with_slots(2560)), slots(&with_slots(8192))), (vec![1024, 2048, 2560], vec![1024, 2048, 4096, 8192]));
    assert_eq!((slots(&with_slots(1024)), slots(&Tower { routed: true, ..sandwich() })), (vec![1024], vec![4096]));
    for t in [with_slots(2560), towers()[0].clone()] {
        let all = sizes(&t);
        let whole = &all.last().unwrap().1;
        let shared = |l: &Layout| [l.input, l.turn, l.no_turn, l.zero_rows, l.ranges, l.whole, l.windows].into_iter().chain(l.merged).collect::<Vec<_>>();
        for (size, l) in &all {
            for (own, all) in shared(l).into_iter().zip(shared(whole)) {
                assert_eq!((own.address(), own.bytes() * u64::from(t.slots)), (all.address(), all.bytes() * u64::from(size.slots)));
            }
            assert_eq!((l.live.block, l.layers[1].block), (whole.live.block, whole.layers[1].block));
            // no scratch of any size lies on what the sizes share, or on a weight
            let r = &l.rows;
            let scratch = [l.stream, r.stream[1], l.h, r.h2, l.mixed, r.joined, r.attended, r.up, r.active, r.down];
            for s in scratch.into_iter().chain(l.scores).chain(l.weights).chain(l.heads).chain(r.flat).chain(r.gate).chain(l.adapter.iter().flat_map(|a| [a.out, a.active])) {
                assert!(shared(whole).iter().chain([&l.live.block, &l.zero_bias]).chain(l.layers.iter().map(|w| &w.block)).all(|b| !s.overlaps(*b)));
            }
        }
    }
}

#[test]
fn heads_keep_every_element_and_pairs_lie_side_by_side() {
    for t in towers().into_iter().chain([sandwich()]) {
        let (hd, part) = (t.head_dim as usize, (t.head_dim / t.turns) as usize);
        let mut seen = vec![false; (t.heads * LANES) as usize];
        for c in 0..t.heads as usize * hd {
            let at = load::column(c, &t);
            assert!(!std::mem::replace(&mut seen[at], true));
            assert_eq!(at / LANES as usize, c / hd);
            if c % hd % part < part / 2 {
                assert_eq!(load::column(c + part / 2, &t), at + 1);
            }
        }
    }
}

#[test]
fn stored_weights_keep_their_products() {
    let mut t = towers()[0].clone();
    (t.width, t.heads, t.head_dim) = (128, 2, 6);
    let value = |o: usize, i: usize| f32_to_bf16_rne((o * 200 + i) as f32);
    let make = |outputs: usize, inputs: usize| {
        let w = (0..outputs).flat_map(|o| (0..inputs).map(move |i| value(o, i))).collect();
        Projection::new(w, inputs, Vec::new()).unwrap()
    };
    let at = |b: &[u8], i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    t.routed = true;
    let stored = load::to_heads(&make(12, 128), &t).unwrap();
    for (o, i) in [(0, 0), (4, 7), (11, 127)] {
        assert_eq!(at(&stored, i * 256 + load::column(o, &t)), value(o, i));
    }
    let stored = load::from_heads(&make(128, 12), &t).unwrap();
    for (o, i) in [(0, 0), (4, 7), (127, 11)] {
        assert_eq!(at(&stored, load::column(i, &t) * 128 + o), value(o, i));
    }
    // a long reduction is a panel, with its inputs together
    let long = load::stored(&make(3, 4096), &t, [4096, 512]).unwrap();
    assert_eq!(at(&long, 2 * 4096 + 9), value(2, 9));
    assert_eq!(at(&long, 3 * 4096), 0);
    // and every reduction of row loops is one
    let short = load::stored(&make(3, 128), &Tower { routed: false, ..t.clone() }, [128, 256]).unwrap();
    assert_eq!((at(&short, 2 * 128 + 9), at(&short, 3 * 128)), (value(2, 9), 0));
    assert!(load::stored(&make(3, 4096), &t, [2048, 512]).is_err());
    assert!(load::to_heads(&make(11, 128), &t).is_err());
    assert!(Projection::new(vec![0; 6], 4, Vec::new()).is_err());
}

#[test]
fn accesses_to_one_buffer_run_in_order() {
    let t = &towers()[0];
    let arena = Arena::hbm(0x1001_6000_8000_0000, 1 << 30).unwrap();
    let l = |at: u64| arena.backing().subspan(at << 24, 1 << 24).unwrap();
    let (w, x) = (l(0), l(1));
    let slots = [l(2), l(3)];
    let mut g = Graph::default();
    // write, read, write again, twice over two slots
    for i in 0..4 {
        project(&mut g, t, [512, t.width, 1024], x, w, rows_of(slots[i % 2], 1024, 2, 0, 512).unwrap()).unwrap();
        let from = rows_of(slots[i % 2], 1024, 2, 0, 512).unwrap();
        project(&mut g, t, [512, 1024, 512], from, w, l(4 + i as u64)).unwrap();
    }
    let after: Vec<_> = g.nodes.iter().map(|n| n.after.clone()).collect();
    // each read waits for its write, each rewrite for the last read, and slots stay independent
    assert_eq!(after, [vec![], vec![0], vec![], vec![2], vec![1], vec![4], vec![3], vec![6]]);
}

#[test]
fn every_tower_has_a_layout_and_admissible_products() {
    let tiles = towers().into_iter().chain([sandwich()]).map(|t| Tower { routed: true, ..t });
    let tall = towers().into_iter().flat_map(|t| [1024, 3072, 8192].map(|slots| Tower { slots, ..t.clone() }));
    let loops = [1024, 2560, 4096, 8192].map(with_slots).into_iter().chain(tall);
    for t in tiles.chain(loops) {
        let routed = t.routed;
        let bytes = DirectVit::hbm_bytes(&t).unwrap();
        let [weights, scratch] = DirectVit::hbm_split(&t).unwrap();
        assert_eq!(weights + scratch, bytes);
        let arena = Arena::hbm(0x1001_6000_8000_0000, bytes).unwrap();
        let l = Layout::build(arena.backing(), &t).unwrap().pop().unwrap();
        // every layer's weights are copied whole to where the layer program reads them
        for layer in &l.layers {
            let nodes = copies(layer.block, l.live.block).unwrap();
            assert_eq!(nodes.len() as u64, layer.block.bytes().div_ceil(COPY_BYTES));
            for (from, to) in [(layer.next[0], l.live.next[0]), (layer.qkv[0].0, l.live.qkv[0].0), (layer.down.1, l.live.down.1)] {
                assert_eq!(from.address() - layer.block.address(), to.address() - l.live.block.address());
            }
        }
        assert!(copies(l.whole, l.live.block).is_err());
        let mut g = Graph::default();
        let wide = t.heads * LANES;
        let (w, r) = (&l.live, &l.rows);
        assert_eq!(r.n, if routed { BLOCK_ROWS } else { t.slots });
        project(&mut g, &t, [r.n, t.width, wide], r.h, w.qkv[0].0, r.flat[0]).unwrap();
        project(&mut g, &t, [r.n, wide, t.width], r.joined, w.out.0, r.attended).unwrap();
        project(&mut g, &t, [r.n, t.width, t.inner()], r.h2, w.up, r.up).unwrap();
        project(&mut g, &t, [r.n, t.inner(), t.width], r.active, w.down.0, r.down).unwrap();
        for (i, a) in l.adapter.iter().enumerate() {
            let [k, out] = t.adapter_step(i);
            project(&mut g, &t, [t.tokens(), k, out], l.merged.unwrap().subspan(0, u64::from(t.tokens() * k) * 2).unwrap(), a.weight, a.out).unwrap();
        }
        // a step of a program holds fewer than 128 tiles
        for node in &g.nodes {
            let Operation::Gemm(op) = &node.op else { panic!("not a product") };
            assert!(op.tile_count() <= 64, "{:?}: {} tiles", op.dimensions(), op.tile_count());
        }
        let (n, score) = (t.slots, t.score_rows());
        let [queries, all_keys, _, mixed] = l.head.unwrap_or([l.heads[0], l.heads[1], l.heads[2], l.mixed]);
        let q = rows_of(queries, LANES, 2, 0, score).unwrap();
        let keys = rows_of(all_keys, LANES, 2, 0, n).unwrap();
        let to = Fp32Matrix::new(l.scores[0].address(), l.scores[0].bytes(), n);
        let scores = Fp32Gemm::new(score, LANES, n, BLayout::Nk, bf(q, LANES), bf(keys, LANES), to).unwrap();
        assert!(scores.tile_count() <= 64);
        assert!(routed || scores.with_row_loop().is_some() == (n <= 4096));
        let out = rows_of(mixed, LANES, t.mixed_bytes(), 0, score).unwrap();
        weigh(&mut g, &t, score, l.weights[0], keys, out).unwrap();
        // the buffers a layer works on are all distinct
        let mut all = vec![l.stream, r.stream[1], l.input, l.h, r.h2, r.flat[0], l.heads[2], l.mixed, r.up, r.active, l.scores[2], l.weights[2]];
        all.extend(l.merged.into_iter().chain(r.gate));
        if routed {
            all.extend([r.h, r.next_h, r.turn, r.stream[0], r.stream[2], r.mixed, queries, mixed]);
            all.extend(r.heads);
        }
        for (i, a) in all.iter().enumerate() {
            assert!(a.address().is_multiple_of(128) && all[..i].iter().all(|b| !a.overlaps(*b)));
        }
    }
    let mut odd = towers()[0].clone();
    odd.slots = 4000;
    assert!(DirectVit::hbm_bytes(&odd).is_err());
    assert_eq!([1, 4097, 1 << 20].map(|patches| Tower::slots_for(patches, 4, true)), [4096, 8192, 8192]);
}

/// The copies of all blocks move every element of every head once, and the work of a layer runs
/// between its copies.
#[test]
fn blocks_of_rows_cover_every_head_once() {
    let t = Tower { routed: true, ..towers()[1].clone() };
    let l = layout(&t);
    let (whole, block) = (l.heads[0], l.rows.heads[0]);
    let mut bytes = 0;
    for i in 0..t.slots / BLOCK_ROWS {
        for out in [false, true] {
            let node = block_of(whole, block, [BLOCK_ROWS, t.slots, t.heads, i], out).unwrap();
            let Operation::Edma(op) = &node.op else { panic!("not a copy") };
            bytes += op.bytes();
        }
    }
    assert_eq!(bytes, 2 * whole.bytes());
    assert!(block_of(whole, block, [BLOCK_ROWS, t.slots, t.heads, t.slots / BLOCK_ROWS], false).is_err());

    let stage = |by_rows| Stage { moves: vec![100, 101, 102, 103], run: vec![1, 2], pieces: 3, by_rows };
    let order = |s: Stage<i32>, patches| s.sequence(patches).into_iter().copied().collect::<Vec<_>>();
    assert_eq!(order(stage(true), 3072), [100, 1, 2, 101, 1, 2, 102, 1, 2, 103]);
    assert_eq!(order(stage(true), 1025), [100, 1, 2, 101, 1, 2, 102], "a block without patches is left out");
    assert_eq!(order(stage(false), 1), [100, 1, 2, 101, 1, 2, 102, 1, 2, 103]);
    assert_eq!(order(Stage { moves: vec![], run: vec![7], pieces: 1, by_rows: false }, 1), [7]);
}

#[test]
fn images_share_a_run_without_sharing_keys() {
    let split = |sizes: &[usize]| runs(sizes, 100).unwrap();
    assert_eq!(split(&[60, 40, 1]), [0..2, 2..3]);
    assert_eq!(split(&[60, 41, 59]), [0..1, 1..3]);
    assert_eq!(split(&[]), Vec::<std::ops::Range<usize>>::new());
    assert!(runs(&[101], 100).is_err() && runs(&[0], 100).is_err());
    let mut r = Ranges::new(8);
    r.push(3);
    r.push(2);
    let want = [[0, 3], [0, 3], [0, 3], [3, 5], [3, 5], [0, 1], [0, 1], [0, 1]];
    let want: Vec<u8> = want.as_flattened().iter().flat_map(|v: &i32| v.to_le_bytes()).collect();
    assert_eq!(r.bytes(8).unwrap(), want);
    let mut long = Ranges::new(4);
    long.push(5);
    assert!(long.bytes(4).is_err());
}

/// A session that takes no tiled windows gets the same graph in programs that write every byte
/// once and stay below a completion group's credits.
#[test]
fn a_cut_graph_runs_every_node_once_in_order() {
    let t = &Tower { routed: true, ..towers()[0].clone() };
    let arena = Arena::hbm(0x1001_6000_8000_0000, 1 << 30).unwrap();
    let l = |at: u64| arena.backing().subspan(at << 24, 1 << 24).unwrap();
    let (w, x) = (l(0), l(1));
    let mut g = Graph::default();
    for i in 0..40u64 {
        let slot = rows_of(l(2 + i % 3), 1024, 2, 0, 512).unwrap();
        project(&mut g, t, [512, t.width, 1024], x, w, slot).unwrap();
        project(&mut g, t, [512, 1024, 512], slot, w, l(5 + i)).unwrap();
    }
    let (mut from, mut programs) = (0, 0);
    while from < g.nodes.len() {
        let end = g.cut(from);
        assert!(end > from);
        let nodes = &g.nodes[from..end];
        assert!(nodes.iter().map(|n| credits_of(&n.op)).sum::<u32>() <= CREDITS);
        let writes: Vec<Span> = g.seen.iter().filter(|a| a.2 && (from..end).contains(&a.0)).map(|a| a.1).collect();
        for (i, a) in writes.iter().enumerate() {
            assert!(writes[..i].iter().all(|b| !a.overlaps(*b)));
        }
        // the slots hold three rounds
        assert!(end - from <= 6);
        (from, programs) = (end, programs + 1);
    }
    assert_eq!((from, programs), (80, 14));
}

/// A read of a whole buffer does not share a program with only some of its writers.
#[test]
fn a_cut_leaves_no_read_partly_written() {
    let t = &Tower { routed: true, ..towers()[0].clone() };
    let arena = Arena::hbm(0x1001_6000_8000_0000, 1 << 30).unwrap();
    let l = |at: u64| arena.backing().subspan(at << 25, 1 << 25).unwrap();
    let mut g = Graph::default();
    let whole = rows_of(l(2), 1024, 2, 0, 4096).unwrap();
    for i in 0..8 {
        let (to, x) = (rows_of(whole, 1024, 2, i * 512, 512).unwrap(), rows_of(l(1), t.width, 2, 0, 512).unwrap());
        project(&mut g, t, [512, t.width, 1024], x, l(0), to).unwrap();
    }
    let writers = g.nodes.iter().map(|n| credits_of(&n.op)).sum::<u32>();
    let op = g.nodes[0].op.clone();
    g.push(op, &[whole], &[l(3)]);
    assert!(writers < CREDITS);
    assert_eq!(g.cut(0), 9, "all writers and the reader");
    assert_eq!(g.cut(3), 8, "the reader waits for the next program");
    assert_eq!(g.cut(8), 9);
}
