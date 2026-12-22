use super::*;
use crate::fp8::f32_to_bf16_rne;
use g2cf_exec::arena::Arena;

/// Two towers of different shape: windows and exact GELU, and neither.
fn towers() -> [Tower; 2] {
    let a = Tower {
        width: 1536,
        heads: 16,
        head_dim: 96,
        mlp: 8960,
        whole: (0..5).map(|i| i == 3).collect(),
        eps: 1e-5,
        gelu_tanh: false,
        slots: 4096,
        merge: 4,
        adapter: vec![6144, 4096, 4096, 6656],
        adapter_tanh: false,
        activations: 2,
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

#[test]
fn heads_keep_every_element_and_pairs_lie_side_by_side() {
    for t in towers() {
        let hd = t.head_dim as usize;
        let mut seen = vec![false; (t.heads * LANES) as usize];
        for c in 0..t.heads as usize * hd {
            let at = load::column(c, hd);
            assert!(!std::mem::replace(&mut seen[at], true));
            assert_eq!(at / LANES as usize, c / hd);
            if c % hd < hd / 2 {
                assert_eq!(load::column(c + hd / 2, hd), at + 1);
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
    let stored = load::to_heads(&make(12, 128), &t).unwrap();
    for (o, i) in [(0, 0), (4, 7), (11, 127)] {
        assert_eq!(at(&stored, i * 256 + load::column(o, 6)), value(o, i));
    }
    let stored = load::from_heads(&make(128, 12), &t).unwrap();
    for (o, i) in [(0, 0), (4, 7), (127, 11)] {
        assert_eq!(at(&stored, load::column(i, 6) * 128 + o), value(o, i));
    }
    // a long reduction is a panel, with its inputs together
    let long = load::stored(&make(3, 4096), 4096, 512).unwrap();
    assert_eq!(at(&long, 2 * 4096 + 9), value(2, 9));
    assert_eq!(at(&long, 3 * 4096), 0);
    assert!(load::stored(&make(3, 4096), 2048, 512).is_err());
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
        g.project([512, t.width, 1024], x, w, rows_of(slots[i % 2], 1024, 2, 0, 512).unwrap()).unwrap();
        let from = rows_of(slots[i % 2], 1024, 2, 0, 512).unwrap();
        g.project([512, 1024, 512], from, w, l(4 + i as u64)).unwrap();
    }
    let after: Vec<_> = g.nodes.iter().map(|n| n.after.clone()).collect();
    // each read waits for its write, each rewrite for the last read, and slots stay independent
    assert_eq!(after, [vec![], vec![0], vec![], vec![2], vec![1], vec![4], vec![3], vec![6]]);
}

#[test]
fn both_towers_have_a_layout_and_admissible_products() {
    for t in towers() {
        let bytes = DirectVit::hbm_bytes(&t).unwrap();
        let [weights, scratch] = DirectVit::hbm_split(&t).unwrap();
        assert_eq!(weights + scratch, bytes);
        let arena = Arena::hbm(0x1001_6000_8000_0000, bytes).unwrap();
        let l = Layout::build(arena.backing(), &t).unwrap();
        // every layer's weights are copied whole to where the layer program reads them
        for layer in &l.layers {
            let nodes = copies(layer.block, l.live.block).unwrap();
            assert_eq!(nodes.len() as u64, layer.block.bytes().div_ceil(COPY_BYTES));
            for (from, to) in [(layer.next[1], l.live.next[1]), (layer.qkv[0].0, l.live.qkv[0].0), (layer.down.1, l.live.down.1)] {
                assert_eq!(from.address() - layer.block.address(), to.address() - l.live.block.address());
            }
        }
        assert!(copies(l.whole, l.live.block).is_err());
        let mut g = Graph::default();
        let (n, wide) = (t.slots, t.heads * LANES);
        let w = &l.live;
        g.project([n, t.width, wide], l.h, w.qkv[0].0, l.flat[0]).unwrap();
        g.project([n, wide, t.width], l.joined, w.out.0, l.attended).unwrap();
        g.project([n, t.width, t.inner()], l.h2, w.up.0, l.up).unwrap();
        g.project([n, t.inner(), t.width], l.active, w.down.0, l.down).unwrap();
        for (i, a) in l.adapter.iter().enumerate() {
            let [k, out] = t.adapter_step(i);
            g.project([t.tokens(), k, out], l.merged.subspan(0, u64::from(t.tokens() * k) * 2).unwrap(), a.weight, a.out).unwrap();
        }
        // a step of a program holds fewer than 128 tiles
        for node in &g.nodes {
            let Operation::Gemm(op) = &node.op else { panic!("not a product") };
            assert!(op.tile_count() <= 64, "{:?}: {} tiles", op.dimensions(), op.tile_count());
        }
        let q = rows_of(l.heads[0], LANES, 2, 0, SCORE_ROWS).unwrap();
        let keys = rows_of(l.heads[1], LANES, 2, 0, n).unwrap();
        let to = Fp32Matrix::new(l.scores[0].address(), l.scores[0].bytes(), n);
        let scores = Fp32Gemm::new(SCORE_ROWS, LANES, n, BLayout::Nk, bf(q, LANES), bf(keys, LANES), to).unwrap();
        assert!(scores.tile_count() <= 64);
        let out = rows_of(l.mixed, LANES, 2, 0, SCORE_ROWS).unwrap();
        Gemm::bf16(SCORE_ROWS, n, LANES, bf(l.weights[0], n), bf(keys, LANES), bf(out, LANES)).unwrap();
        // the buffers a layer works on are all distinct
        let all = [l.stream[0], l.stream[1], l.input, l.h, l.h2, l.flat[0], l.heads[2], l.mixed, l.up, l.active, l.scores[2], l.weights[2], l.merged];
        for (i, a) in all.iter().enumerate() {
            assert!(a.address().is_multiple_of(128) && all[..i].iter().all(|b| !a.overlaps(*b)));
        }
    }
    let mut odd = towers()[0].clone();
    odd.slots = 4000;
    assert!(DirectVit::hbm_bytes(&odd).is_err());
    assert_eq!((Tower::slots_for(1), Tower::slots_for(4097), Tower::slots_for(1 << 20)), (4096, 8192, 8192));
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
