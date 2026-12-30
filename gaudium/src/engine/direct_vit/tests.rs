//! Tests of the vision encoder's layouts and programs.

use super::*;
use crate::engine::direct_graph::{tests::{told, Launches}, COPY_BYTES};
use crate::fp8::f32_to_bf16_rne;
use crate::synapse::recipe_cache::sha256_hex;
use g2cf_exec::{arena::Arena, tpc::Tensor};
use std::cell::RefCell;

/// Every size of a tower with its buffers.
fn sizes(t: &Tower) -> Vec<(Tower, Layout)> {
    let arena = Arena::hbm(0x1001_6000_8000_0000, DirectVit::hbm_bytes(t).unwrap()).unwrap();
    t.sizes().into_iter().zip(Layout::build(arena.backing(), None, t, Hold::Own).unwrap()).collect()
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
    let mut out = String::new();
    let mut add = |what: &str, build: &dyn Fn(&Bind<'_, '_>, &mut Graph) -> Result<()>| out += &told(kernels::table(t), what, build);
    add("start", &|b, g| first_rows(b, g, t, l));
    add("front", &|b, g| project_rows(b, g, t, l));
    add("attention", &|b, g| attention(b, g, t, l));
    add("behind", &|b, g| finish_rows(b, g, t, l));
    if let Some(merged) = l.merged {
        add("adapter", &|b, g| adapter(b, g, t, l, merged));
    }
    out
}

/// Every launch of the second layer form meets its kernel's contract.
#[test]
fn a_tower_with_norms_on_both_sides_has_its_programs() {
    let t = sandwich();
    let all = programs_of(&t, &layout(&t));
    let count = |file: &str| all.matches(file).count();
    let blocks = (t.slots / t.score_rows() * t.heads) as usize;
    assert_eq!(["vit_normheads", "vit_softmax", "vit_join", "vit_sandwich", "vit_gated_gelu"].map(count), [3, blocks, 1, 3, 1]);
    assert!(!all.contains("vit_heads") && !all.contains("adapter"));
    // with bounds, the kernels that touch a projection's rows take a table more, and nothing else changes
    for t in [with_slots(2560), with_slots(8192)] {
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
    // the tower of Gemma 4 E2B and E4B
    let clipped = Tower { width: 768, heads: 12, head_dim: 64, mlp: 3072, whole: vec![true; 16], clips: true, slots: 2560, ..sandwich() };
    let [a, b] = towers();
    let digest = |t| sha256_hex(programs(&t).as_bytes())[..16].to_string();
    assert_eq!([a, b, clipped].map(digest), ["c637e35e80635a7a", "b3b855f5fa628168", "8eaecbc186d7a862"]);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    assert_eq!([4096, 8188].map(|n| digest(crate::engine::inkling2::direct::image::tests::inkling(n))), ["a770dc06093d6024", "5c661e2a294619e4"]);
    // the same tower with its largest buffers in the workspace it borrows
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let t = crate::engine::inkling2::direct::image::tests::inkling(4096);
        let [weights, inputs, work] = DirectVit::hbm_parts(&t, Hold::Lent).unwrap();
        let at = |base, bytes| Arena::hbm(base, bytes).unwrap().backing();
        let lent = Layout::build(at(0x1001_6000_8000_0000, weights + inputs), Some(at(0x1001_6004_8000_0000, work)), &t, Hold::Lent).unwrap();
        let all: String = t.sizes().iter().zip(&lent).map(|(t, l)| programs_of(t, l)).collect();
        assert_eq!(sha256_hex(all.as_bytes())[..16], *"4e23ed88dd52bebb");
    }
}

/// Two towers of different shape: windows and exact GELU, and neither.
pub(super) fn towers() -> [Tower; 2] {
    let a = Tower {
        form: Form::PreNorm,
        width: 1536,
        heads: 16,
        head_dim: 96,
        turns: 1,
        mlp: 8960,
        whole: (0..5).map(|i| i == 3).collect(),
        eps: 1e-5,
        last_norm: true,
        lead: 0,
        gelu_tanh: false,
        clips: false,
        slots: 4096,
        merge: 4,
        adapter: vec![6144, 4096, 4096, 6656],
        adapter_tanh: false,
        taps: vec![],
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
        let all = Launches { table: kernels::table(t), all: RefCell::default() };
        // three programs: what one of them writes may lie on what another one did
        let parts = [project_rows, attention, finish_rows].map(|part| {
            let mut g = Graph::default();
            part(&Bind::Host(&all), &mut g, t, &l).unwrap();
            g.nodes
        });
        parts.iter().flatten().map(|n| match &n.op {
            Operation::Gemm(g) => g.tile_count(),
            Operation::Fp32(g) => g.tile_count(),
            _ => 0,
        }).sum()
    };
    // more keys than a loop takes leave the attention, and it alone, on tiles
    assert_eq!([2560, 8192].map(|slots| tiles(&with_slots(slots))), [102, 736]);
    let slots = |merge| [1, 2520, 2561, 1 << 20].map(|patches| Tower::slots_for(patches, merge));
    assert_eq!((slots(1), slots(4)), ([1024, 2560, 3072, 8192], [1024, 3072, 3072, 8192]));
    // past a loop's keys the slots are whole score blocks
    assert_eq!([4096, 4097, 4608, 5121].map(|patches| Tower::slots_for(patches, 1)), [4096, 5120, 5120, 6144]);
    for bad in [with_slots(512), with_slots(2600), with_slots(4608), Tower { slots: 2560, ..towers()[0].clone() }] {
        assert!(DirectVit::hbm_bytes(&bad).is_err());
    }
}

/// A program writes the bytes of a buffer again only where it was declared, and then all that an earlier
/// operation read or wrote there: the card's session refuses it otherwise.
#[test]
fn a_program_rewrites_declared_buffers_and_whole_views_alone() {
    let clipped = Tower { clips: true, ..with_slots(2560) };
    // (every tower for pictures between the sizes too)
    let between = [2100, 4097, 4608, 5000, 6656, 7700]
        .into_iter()
        .flat_map(|patches| towers().into_iter().map(move |t| Tower { slots: Tower::slots_for(patches, t.merge), ..t }));
    // (one without a norm behind its layers, and with a row in front of each image's patches)
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let between = between.chain([1000, 4092, 4096, 8188].map(crate::engine::inkling2::direct::image::tests::inkling));
    for t in towers().into_iter().chain([with_slots(2560), with_slots(5120), with_slots(8192), clipped]).chain(between) {
        for (t, l) in sizes(&t) {
            let all = Launches { table: kernels::table(&t), all: RefCell::default() };
            let parts: [(_, fn(&Bind<'_, '_>, &mut Graph, &Tower, &Layout) -> Result<()>); 4] =
                [(vec![], first_rows), (vec![], project_rows), (l.slots(), attention), (vec![l.stream], finish_rows)];
            for (i, (again, part)) in parts.into_iter().enumerate() {
                let mut g = Graph::default();
                part(&Bind::Host(&all), &mut g, &t, &l).unwrap();
                for (at, &(node, to, _)) in g.seen.iter().enumerate().filter(|(_, s)| s.2) {
                    for &(_, before, _) in g.seen[..at].iter().filter(|s| s.0 != node && s.1.overlaps(to)) {
                        assert!(to.contains(before) && again.iter().any(|a| a.contains(to)), "{} slots, program {i}, node {node}", t.slots);
                    }
                }
            }
        }
    }
}

/// A small image runs on programs for few slots, beside the weights and uploads of the largest.
#[test]
fn every_size_shares_the_weights_and_what_the_host_writes() {
    let slots = |t: &Tower| t.sizes().iter().map(|t| t.slots).collect::<Vec<_>>();
    assert_eq!((slots(&with_slots(2560)), slots(&with_slots(8192))), (vec![1024, 2048, 2560], vec![1024, 2048, 4096, 8192]));
    assert_eq!(slots(&with_slots(1024)), [1024]);
    for t in [with_slots(2560), towers()[0].clone()] {
        let all = sizes(&t);
        let whole = &all.last().unwrap().1;
        let shared = |l: &Layout| [l.input, l.turn, l.no_turn, l.ranges, l.whole, l.windows].into_iter().chain(l.merged).collect::<Vec<_>>();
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
    let stored = load::to_heads(&make(12, 128), &t).unwrap();
    for (o, i) in [(0, 0), (4, 7), (11, 127)] {
        assert_eq!(at(&stored, load::column(o, &t) * 128 + i), value(o, i));
    }
    let stored = load::from_heads(&make(128, 12), &t).unwrap();
    for (o, i) in [(0, 0), (4, 7), (127, 11)] {
        assert_eq!(at(&stored, o * 256 + load::column(i, &t)), value(o, i));
    }
    // padded with zeros in both directions
    let wide = load::stored(&make(3, 100), [128, 256]).unwrap();
    assert_eq!([2 * 128 + 9, 2 * 128 + 100, 3 * 128].map(|i| at(&wide, i)), [value(2, 9), 0, 0]);
    assert!(load::stored(&make(3, 4096), [2048, 512]).is_err());
    assert!(load::to_heads(&make(11, 128), &t).is_err());
    assert!(Projection::new(vec![0; 6], 4, Vec::new()).is_err());
}

#[test]
fn accesses_to_one_buffer_run_in_order() {
    let width = towers()[0].width;
    let arena = Arena::hbm(0x1001_6000_8000_0000, 1 << 30).unwrap();
    let l = |at: u64| arena.backing().subspan(at << 24, 1 << 24).unwrap();
    let (w, x) = (l(0), l(1));
    let slots = [l(2), l(3)];
    let mut g = Graph::default();
    // write, read, write again, twice over two slots
    for i in 0..4 {
        project(&mut g, [512, width, 512], x, w, rows_of(slots[i % 2], 512, 4, 0, 512).unwrap()).unwrap();
        let from = rows_of(slots[i % 2], 1024, 2, 0, 512).unwrap();
        project(&mut g, [512, 1024, 512], from, w, l(4 + i as u64)).unwrap();
    }
    let after: Vec<_> = g.nodes.iter().map(|n| n.after.clone()).collect();
    // each read waits for its write, each rewrite for the last read, and slots stay independent
    assert_eq!(after, [vec![], vec![0], vec![], vec![2], vec![1], vec![4], vec![3], vec![6]]);
}

/// Bytes that were written, as ranges of addresses.
#[derive(Default)]
struct Written(Vec<(u64, u64)>);

impl Written {
    fn add(&mut self, s: Span) {
        self.0.push((s.address(), s.address() + s.bytes()));
    }

    fn holds(&self, s: Span) -> bool {
        let (mut at, end) = (s.address(), s.address() + s.bytes());
        while at < end {
            let Some(next) = self.0.iter().filter(|w| w.0 <= at && at < w.1).map(|w| w.1).max() else { return false };
            at = next;
        }
        true
    }
}

/// An encoder that works in the workspace of a model's steps keeps there only what it writes itself in
/// every run, and before a program reads it. Its weights stay where no step writes.
#[test]
fn a_borrowed_workspace_holds_only_what_every_run_writes() {
    let mut all = towers().to_vec();
    all.extend([1024, 4096].map(with_slots));
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    all.extend([4096, 8188].map(crate::engine::inkling2::direct::image::tests::inkling));
    for (t, hold) in all.into_iter().flat_map(|t| [(t.clone(), Hold::Own), (t, Hold::Lent)]) {
        let [weights, inputs, work] = DirectVit::hbm_parts(&t, hold).unwrap();
        // the same bytes in another place, page rounding aside
        assert!((weights + inputs + work).abs_diff(DirectVit::hbm_bytes(&t).unwrap()) <= 4096);
        let own = Arena::hbm(0x1001_6000_8000_0000, weights + inputs).unwrap().backing();
        let room = Arena::hbm(0x1001_6004_8000_0000, work).unwrap().backing();
        for (t, l) in t.sizes().iter().zip(Layout::build(own, Some(room), &t, hold).unwrap()) {
            assert!(l.layers.iter().all(|w| own.contains(w.block)) && [l.turn, l.no_turn, l.ranges, l.whole, l.windows, l.zero_bias].iter().all(|&s| own.contains(s)));
            assert!(l.adapter.iter().all(|a| own.contains(a.weight)) && l.merged.is_none_or(|m| own.contains(m)));
            assert!([l.live.block, l.input].iter().all(|&s| if hold == Hold::Lent { room.contains(s) } else { own.contains(s) }));
            for s in [l.rows.h, l.rows.flat[0], l.rows.joined, l.rows.up, l.rows.active, l.scores[0], l.weights[0], l.mixed] {
                assert!(room.contains(s));
            }
            // a run from a workspace that holds nothing of use
            let slots = t.slots as usize;
            for sizes in [vec![1], vec![slots], vec![300, 200, 129], vec![slots - 1]] {
                let mut ready = Written::default();
                if hold == Hold::Lent {
                    let places = places(&sizes);
                    for rows in places.iter().cloned().chain(gaps(&places, slots)) {
                        ready.add(rows_of(l.input, t.width, 4, rows.start as u32, rows.len() as u32).unwrap());
                    }
                }
                let all = Launches { table: kernels::table(t), all: RefCell::default() };
                let mut program = |part: &dyn Fn(&Bind<'_, '_>, &mut Graph) -> Result<()>| {
                    let mut g = Graph::default();
                    part(&Bind::Host(&all), &mut g).unwrap();
                    for (node, s, wrote) in g.seen {
                        if wrote {
                            ready.add(s);
                        } else {
                            assert!(!room.overlaps(s) || ready.holds(s), "{hold:?}, {slots} slots: node {node} reads what no run wrote");
                        }
                    }
                };
                program(&|b, g| first_rows(b, g, t, &l));
                for _ in 0..2 {
                    program(&|_, g| {
                        g.seen.push((0, l.live.block, true));
                        Ok(())
                    });
                    program(&|b, g| project_rows(b, g, t, &l));
                    program(&|b, g| attention(b, g, t, &l));
                    program(&|b, g| finish_rows(b, g, t, &l));
                }
                if let Some(merged) = l.merged {
                    program(&|b, g| adapter(b, g, t, &l, merged));
                }
            }
            // and nothing of a layer writes on its weights
            let scratch = [l.stream, l.rows.stream[1], l.h, l.rows.h2, l.mixed, l.rows.joined, l.rows.attended, l.rows.up, l.rows.active, l.rows.down];
            let scratch = scratch.into_iter().chain(l.scores).chain(l.weights).chain(l.heads).chain(l.rows.flat).chain(l.rows.gate).chain(l.adapter.iter().flat_map(|a| [a.out, a.active]));
            assert!(scratch.into_iter().all(|s| !s.overlaps(l.live.block) && !s.overlaps(l.input)) && !l.live.block.overlaps(l.input));
        }
        assert!(Layout::build(own, Some(own), &t, hold).is_err());
        assert!(Layout::build(own, Some(room.subspan(0, work - 4096).unwrap()), &t, hold).is_err());
    }
}

/// The rows of a run are its images' and the gaps between and behind them, each once.
#[test]
fn the_images_of_a_run_and_its_gaps_are_all_of_its_slots() {
    assert_eq!(gaps(&places(&[60, 128, 1, 300]), 1024), [60..128, 257..384, 684..1024]);
    for sizes in [vec![1024], vec![1], vec![1023], vec![128, 128], vec![500, 500], vec![]] {
        let at = places(&sizes);
        let mut all: Vec<usize> = at.iter().cloned().chain(gaps(&at, 1024)).flatten().collect();
        all.sort_unstable();
        assert_eq!(all, (0..1024).collect::<Vec<_>>(), "{sizes:?}");
    }
}

#[test]
fn every_tower_has_a_layout_and_admissible_products() {
    let tall = towers().into_iter().flat_map(|t| [1024, 3072, 8192].map(|slots| Tower { slots, ..t.clone() }));
    let loops = [1024, 2560, 4096, 8192].map(with_slots).into_iter().chain(tall);
    for t in loops {
        let bytes = DirectVit::hbm_bytes(&t).unwrap();
        let [weights, scratch] = DirectVit::hbm_split(&t).unwrap();
        assert_eq!(weights + scratch, bytes);
        let arena = Arena::hbm(0x1001_6000_8000_0000, bytes).unwrap();
        let l = Layout::build(arena.backing(), None, &t, Hold::Own).unwrap().pop().unwrap();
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
        assert_eq!(r.n, t.slots);
        let all = 2 * r.n;
        project(&mut g, [all, t.width, wide], r.h, w.qkv[0].0, r.flat[0]).unwrap();
        project(&mut g, [all, wide, t.width], r.joined, w.out.0, r.attended).unwrap();
        project(&mut g, [all, t.width, t.inner()], r.h2, w.up, r.up).unwrap();
        project(&mut g, [all, t.inner(), t.width], r.active, w.down.0, r.down).unwrap();
        for (i, a) in l.adapter.iter().enumerate() {
            let [k, out] = t.adapter_step(i);
            project(&mut g, [t.tokens(), k, out], l.merged.unwrap().subspan(0, u64::from(t.tokens() * k) * 2).unwrap(), a.weight, a.out).unwrap();
        }
        let (n, block) = (t.slots, t.score_rows());
        let q = rows_of(l.heads[0], PAIR_LANES, 2, 0, block).unwrap();
        let [keys, values] = [(l.heads[1], PAIR_LANES), (l.heads[2], LANES)].map(|(s, lanes)| rows_of(s, lanes, 2, 0, n).unwrap());
        let tiles = tower_tiles(&t, &l);
        tiles.score(&mut g, block, q, keys, rows_of(l.scores[0], n, 4, 0, block).unwrap()).unwrap();
        tiles.weigh(&mut g, block, l.weights[0], values, rows_of(l.mixed, LANES, 4, 0, block).unwrap()).unwrap();
        // a step of a program holds fewer than 128 tiles
        for node in &g.nodes {
            let Operation::Fp32(op) = &node.op else { panic!("a rounded product") };
            assert!(op.tile_count() <= 64, "{:?}: {} tiles", op.dimensions(), op.tile_count());
        }
        // the buffers a program works on are all distinct
        let mut front = vec![l.stream, l.input, l.h, l.mixed];
        let mut behind = [front.as_slice(), &[r.stream[1], r.h2, r.joined, r.attended, r.up, r.active, r.down]].concat();
        behind.extend(r.gate);
        front.extend(l.heads);
        let attention = [front.as_slice(), &l.scores, &l.weights].concat();
        front.extend(r.flat);
        let adapter: Vec<Span> = l.merged.into_iter().chain(l.adapter.iter().flat_map(|a| [a.out, a.active])).collect();
        for all in [front, attention, behind, adapter] {
            for (i, a) in all.iter().enumerate() {
                assert!(a.address().is_multiple_of(128) && all[..i].iter().all(|b| !a.overlaps(*b)));
            }
        }
    }
    let mut odd = towers()[0].clone();
    odd.slots = 4000;
    assert!(DirectVit::hbm_bytes(&odd).is_err());
}

#[test]
fn images_share_a_run_without_sharing_keys() {
    assert_eq!(places(&[60, 128, 1, 300]), [0..60, 128..256, 256..257, 384..684]);
    let split = |sizes: &[usize]| runs(sizes, &[1024, 2048, 4096], 4096).unwrap();
    assert_eq!(split(&[]), Vec::<std::ops::Range<usize>>::new());
    // four of these fill the smallest programs; one more run costs less than larger programs
    assert_eq!(split(&[224; 9]), [0..4, 4..8, 8..9]);
    assert_eq!(split(&[900, 200]), [0..1, 1..2]);
    assert_eq!(split(&[1024, 1024, 700]), [0..1, 1..2, 2..3]);
    // a large one takes a small one along, and two of half its size take larger programs together
    assert_eq!(split(&[3960, 100, 1000]), [0..2, 2..3]);
    assert_eq!(split(&[1100, 800]), [0..2]);
    // one size of programs: as few runs as hold them
    let one = |sizes: &[usize]| runs(sizes, &[4096], usize::MAX).unwrap();
    assert_eq!((one(&[2000; 3]), one(&[100, 100])), (vec![0..2, 2..3], vec![0..2]));
    // the programs beyond the loops take one image, and none that fits the loops
    let two = |sizes: &[usize]| runs(sizes, &[4096, 8192], 4096).unwrap();
    assert_eq!(two(&[4000, 5000, 100, 100]), [0..1, 1..2, 2..4]);
    for bad in [4097, 0] {
        assert!(runs(&[8, bad], &[1024, 4096], 4096).is_err());
    }
    let mut r = Ranges::new(8);
    r.push(3);
    r.skip_to(4);
    r.push(2);
    let want = [[0, 3], [0, 3], [0, 3], [0, 1], [4, 6], [4, 6], [0, 1], [0, 1]];
    let want: Vec<u8> = want.as_flattened().iter().flat_map(|v: &i32| v.to_le_bytes()).collect();
    assert_eq!(r.bytes(8).unwrap(), want);
    let mut long = Ranges::new(4);
    long.push(5);
    assert!(long.bytes(4).is_err());
}

/// The rows in front of an image's patches take slots as its patches do, and an image without patches
/// has none.
// TODO(rusty-bends-overhaul): the rows of a run, those in front of the patches included, fit its slots.
#[test]
fn rows_in_front_of_the_patches_take_slots() {
    let plain = towers()[0].clone();
    let led = Tower { lead: 1, ..plain.clone() };
    assert_eq!((plain.rows_of(&[8, 1024]).unwrap(), led.rows_of(&[8, 1024]).unwrap()), (vec![8, 1024], vec![9, 1025]));
    assert!([&plain, &led].iter().all(|t| t.rows_of(&[8, 0]).is_err()));
    // a class row in front of 1024 patches needs the next larger programs
    assert!(runs(&led.rows_of(&[1024]).unwrap(), &[1024], 4096).is_err());
}

/// Every program, kernel contract, tile count, and dataflow invariant of `Form::PreRmsSwiGlu`
/// (NemoChonk Nano `dim = 3072` and Flash `dim = 5632`) across all slot buckets up to 12,288
/// slots (1,540 x 1,540 px = 12,100 patches).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn nemochonk_pre_rms_swiglu_towers_bind_and_pass_dataflow_up_to_1540px() {
    use crate::engine::nemochonk::spec::tests::{FLASH_PARAMS, NANO_PARAMS};
    use crate::engine::nemochonk::spec::NemoChonkSpec;
    use crate::engine::nemochonk::vision::card::tower;

    for (label, json) in [("nano", NANO_PARAMS), ("flash", FLASH_PARAMS)] {
        let spec = NemoChonkSpec::from_params_json(json).unwrap();
        let t = tower(&spec, 0).unwrap();
        assert_eq!(t.slots, 12_288);
        let bucket_slots: Vec<u32> = t.sizes().iter().map(|s| s.slots).collect();
        assert_eq!(bucket_slots, vec![1024, 2048, 4096, 6144, 8192, 10_240, 12_288], "{label}");

        // Check every slot bucket: kernel launches, declared rewrites, non-overlapping spans,
        // and MME tile admissibility (including K = 12,288 in attention).
        for (sz, l) in sizes(&t) {
            let txt = programs_of(&sz, &l);
            let blocks = (sz.slots / sz.score_rows() * sz.heads) as usize;
            assert_eq!(txt.matches("vit_heads_gaudi2.o").count(), 3, "{label} {}", sz.slots);
            assert_eq!(txt.matches("vit_softmax_wide_gaudi2.o").count(), blocks, "{label} {}", sz.slots);
            assert_eq!(txt.matches("vit_join_gaudi2.o").count(), 1, "{label} {}", sz.slots);
            assert_eq!(txt.matches("vit_rms_residual_gaudi2.o").count(), 3, "{label} {}", sz.slots);
            assert_eq!(txt.matches("vit_gated_silu_gaudi2.o").count(), 1, "{label} {}", sz.slots);
            assert_eq!(txt.matches("vit_adapter_act_gaudi2.o").count(), 2, "{label} {}", sz.slots);

            let all = Launches { table: kernels::table(&sz), all: RefCell::default() };
            let parts: [(_, fn(&Bind<'_, '_>, &mut Graph, &Tower, &Layout) -> Result<()>); 4] = [
                (vec![], first_rows),
                (vec![], project_rows),
                (l.slots(), attention),
                (vec![l.stream], finish_rows),
            ];
            for (i, (again, part)) in parts.into_iter().enumerate() {
                let mut g = Graph::default();
                part(&Bind::Host(&all), &mut g, &sz, &l).unwrap();
                for (at, &(node, to, _)) in g.seen.iter().enumerate().filter(|(_, s)| s.2) {
                    for &(_, before, _) in g.seen[..at].iter().filter(|s| s.0 != node && s.1.overlaps(to)) {
                        assert!(
                            to.contains(before) && again.iter().any(|a| a.contains(to)),
                            "{label} {} slots, program {i}, node {node}",
                            sz.slots
                        );
                    }
                }
            }
        }

        // Check Hold::Lent borrowed-workspace discipline as well.
        let [weights, inputs, work] = DirectVit::hbm_parts(&t, Hold::Lent).unwrap();
        let own = Arena::hbm(0x1001_6000_8000_0000, weights + inputs).unwrap().backing();
        let room = Arena::hbm(0x1001_6008_0000_0000, work).unwrap().backing();
        let lent = Layout::build(own, Some(room), &t, Hold::Lent).unwrap();
        assert_eq!(lent.len(), 7);
    }
}

/// The rows of the next run are made while one is at work, and every run gets its own.
#[test]
fn every_run_gets_the_rows_made_for_it() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    for n in 0..5usize {
        let runs: Vec<usize> = (0..n).collect();
        let (made, mut seen) = (AtomicUsize::new(0), vec![]);
        let make = |&i: &usize| {
            made.fetch_add(1, Ordering::Relaxed);
            i * 10
        };
        assert!(ahead(&runs, make, |&i, rows| { seen.push((i, rows)); Ok(true) }).unwrap());
        assert_eq!((made.load(Ordering::Relaxed), seen), (n, (0..n).map(|i| (i, i * 10)).collect()));
    }
    // the second one ends it: its successor alone was made for nothing
    let (made, mut ran) = (AtomicUsize::new(0), 0);
    let count = |_: &usize| made.fetch_add(1, Ordering::Relaxed);
    assert!(!ahead(&[0, 1, 2, 3, 4], count, |&i, _| { ran += 1; Ok(i < 1) }).unwrap());
    assert_eq!((ran, made.load(Ordering::Relaxed)), (2, 3));
    assert!(ahead(&[0, 1], |_| (), |_, _| Err("the card failed".into())).is_err());
}
