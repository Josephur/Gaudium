//! Tests of the split key scan against the whole one.

use super::*;
use crate::engine::direct_abi::Pinned;
use g2cf_exec::arena::{Arena, SCAL_BARRIER_BYTES, SRAM_BYTES};
use g2cf_exec::packets::dag::Operation;

const TILE: u32 = DSA_STREAM_TILE_K;

#[test]
fn exactly_one_head_runs_and_it_holds_every_key() {
    for active in (TILE..STREAM_SPLIT_MIN_KEYS).step_by(TILE as usize) {
        assert_eq!(StreamSplit::of(active), None);
    }
    assert_eq!(StreamSplit::of(STREAM_SPLIT_MIN_KEYS + 1), None);
    let mut split = 0;
    for active in (STREAM_SPLIT_MIN_KEYS..=DSA_MAX_CONTEXT).step_by(TILE as usize) {
        let Some(s) = StreamSplit::of(active) else { continue };
        split += 1;
        assert!((2..=4).contains(&s.heads.len()), "{active}: {s:?}");
        assert!(s.tail.start == 0 && s.tail.end > 0);
        assert_eq!(s.heads.last().unwrap().0.end, active / TILE);
        let edges = s.heads.iter().flat_map(|(t, _)| [t.end * TILE, t.end * TILE + 1]);
        for keys in edges.chain([1, TILE, active / 2, active / 2 + 1, active]).filter(|&k| k <= active) {
            let run: Vec<_> = s.heads.iter().filter(|(_, r)| r.holds(u64::from(keys))).collect();
            assert_eq!(run.len(), 1, "{active} keys={keys}: {s:?}");
            let (tiles, _) = run[0];
            assert!(tiles.start == s.tail.end && tiles.end * TILE >= keys, "{active} keys={keys}: {s:?}");
        }
        assert!(s.heads.iter().all(|(_, r)| !r.holds(0) && !r.holds(u64::from(active) + 1)));
    }
    assert!(split > 200, "{split}");
    // Powers of two split into quarters of their upper half.
    let s = StreamSplit::of(131_072).unwrap();
    assert_eq!(s.heads.iter().map(|(t, _)| t.clone()).collect::<Vec<_>>(), [16..20, 16..24, 16..28, 16..32]);
}

/// What one step does, without the numbers that say where it is in the list.
fn step_words(step: &DsaStep) -> (String, Vec<(u64, u64)>, Vec<u32>) {
    match step {
        DsaStep::Product(Operation::Gemm(g)) => (format!("{:?}", g.dimensions()), g.matrix_spans().to_vec(), vec![]),
        DsaStep::Product(_) => panic!("another product"),
        DsaStep::Kernel(p, tensors, scalars) => {
            let Pinned { file, space, .. } = p;
            let spans = tensors.iter().map(|t| (t.buffer.address(), t.buffer.bytes())).collect();
            (format!("{file} {:?} {:?}", space.grid, space.box_size), spans, scalars.clone())
        }
    }
}

/// A part's steps are the steps of the whole stream for the same tiles; only its first tile, which
/// starts the selection, carries another flag.
#[test]
fn parts_are_the_steps_of_the_whole_stream() {
    let sram = Arena::sram(SRAM_BYTES - SCAL_BARRIER_BYTES).unwrap();
    let hbm = Arena::hbm(0x1001_6000_8000_0000, 1u64 << 30).unwrap();
    let mut used = 0;
    let mut take = |bytes: u64| {
        let s = hbm.backing().subspan(used, bytes).unwrap();
        used += bytes.next_multiple_of(256);
        s
    };
    for (idx_heads, q_heads) in [(4u32, 16u32), (8, 32)] {
        let geom = DsaGeometry {
            dim: 3072, q_heads, kv_heads: 1, head_dim: 256, idx_heads, idx_head_dim: 128, topk: DSA_TOPK,
            idx_norm_eps: 1e-6, attn_scale: 0.0625, idx_weights_scale: 1.0 / ((128 * idx_heads) as f32).sqrt(),
            kv_format: KvCacheFormat::Fp8Group128F32Scale, indexer_format: IndexerCacheFormat::Fp8Group128,
            max_context: DSA_MAX_CONTEXT, even_batches: false,
 decode_idx_fastpath: false,
 dsa_dense_short: false,
 dsa_fp8_mme: false,
 dsa_fp8_mme_decode: false,
 dsa_contig_kv: false,
        };
        let cache = DsaLayerCache {
            max_len: DSA_MAX_CONTEXT, k_cache: take(256 << 10), v_cache: take(256 << 10), kv_scale: None,
            idx_k_cache: Some(take(128 << 20)), idx_k_scale: Some(take(4 << 20)),
        };
        let (rows, coff) = (256u32, 256u32);
        let [q, w, cursor, out] =
            [u64::from(rows * idx_heads) * 128, u64::from(rows) * 256, 4, u64::from(rows * DSA_TOPK) * 4].map(&mut take);
        let arena = sram.backing().subspan(0, DSA_SRAM_ARENA_BYTES).unwrap();
        let plan = DsaSramStreamPlan::bind(arena, geom, rows).unwrap();
        for active in [131_072u32, 200_704, 262_144, 1_048_576] {
            let whole = lower_indexer_sram_stream(geom, active, coff, q, w, &cache, cursor, &plan, out).unwrap();
            let part = |tiles, first| {
                lower_indexer_sram_stream_part(geom, active, tiles, first, coff, q, w, &cache, cursor, &plan, out)
            };
            let split = StreamSplit::of(active).unwrap();
            let heads = split.heads.iter().map(|(t, _)| (t.clone(), true));
            for (tiles, first) in heads.chain([(split.tail.clone(), false)]) {
                let n = (active / TILE) as usize;
                let steps = part(tiles.clone(), first).unwrap();
                let same = &whole[(n - tiles.end as usize) * 4..(n - tiles.start as usize) * 4];
                assert_eq!(steps.len(), same.len());
                for (i, (a, b)) in steps.iter().zip(same).enumerate() {
                    let (a, mut b) = (step_words(a), step_words(b));
                    if first && (1..4).contains(&i) {
                        *b.2.last_mut().unwrap() |= 1;
                    }
                    assert_eq!(a, b, "H={idx_heads} active={active} tiles {tiles:?} step {i}");
                }
            }
            assert!(part(0..active / TILE + 1, true).is_err() && part(3..3, true).is_err());
        }
    }
}

/// One query row of `dsa_idx_stream_{score,sel,pack}`: the state they keep in SRAM from tile to tile.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Row {
    tau: u32,
    /// Selected keys, newest tile first and rising positions within one.
    pool: Vec<(u32, i32)>,
    /// Keys at or above `tau` that wait for the next merge.
    buf: Vec<(u32, i32)>,
}

impl Row {
    /// Runs one tile. `row` holds garbage before the first one, like the card's SRAM.
    fn tile(row: &mut Option<Self>, uk: &[u32], ti: u32, last_valid: u32, first: bool) {
        let k = DSA_TOPK as usize;
        let base = ti * TILE;
        let is_last = ti == 0;
        let tau = if first { 0 } else { row.as_ref().expect("a tile before the first one").tau };
        let pass: Vec<(u32, i32)> = (base..base + TILE)
            .filter(|&p| p <= last_valid)
            .map(|p| (uk[p as usize], p as i32))
            .filter(|&(u, _)| u != 0 && u >= tau)
            .collect();
        if first {
            *row = Some(Self { tau: 0, pool: Vec::new(), buf: Vec::new() });
        }
        let row = row.as_mut().unwrap();
        if pass.is_empty() && (first || !is_last || row.buf.is_empty()) {
            return;
        }
        if !first && !is_last && row.pool.len() == k && row.buf.len() + pass.len() <= k {
            row.buf = pass.into_iter().chain(row.buf.drain(..)).collect();
            return;
        }
        let mut all: Vec<_> = pass.into_iter().chain(row.buf.drain(..)).chain(row.pool.drain(..)).collect();
        if all.len() > k {
            // The best K, the lower slot on a tie, in slot order.
            let mut slots: Vec<usize> = (0..all.len()).collect();
            slots.sort_by_key(|&s| (std::cmp::Reverse(all[s].0), s));
            row.tau = all[slots[k - 1]].0;
            slots.truncate(k);
            slots.sort_unstable();
            all = slots.into_iter().map(|s| all[s]).collect();
        }
        row.pool = all;
    }
}

/// Leaving out the tiles above a prompt tile leaves the state of every row as the whole scan has it.
#[test]
fn a_split_scan_selects_what_the_whole_scan_selects() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 33) as u32
    };
    let active = 131_072u32;
    let split = StreamSplit::of(active).unwrap();
    let whole = 0..active / TILE;
    // Few distinct scores (ties), all different, and rising towards the newest key.
    let scores: [Vec<u32>; 3] = [
        (0..active).map(|_| 1 + next() % 5).collect(),
        (0..active).map(|_| 1 + next()).collect(),
        (0..active).map(|p| 1 + p / 7 + next() % 4096).collect(),
    ];
    for uk in &scores {
        for keys in [65_537u32, 65_792, 69_632, 81_920, 81_921, 98_304, 100_000, 114_689, 131_072] {
            let head = split.heads.iter().find(|(_, r)| r.holds(u64::from(keys))).unwrap().0.clone();
            // The newest row of the prompt tile, and its oldest: 1,023 keys behind.
            for last_valid in [keys - 1, keys.saturating_sub(1_024)] {
                let run = |parts: &[std::ops::Range<u32>]| {
                    let mut row = None;
                    let top = parts[0].end - 1;
                    for ti in parts.iter().flat_map(|p| p.clone().rev()) {
                        Row::tile(&mut row, uk, ti, last_valid, ti == top);
                    }
                    row.unwrap()
                };
                let a = run(&[whole.clone()]);
                let b = run(&[head.clone(), split.tail.clone()]);
                assert_eq!(a, b, "keys={keys} last={last_valid}");
                assert!(a.pool.len() == DSA_TOPK as usize && a.buf.is_empty());
                // And it is the selection: no key left out is better than one selected.
                let worst = a.pool.iter().map(|&(u, _)| u).min().unwrap();
                let better = uk[..=last_valid as usize].iter().filter(|&&u| u > worst).count();
                assert!(better <= DSA_TOPK as usize);
                assert_eq!(a.pool.iter().filter(|&&(u, _)| u > worst).count(), better);
            }
        }
    }
}
