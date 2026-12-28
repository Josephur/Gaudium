//! How a decode step deals out the keys of its attention index.

use super::indexer::decode_indexer_scan;
use super::{ctx_bucket_for, step_ctx_bucket};
use crate::engine::direct_abi::host_kernel;
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::sparse::{
    default_chunks_batch, dsa_dag_predecessors, encode_ukey, even_chunks_batch, topk_two_stage, DsaGeometry,
    DsaLayerCache, DsaStep, DSA_STAGE1_CHUNK,
};
use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
use g2cf_exec::arena::{Arena, Span};
use g2cf_exec::packets::dag::{Dag, Node, Operation};
use g2cf_exec::tpc::{Cache, KERNEL_BYTES};
use std::collections::BTreeMap;

const LONG: u32 = 1_048_576;

#[test]
fn midpoints_only_shorten_the_long_buckets_of_a_step() {
    for capacity in [131_072u32, 200_064, 262_144, 393_216, 524_288, 1_000_064, LONG] {
        let edges = [1u32, 512, 65_537, 131_072, 131_073, 196_608, 196_609, 262_144, 262_145, 393_216, 393_217, 524_288, 524_289, 786_432, 786_433, LONG];
        for active in edges.into_iter().chain([capacity]).filter(|&a| a <= capacity) {
            let plain = ctx_bucket_for(u64::from(active), capacity).unwrap();
            assert_eq!(step_ctx_bucket(u64::from(active), capacity, false).unwrap(), plain);
            let fine = step_ctx_bucket(u64::from(active), capacity, true).unwrap();
            assert!(active <= fine && fine <= plain && fine % 128 == 0, "{active} of {capacity}: {fine}");
            assert!(active <= 131_072 || fine < 2 * active, "{active} of {capacity}: {fine}");
            assert!(active > 131_072 || fine == plain, "short contexts keep their programs");
        }
        assert!(step_ctx_bucket(0, capacity, true).is_err());
        assert!(step_ctx_bucket(u64::from(capacity) + 1, capacity, true).is_err());
    }
    for (active, want) in [(163_149u64, 196_608u32), (326_240, 393_216), (700_000, 786_432), (800_000, LONG)] {
        assert_eq!(step_ctx_bucket(active, LONG, true).unwrap(), want);
    }
}

#[test]
fn even_batches_fill_the_cores_and_never_overfill_them() {
    for chunks in 0..=32 {
        for rows in 1..=16 {
            let even = even_chunks_batch(rows, chunks);
            assert!((1..=8).contains(&even) && even <= chunks.max(1), "{rows} rows, {chunks} chunks: {even}");
            if rows == 3 || rows == 4 {
                assert!(even * rows <= 24);
                assert!(even >= default_chunks_batch(rows, chunks));
            } else {
                assert_eq!(even, default_chunks_batch(rows, chunks));
            }
        }
    }
    assert_eq!((even_chunks_batch(4, 16), even_chunks_batch(3, 16)), (6, 8));
}

/// What one scan does, without how it is cut into launches.
#[derive(Debug, PartialEq, Eq)]
struct Work {
    /// Chunk -> how often each kernel works on it.
    chunks: BTreeMap<u32, BTreeMap<&'static str, usize>>,
    /// The launches behind the last batch, which merge the candidates.
    merge: Vec<(&'static str, Vec<u32>)>,
}

/// Lowers a scan of `rows` rows over `keys` keys and checks its memory. Returns its work and the
/// number of launches of the kernel that packs candidates.
fn scan(geom: DsaGeometry, rows: u32, keys: u32) -> (Work, usize) {
    scan_at(geom, rows, keys, geom.decode_raw_bf16(keys))
}

fn scan_at(geom: DsaGeometry, rows: u32, keys: u32, raw_bf16: bool) -> (Work, usize) {
    let hbm = Arena::hbm(0x1001_6000_8000_0000, 1 << 30).unwrap();
    let mut sc = ScratchBump::new(hbm.backing());
    let q_el = if geom.is_fp8_indexer() { 1 } else { 2 };
    let q = sc.take(128, geom.idx_heads * rows, q_el).unwrap();
    let w = sc.take(64, rows, 4).unwrap();
    let cur = sc.take(1, 1, 4).unwrap();
    let keys_at = sc.take(128, keys, q_el).unwrap();
    let scale = geom.is_fp8_indexer().then(|| sc.take(keys, 1, 4).unwrap());
    let kv = sc.take(256, 128, 2).unwrap();
    let cache = DsaLayerCache {
        k_cache: kv,
        v_cache: kv,
        kv_scale: None,
        idx_k_cache: Some(keys_at),
        idx_k_scale: scale,
        max_len: keys,
    };
    let out = sc.take(geom.topk, rows, 4).unwrap();
    let mut reuse: Vec<Span> = Vec::new();
    let steps = decode_indexer_scan(geom, rows, keys, raw_bf16, q, w, cache, cur, out, &mut sc, |s| reuse.push(s)).unwrap();

    let mut work = Work { chunks: BTreeMap::new(), merge: Vec::new() };
    let mut packs = 0;
    for step in &steps {
        let DsaStep::Kernel(pin, tensors, scalars) = step else { continue };
        // (first chunk, chunks) by the arguments of each kernel
        let (at, n) = match pin.file {
            f if f.starts_with("dsa_idx_score") => (scalars[0] / DSA_STAGE1_CHUNK, tensors[0].size[0].div_ceil(DSA_STAGE1_CHUNK)),
            f if f.starts_with("dsa_idx_select") && scalars[4] == 1 => (scalars[2], tensors[0].size[1]),
            f if f.starts_with("dsa_idx_pack1") => {
                packs += 1;
                (scalars[2], tensors[0].size[2])
            }
            f => {
                work.merge.push((f, scalars.clone()));
                continue;
            }
        };
        assert!(n > 0, "{}", pin.file);
        for chunk in at..at + n {
            *work.chunks.entry(chunk).or_default().entry(pin.file).or_insert(0) += 1;
        }
    }

    // every program is a valid dataflow in the memory it was given
    let code = Arena::hbm(0x1001_60f8_0000_0000, 32 * KERNEL_BYTES).unwrap().backing();
    let mut slots = BTreeMap::new();
    let after = dsa_dag_predecessors(&steps, &[]).unwrap();
    let nodes = steps
        .iter()
        .zip(after)
        .map(|(step, after)| {
            let op = match step {
                DsaStep::Product(op) => op.clone(),
                DsaStep::Kernel(pin, tensors, scalars) => {
                    let next = slots.len() as u64;
                    let slot = *slots.entry(pin.file).or_insert(next);
                    let at = code.subspan(slot * KERNEL_BYTES, KERNEL_BYTES).unwrap();
                    let kernel = host_kernel(pin.spec, None, None).unwrap();
                    let launch = kernel
                        .launch(&[hbm.backing(), code], at, tensors, scalars, pin.space, Cache::Prefetch)
                        .unwrap_or_else(|e| panic!("{} rows={rows} keys={keys}: {e:?}", pin.file));
                    Operation::Tpc(launch)
                }
            };
            Node { op, after }
        })
        .collect();
    Dag::with_tiled_reuse(nodes, &[hbm.backing()], &reuse)
        .unwrap_or_else(|e| panic!("rows={rows} keys={keys}: {e:?}"));
    (work, packs)
}

#[test]
fn even_batches_do_the_same_work_on_every_chunk_in_fewer_launches() {
    for spec in [flash_spec_for_tests(), nano_spec_for_tests()] {
        let opts = spec.default_state_opts(u64::from(LONG), 1);
        let plain = DsaGeometry::from_spec(&spec, &spec.dsa, opts.kv_format, opts.indexer_format).unwrap();
        assert!(!plain.even_batches, "off unless asked for");
        let even = DsaGeometry { even_batches: true, ..plain };
        for keys in [65_536u32, 131_072, 196_608, 262_144, 393_216, 524_288, 786_432, LONG] {
            for rows in [1u32, 2, 3, 4, 5, 8] {
                let ((a, old), (b, new)) = (scan(plain, rows, keys), scan(even, rows, keys));
                assert_eq!(a, b, "rows={rows} keys={keys}");
                assert!(new <= old, "rows={rows} keys={keys}: {new} launches after {old}");
                // the fast path scores and selects the same chunks, whatever the batches are
                for quick in [plain, even].map(|g| g.with_decode_idx_fastpath(true)) {
                    let (c, packs) = scan(quick, rows, keys);
                    assert_eq!(a.chunks, c.chunks, "fast path rows={rows} keys={keys}");
                    assert!(packs <= old, "rows={rows} keys={keys}: {packs} launches after {old}");
                }
                if keys > 65_536 {
                    let all: Vec<u32> = (0..keys / DSA_STAGE1_CHUNK).collect();
                    assert_eq!(a.chunks.keys().copied().collect::<Vec<_>>(), all);
                    assert!(a.chunks.values().all(|k| k.len() == 3 && k.values().all(|&n| n == 1)));
                }
            }
        }
        // a verified reply at 326K: 16 chunks in 4 launches before, 12 chunks in 2 now
        assert_eq!((scan(plain, 4, 524_288).1, scan(even, 4, 393_216).1), (4, 2));
    }
}

/// Keys behind the cursor get the lowest rank, so every bucket selects the same positions.
#[test]
fn a_shorter_bucket_selects_the_same_positions() {
    let k = 2_048;
    for active in [131_073usize, 163_149, 196_607, 196_608] {
        // few distinct scores, so that many keys tie at the border of the selection
        let score = |i: usize| ((i.wrapping_mul(2_654_435_761) >> 7) % 97) as f32 - 48.0;
        let ranked = |bucket: usize| -> Vec<u32> {
            (0..bucket).map(|i| if i < active { encode_ukey(score(i), true) } else { encode_ukey(1e9, false) }).collect()
        };
        let fine = step_ctx_bucket(active as u64, LONG, true).unwrap() as usize;
        let plain = ctx_bucket_for(active as u64, LONG).unwrap() as usize;
        assert!(fine < plain);
        let chunk = DSA_STAGE1_CHUNK as usize;
        let short = topk_two_stage(&ranked(fine), active, k, chunk);
        assert_eq!(short, topk_two_stage(&ranked(plain), active, k, chunk), "{active} keys");
        assert!(short.iter().all(|&p| p >= 0 && (p as usize) < active));
        assert!(short.windows(2).all(|w| w[0] < w[1]));
    }
}

#[test]
fn verify_scores_match_single_row_decode_at_bucket_edges() {
    use crate::engine::nemochonk::spec::IndexerCacheFormat;

    // Compare the actual score kernels on every chunk. Selection and packing may differ.
    fn scores(geom: DsaGeometry, rows: u32, keys: u32) -> Vec<(u32, &'static str)> {
        let (work, _) = scan(geom, rows, keys);
        assert_eq!(work.chunks.len(), DsaGeometry::stage1_chunks(keys) as usize);
        work.chunks.into_iter().map(|(ch, kernels)| {
            let file = *kernels.keys().find(|f| f.starts_with("dsa_idx_score")).unwrap();
            assert_eq!(kernels[file], 1);
            (ch, file)
        }).collect()
    }

    for spec in [nano_spec_for_tests(), flash_spec_for_tests()] {
        let opts = spec.default_state_opts(u64::from(LONG), 1);
        for format in [IndexerCacheFormat::Fp8Group128, IndexerCacheFormat::Bf16] {
            let mut geom = DsaGeometry::from_spec(&spec, &spec.dsa, opts.kv_format, format).unwrap();
            for (fine, fast) in [(false, false), (true, false), (false, true), (true, true)] {
                geom.even_batches = fine;
                geom.decode_idx_fastpath = fast;
                for edge in [32_768u64, 65_536, 131_072] {
                    for start in [edge - 4, edge] {
                        let keys = step_ctx_bucket(start + 4, LONG, fine).unwrap();
                        let one = scores(geom, 1, step_ctx_bucket(start + 1, LONG, fine).unwrap());
                        assert_eq!(scores(geom, 4, keys), one, "start={start} keys={keys} {format:?}");
                        for (_, file) in one {
                            assert_eq!(file.contains("raw16"), geom.is_fp8_indexer() && keys > 65_536);
                        }
                    }
                }
            }
        }
    }
}

/// A short prompt tile scans every chunk once at every length, and an FP8 index rounds its scores
/// there as it does for wide tiles. A decode step keeps its own rule.
#[test]
fn a_short_prompt_tile_rounds_at_every_length_like_a_wide_one() {
    use crate::engine::nemochonk::spec::IndexerCacheFormat;
    let spec = flash_spec_for_tests();
    let opts = spec.default_state_opts(u64::from(LONG), 1);
    for format in [IndexerCacheFormat::Fp8Group128, IndexerCacheFormat::Bf16] {
        let plain = DsaGeometry::from_spec(&spec, &spec.dsa, opts.kv_format, format).unwrap();
        for fast in [false, true] {
            let geom = plain.with_decode_idx_fastpath(fast);
            let raw = geom.prompt_raw_bf16();
            assert_eq!(raw, geom.is_fp8_indexer());
            for keys in [512u32, 8_192, 32_768, 65_536, 131_072, LONG] {
                assert_eq!(geom.decode_raw_bf16(keys), raw && keys > 65_536);
                for rows in [1u32, 4, 16] {
                    let (work, _) = scan_at(geom, rows, keys, raw);
                    assert_eq!(work.chunks.len(), DsaGeometry::stage1_chunks(keys) as usize);
                    for kernels in work.chunks.values() {
                        assert!(kernels.values().all(|&n| n == 1), "rows={rows} keys={keys}: {kernels:?}");
                        assert_eq!(kernels.keys().any(|f| f.contains("raw16")), raw, "rows={rows} keys={keys}");
                    }
                }
            }
        }
    }
}

#[test]
fn fp8_indexer_keeps_the_winning_key_just_across_the_first_chunk() {
    use crate::engine::nemochonk::sparse::topk_single_stage;
    use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};

    let spec = nano_spec_for_tests();
    let opts = spec.default_state_opts(u64::from(LONG), 1);
    let geom = DsaGeometry::from_spec(&spec, &spec.dsa, opts.kv_format, opts.indexer_format).unwrap();
    let k = geom.topk as usize;
    let chunk = DSA_STAGE1_CHUNK as usize;
    let n = chunk + 1;
    let keys = step_ctx_bucket(n as u64, LONG, true).unwrap();
    // With one head of weight 1, the last available place goes to the newest key.
    // Rounding its dot product to BF16 would give the earlier position the tie.
    let ranked = |raw_bf16| {
        let mut scores = vec![0; keys as usize];
        scores[..n].fill(encode_ukey(0.0, true));
        scores[..k - 1].fill(encode_ukey(2.0, true));
        scores[k - 1] = encode_ukey(1.0, true);
        let dot = 1.0 + 1.0 / 512.0;
        scores[chunk] = encode_ukey(if raw_bf16 { bf16_to_f32(f32_to_bf16_rne(dot)) } else { dot }, true);
        scores
    };
    let target = topk_single_stage(&ranked(false), n, k);
    assert_eq!(target[k - 1], chunk as i32);
    assert_ne!(target, topk_two_stage(&ranked(true), n, k, chunk));
    assert_eq!(target, topk_two_stage(&ranked(geom.decode_raw_bf16(keys)), n, k, chunk));
}
