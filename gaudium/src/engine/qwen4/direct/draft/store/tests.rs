//! Tests of the drafter's checkpoint reader.

use super::*;
use crate::engine::shared::drafts::dflash2::packer_dflash2 as tables;
use crate::engine::qwen4::direct::draft::Layout;
use crate::engine::qwen4::tests::{drafter_cfg, spec_35b};
use crate::safetensors::LazyRows;
use g2cf_exec::arena::{Arena, SRAM_BYTES};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const HBM: u64 = 0x1001_6000_0000_0000;
const DV: u64 = 98304;
const HIDDEN: usize = 2048;
const VOCAB: usize = 248320;
/// Tensors up to this many elements carry a pattern, larger ones are zero
/// until a test marks them.
const PATTERNED: usize = 1 << 20;

type Tensors = BTreeMap<String, (Vec<u64>, Vec<u8>)>;

struct Held(Arc<Vec<u8>>);

impl LazyRows for Held {
    fn rows_bf16(&self, _: u64, _: u64, _: &mut [u16]) {
        unreachable!("the tensor is held in memory")
    }

    fn mapped_bytes(&self) -> Option<&[u8]> {
        Some(&self.0)
    }
}

fn at(bytes: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])
}

fn put(bytes: &mut [u8], i: usize, value: u16) {
    bytes[2 * i..2 * i + 2].copy_from_slice(&value.to_le_bytes());
}

fn nonzero(bytes: &[u8]) -> usize {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|x| **x != [0, 0])
        .count()
}

/// Every tensor of the released drafter's geometry, in the checkpoint's names and shapes.
fn tensors() -> Tensors {
    let (h, v) = (HIDDEN as u64, VOCAB as u64);
    let sel = "candidate_selector.";
    let mut shapes = vec![
        ("fc.weight".to_owned(), vec![h, 5 * h]),
        ("hidden_norm.weight".into(), vec![h]),
        ("norm.weight".into(), vec![h]),
        (format!("{sel}hidden_projection.weight"), vec![256, h]),
        (format!("{sel}predecessor_codebook"), vec![v, 256]),
        (format!("{sel}successor_codebook"), vec![v, 256]),
    ];
    for l in 0..5 {
        let lp = format!("layers.{l}.");
        for (name, shape) in [
            ("input_layernorm.weight", vec![h]),
            ("post_attention_layernorm.weight", vec![h]),
            ("self_attn.q_proj.weight", vec![2048, h]),
            ("self_attn.k_proj.weight", vec![256, h]),
            ("self_attn.v_proj.weight", vec![256, h]),
            ("self_attn.o_proj.weight", vec![h, 2048]),
            ("mlp.gate_proj.weight", vec![6144, h]),
            ("mlp.up_proj.weight", vec![6144, h]),
            ("mlp.down_proj.weight", vec![h, 6144]),
            ("attention_conv.kernel_projection.weight", vec![512, h]),
            ("mlp_conv.kernel_projection.weight", vec![512, h]),
            ("self_attn.q_norm.weight", vec![128]),
            ("self_attn.k_norm.weight", vec![128]),
            ("attention_conv.base_kernel", vec![2, 2, h]),
            ("mlp_conv.base_kernel", vec![2, 2, h]),
        ] {
            shapes.push((format!("{lp}{name}"), shape));
        }
    }
    shapes
        .into_iter()
        .enumerate()
        .map(|(seed, (name, shape))| {
            let n = shape.iter().product::<u64>() as usize;
            let mut bytes = vec![0u8; 2 * n];
            if n <= PATTERNED {
                for i in 0..n {
                    // Finite, and different between tensors, rows and columns.
                    let x = (i as u32 ^ (seed as u32) << 24).wrapping_mul(0x9E37_79B1) >> 18;
                    put(&mut bytes, i, x as u16);
                }
            }
            (name, (shape, bytes))
        })
        .collect()
}

/// A checkpoint held in memory, and its tensors as the test left them.
fn checkpoint(
    options: Options,
    edit: impl FnOnce(&mut Tensors),
) -> (Checkpoint, BTreeMap<String, Arc<Vec<u8>>>) {
    let mut all = tensors();
    edit(&mut all);
    let mut store = SafetensorsStore::empty();
    let mut raw = BTreeMap::new();
    for (name, (shape, bytes)) in all {
        let bytes = Arc::new(bytes);
        raw.insert(name.clone(), Arc::clone(&bytes));
        store.add_lazy(name, "BF16".into(), shape, Arc::new(Held(bytes)));
    }
    let drafter = DFlash2::for_test_store(drafter_cfg(), store);
    (
        Checkpoint::with(drafter, &spec_35b(), options).unwrap(),
        raw,
    )
}

fn plain(options: Options) -> Checkpoint {
    checkpoint(options, |_| {}).0
}

/// A checkpoint without tensors: enough to plan.
fn bare(options: Options) -> Result<Checkpoint> {
    let drafter = DFlash2::for_test_store(drafter_cfg(), SafetensorsStore::empty());
    Checkpoint::with(drafter, &spec_35b(), options)
}

fn files(c: &Checkpoint) -> &SafetensorsStore {
    c.drafter.store().unwrap()
}

fn slab(plan: &DraftPlan) -> Span {
    Arena::hbm(HBM, 8 << 30)
        .unwrap()
        .persistent(plan.storage.bytes(), CACHE_LINE)
        .unwrap()
}

#[test]
fn run_options_are_planned_as_the_engines_plan_them() {
    let spec = spec_35b();
    let run = |options| {
        let c = bare(options).unwrap();
        (c.lmax(), c.config().nvd, c.config().ring)
    };
    // Direct-SCAL uses one KV chunk and prompt passes of up to 64 rows.
    assert_eq!(run(Options::direct()), (4096, DV, 2432));
    assert_eq!(run(Options::direct().full_linear()), (4096, 0, 0));
    // A served engine of 4096 tokens with prefill tiles of 2048 rows: the
    // slack block takes a second KV chunk, and a ring holds a tile.
    let served = Options::served(4096, 2048);
    assert_eq!(run(served), (8192, DV, 4352));
    assert_eq!(run(Options::served(4096, 64)), (8192, DV, 2432));
    // The same passes do not fit beside the window in one KV chunk.
    assert_eq!(
        run(Options {
            pass_rows: 2048,
            ..Options::direct()
        }),
        (4096, DV, 0)
    );
    let vocab = |rows| {
        bare(Options {
            draft_vocab: Some(rows),
            ..Options::direct()
        })
        .map(|c| c.config().nvd)
    };
    assert_eq!(vocab(65536), Ok(65536));
    assert_eq!(vocab(248320), Ok(0));
    assert!(vocab(1000).is_err());

    // The footprint a served engine reports for this drafter: 95 weights
    // and tables with the draft readout the largest, ten rings.
    let c = bare(served).unwrap();
    let p = c.plan(&spec, 4).unwrap();
    assert_eq!(p.weights().count(), 95);
    let largest = p.weights().max_by_key(|&(_, _, bytes)| bytes).unwrap();
    assert_eq!((largest.0, largest.2), (dflash2::DV_HEAD, 384 << 20));
    assert_eq!(p.storage.weights, 1_202_181_120);
    assert_eq!(p.storage.caches, 10 * 2 * 128 * 2 * 4352);
    assert_eq!(c.draft_vocab(&spec).len() as u64, DV);
    let linear = bare(served.full_linear()).unwrap();
    assert!(linear.draft_vocab(&spec).is_empty());
}

#[test]
fn every_weight_of_the_slab_has_a_source_of_its_planned_size() {
    let spec = spec_35b();
    let full = vec![0u8; 2 * VOCAB * HIDDEN];
    for (options, count) in [
        (Options::direct(), 95),
        (Options::direct().full_linear(), 94),
        (Options::served(4096, 2048), 95),
    ] {
        let c = plain(options);
        // One slab for every width.
        let p = c.plan(&spec, 2).unwrap();
        assert_eq!(p.storage, c.plan(&spec, 8).unwrap().storage);
        let mut end = 0;
        let mut names = BTreeSet::new();
        for (name, offset, bytes) in p.weights() {
            assert!(offset >= end && offset.is_multiple_of(CACHE_LINE), "{name}");
            end = offset + bytes;
            assert!(names.insert(name));
            let dv = name == dflash2::DV_HEAD;
            if dv && options != Options::direct() {
                continue;
            }
            let source = c
                .sources(files(&c))
                .source(&spec, name, dv.then_some(full.as_slice()))
                .unwrap();
            assert_eq!(source.len() as u64, bytes, "{name}");
        }
        assert_eq!(names.len(), count);
        assert!(end <= p.storage.weights && p.storage.weights - end < CACHE_LINE);
        assert_eq!(
            names.contains(dflash2::DV_HEAD) && names.contains(dflash2::DV_IDS),
            c.config().nvd > 0
        );
        let reordered: BTreeSet<&str> = p.matrices().collect();
        assert!(reordered.is_subset(&names));
        for name in ["rope128_c", "rope128_s", "df_pred", "df_succ"] {
            assert!(names.contains(name) && !reordered.contains(name));
        }
        // where a context begins is a lane's own, and a slot of linear caches is not
        assert_eq!(names.contains("df_nofix"), c.config().ring == 0);
    }
}

#[test]
fn weights_are_the_recipes_tensors_in_the_layouts_their_readers_use() {
    let spec = spec_35b();
    let dv = mtp::draft_vocab_ids(&spec, DV);
    // The lowest ids, then the control tokens from the lowest EOS id.
    assert_eq!(dv.len() as u64, DV);
    assert_eq!(
        (dv[5], dv[98175], dv[98176], dv[98303]),
        (5, 98175, 248044, 248171)
    );

    // Elements of the large matrices: (output row, input column).
    let fc = [(0, 0), (5, 2048 + 9), (2047, 10239), (100, 3 * 2048)];
    let gate = [(0, 0), (6143, 2047), (17, 1033)];
    // (token id, channel): in the draft vocabulary but for the last.
    let head = [
        (0, 0),
        (5, 7),
        (98175, 2047),
        (248044, 3),
        (248171, 2047),
        (150_000, 1),
    ];
    let (c, raw) = checkpoint(Options::direct(), |t| {
        for (i, &(n, k)) in fc.iter().enumerate() {
            put(
                &mut t.get_mut("fc.weight").unwrap().1,
                n * 10240 + k,
                0x100 + i as u16,
            );
        }
        for (i, &(n, k)) in gate.iter().enumerate() {
            let w = &mut t.get_mut("layers.4.mlp.gate_proj.weight").unwrap().1;
            put(w, n * HIDDEN + k, 0x200 + i as u16);
        }
        let pred = &mut t
            .get_mut("candidate_selector.predecessor_codebook")
            .unwrap()
            .1;
        put(pred, 248_319 * 256 + 255, 0x300);
    });
    let mut full = vec![0u8; 2 * VOCAB * HIDDEN];
    for (i, &(id, channel)) in head.iter().enumerate() {
        put(&mut full, id * HIDDEN + channel, 0x400 + i as u16);
    }
    let p = c.plan(&spec, 4).unwrap();
    let weight = |name: &str| c.weight(&p, &spec, name, Some(&full)).unwrap();
    let raw = |name: &str| raw[name].as_slice();

    // A matrix a product reads: N rows of K become K rows of N.
    let (n, k) = (256, HIDDEN);
    let (packed, source) = (weight("D2_W_k"), raw("layers.2.self_attn.k_proj.weight"));
    assert_eq!(packed.len(), source.len());
    for row in 0..n {
        for column in 0..k {
            assert_eq!(at(&packed, column * n + row), at(source, row * k + column));
        }
    }
    let packed = weight("D4_W_gate");
    assert_eq!(nonzero(&packed), gate.len());
    for (i, &(n, k)) in gate.iter().enumerate() {
        assert_eq!(at(&packed, k * 6144 + n), 0x200 + i as u16);
    }
    // The folded projection: part i is rows i * 2048.. of its bank.
    let packed = weight("df_W_fc");
    assert_eq!(nonzero(&packed), fc.len());
    for (i, &(n, k)) in fc.iter().enumerate() {
        assert_eq!(
            at(
                &packed[k / HIDDEN * 2 * HIDDEN * HIDDEN..],
                k % HIDDEN * HIDDEN + n
            ),
            0x100 + i as u16
        );
    }

    // The draft readout: the vocabulary's rows of the target's matrix, by row of the table.
    let packed = weight(dflash2::DV_HEAD);
    assert_eq!(packed.len() as u64, 2 * DV * HIDDEN as u64);
    assert_eq!(nonzero(&packed), head.len() - 1);
    for (i, &(id, channel)) in head[..head.len() - 1].iter().enumerate() {
        let row = dv.iter().position(|&x| x as usize == id).unwrap();
        assert_eq!(at(&packed, channel * DV as usize + row), 0x400 + i as u16);
    }
    let ids: Vec<u8> = dv.iter().flat_map(|id| id.to_le_bytes()).collect();
    assert_eq!(weight(dflash2::DV_IDS).as_ref(), ids);
    assert_eq!(c.draft_vocab(&spec), dv);

    // What a kernel reads stays as the recipes upload it. The codebooks are
    // indexed by token id and are not copied.
    let pred = weight("df_pred");
    let source = raw("candidate_selector.predecessor_codebook");
    assert!(matches!(&pred, Cow::Borrowed(b) if std::ptr::eq(*b, source)));
    assert_eq!(at(&pred, 248_319 * 256 + 255), 0x300);
    assert_eq!(
        weight("D1_w_in").as_ref(),
        raw("layers.1.input_layernorm.weight")
    );
    assert_eq!(weight("df_w_final").as_ref(), raw("norm.weight"));
    assert_eq!(
        weight("D0_qn_w").as_ref(),
        tables::lane_f32(raw("layers.0.self_attn.q_norm.weight"))
    );
    for (name, conv, side) in [
        ("D3_ac_base1", "attention_conv", 1),
        ("D3_mc_base0", "mlp_conv", 0),
    ] {
        let base = raw(&format!("layers.3.{conv}.base_kernel"));
        assert_eq!(weight(name).as_ref(), tables::conv_base(base, side, HIDDEN));
    }
    let (cos, sin) = tables::rope128_tables(c.config().rope_theta, 4096 + 256).unwrap();
    assert_eq!(weight("rope128_c").as_ref(), tables::f32_bytes(&cos));
    assert_eq!(weight("rope128_s").as_ref(), tables::f32_bytes(&sin));
    // (the bound of a ring is a lane's own, and its zeros mean the first position)
    assert!(c.config().ring > 0 && !p.weights().any(|(name, ..)| name == "df_nofix"));
}

#[test]
fn the_stream_fills_the_weights_where_the_plan_reads_them() {
    let spec = spec_35b();
    let c = plain(Options::direct().full_linear());
    let p = c.plan(&spec, 4).unwrap();
    let slab = slab(&p);
    let mut arena = Arena::hbm(HBM + (8 << 30), 8 << 30).unwrap();
    let external: BTreeMap<String, Span> = p
        .inputs
        .iter()
        .chain(&p.shared)
        .map(|(name, &bytes)| (name.clone(), arena.persistent(bytes, CACHE_LINE).unwrap()))
        .collect();
    let scratch = Arena::sram(SRAM_BYTES)
        .unwrap()
        .persistent(p.scratch_bytes(Layout::Reused), CACHE_LINE)
        .unwrap();
    let bound = p.bind(slab, scratch, Layout::Reused, &external).unwrap();

    let cleared = p.cleared(slab).unwrap();
    assert_eq!(cleared.address(), slab.address() + p.storage.weights);
    assert_eq!(cleared.bytes(), p.storage.caches + p.storage.state);
    for (name, _) in p.storage.tensors() {
        let weight = p.weights().any(|(w, ..)| w == name);
        assert_eq!(
            cleared.contains(bound.tensor(name).unwrap()),
            !weight,
            "{name}"
        );
    }

    let mut end = slab.address();
    let mut seen = BTreeSet::new();
    let loaded = c
        .stream(files(&c), &p, &spec, None, slab, |name, part, bytes| {
            assert_eq!(part, bound.tensor(name).unwrap(), "{name}");
            assert_eq!(part.bytes(), bytes.len() as u64, "{name}");
            assert!(part.address() >= end && !part.overlaps(cleared), "{name}");
            assert!(seen.insert(name.to_owned()), "{name}");
            end = part.address() + part.bytes();
            Ok(())
        })
        .unwrap();
    assert_eq!(loaded.tensors, 94);
    assert_eq!(seen.len(), 94);
    assert_eq!(
        loaded.bytes,
        p.weights().map(|(_, _, bytes)| bytes).sum::<u64>()
    );
    assert!(
        loaded.bytes <= p.storage.weights && p.storage.weights - loaded.bytes < 94 * CACHE_LINE
    );

    // A refused write stops the stream.
    let mut calls = 0;
    let stopped = c.stream(files(&c), &p, &spec, None, slab, |_, _, _| {
        calls += 1;
        Err("stop".into())
    });
    assert_eq!((stopped, calls), (Err("stop".into()), 1));
}

/// A serving engine keeps the plans of its drafter, so they must not keep the files.
#[test]
fn a_load_takes_the_files_and_the_settings_stay() {
    let spec = spec_35b();
    let (mut c, raw) = checkpoint(Options::direct().full_linear(), |_| {});
    let settings = |c: &Checkpoint| (c.config().clone(), c.lmax(), c.draft_vocab(&spec), c.bound(0), c.plan(&spec, 4).unwrap().storage);
    let before = settings(&c);
    let p = c.plan(&spec, 4).unwrap();
    let files = c.take_files().unwrap();
    assert!(c.take_files().is_err(), "the files have one owner");
    assert!(c.weight(&p, &spec, "D0_W_v", None).is_err(), "a plan without its files makes no weight");
    let count = || raw.values().filter(|t| Arc::strong_count(t) > 1).count();
    assert_eq!(count(), raw.len());
    let loaded = c.stream(&files, &p, &spec, None, slab(&p), |_, _, _| Ok(())).unwrap();
    assert_eq!(loaded.tensors, 94);
    // (as behind a load that failed)
    assert!(c.stream(&files, &p, &spec, None, slab(&p), |_, _, _| Err("stop".into())).is_err());
    drop(files);
    assert_eq!(count(), 0, "something still holds a tensor of the closed files");
    assert!(settings(&c) == before);
}

#[test]
fn refuses_what_is_not_a_planned_finite_weight() {
    let spec = spec_35b();
    let c = plain(Options::direct());
    let p = c.plan(&spec, 4).unwrap();
    let weight = |name: &str, readout: Option<&[u8]>| c.weight(&p, &spec, name, readout);
    for name in [
        "D0_kcache",
        "D0_kblk",
        "blk_drafts",
        "W_lm",
        "embed_table",
        "missing",
    ] {
        let e = weight(name, None).unwrap_err();
        assert!(e.contains("not a weight"), "{e}");
    }
    // A draft vocabulary's rows come from the target's whole readout matrix.
    assert!(weight(dflash2::DV_HEAD, None).is_err());
    assert!(weight(dflash2::DV_HEAD, Some(&[0u8; 4096][..])).is_err());
    assert!(weight(dflash2::DV_IDS, None).is_ok());

    // The plan of another run does not take this checkpoint's tensors.
    let linear = bare(Options::direct().full_linear()).unwrap();
    let wide = bare(Options::served(4096, 2048)).unwrap();
    let wide = wide.plan(&spec, 4).unwrap();
    assert!(c.weight(&wide, &spec, "rope128_c", None).is_err());
    assert!(linear.weight(&p, &spec, dflash2::DV_IDS, None).is_err());
    let slab = slab(&p);
    let short = slab.subspan(0, slab.bytes() - CACHE_LINE).unwrap();
    let unaligned = slab.subspan(2, slab.bytes() - 2).unwrap();
    for wrong in [short, unaligned, self::slab(&wide)] {
        assert!(c.stream(files(&c), &p, &spec, None, wrong, |_, _, _| Ok(())).is_err());
        assert!(p.cleared(wrong).is_err());
    }

    // A checkpoint tensor of another shape, a missing one and a nonfinite one.
    let (c, _) = checkpoint(Options::direct(), |t| {
        t.get_mut("layers.0.self_attn.k_proj.weight").unwrap().0 = vec![2048, 256];
        t.remove("layers.1.mlp_conv.base_kernel");
        put(
            &mut t.get_mut("layers.2.input_layernorm.weight").unwrap().1,
            9,
            0x7fc0,
        );
        put(
            &mut t.get_mut("layers.3.self_attn.k_norm.weight").unwrap().1,
            127,
            0xff80,
        );
        put(
            &mut t.get_mut("layers.4.self_attn.v_proj.weight").unwrap().1,
            0,
            0x7f80,
        );
    });
    let p = c.plan(&spec, 4).unwrap();
    for name in ["D0_W_k", "D1_mc_base0", "D2_w_in", "D3_kn_w", "D4_W_v"] {
        assert!(c.weight(&p, &spec, name, None).is_err(), "{name}");
    }
    assert!(c.weight(&p, &spec, "D0_W_v", None).is_ok());
    let failed = c.stream(files(&c), &p, &spec, None, slab, |_, _, _| Ok(()));
    assert!(failed.is_err());

    // Only rings have a context bound.
    let ring = bare(Options::direct()).unwrap();
    let words = |b: [u8; 8]| {
        [b[..4].try_into().unwrap(), b[4..].try_into().unwrap()].map(i32::from_le_bytes)
    };
    assert_eq!(words(ring.bound(0).unwrap()), [-1, -1]);
    assert_eq!(words(ring.bound(1500).unwrap()), [1500, -1]);
    assert!(ring.bound(u64::MAX).is_err());
    assert_eq!(words(linear.bound(0).unwrap()), [-1, -1]);
    assert!(linear.bound(1500).is_err());

    // The target's readout matrix is an untied BF16 [vocab, hidden].
    let target = |dtype: &str, shape: Vec<u64>| {
        let mut store = SafetensorsStore::empty();
        let bytes = Arc::new(vec![0u8; 2 * 4 * HIDDEN]);
        store.add_lazy(
            "lm_head.weight".into(),
            dtype.into(),
            shape,
            Arc::new(Held(bytes)),
        );
        store
    };
    assert!(readout(&SafetensorsStore::empty(), &spec).is_err());
    assert!(readout(&target("BF16", vec![4, 2048]), &spec).is_err());
    assert!(readout(&target("F32", vec![248320, 2048]), &spec).is_err());
    // A tensor the store would have to produce is not a mapped matrix.
    assert!(readout(&target("BF16", vec![248320, 2048]), &spec).is_err());
}

/// The released drafter and its target, read in place. Set `MODEL`
/// to the Qwen4-35B-A3B checkpoint directory and `DRAFT_MODEL` to its
/// DFlash2 drafter's.
#[test]
#[ignore = "needs MODEL and DRAFT_MODEL with the released checkpoints"]
fn the_released_checkpoint_fills_the_slab() {
    let dir = |var: &str| std::path::PathBuf::from(std::env::var(var).expect(var));
    let (model, draft) = (dir("MODEL"), dir("DRAFT_MODEL"));
    let mut spec = crate::engine::model_spec(&model).unwrap();
    spec.moe_routed = true;
    let target = SafetensorsStore::open(&model).unwrap();
    let full = readout(&target, &spec).unwrap();
    let source = SafetensorsStore::open(&draft).unwrap();
    let raw = |name: &str| source.tensor_bytes(name).unwrap().unwrap();

    // The draft vocabulary of this target: the 98176 lowest ids, then the
    // 128 ids from its lowest EOS id.
    let eos = *spec.eos_token_ids.iter().min().unwrap();
    println!("target eos ids {:?}", spec.eos_token_ids);
    let c = Checkpoint::open(&draft, &spec, Options::direct()).unwrap();
    assert_eq!(*c.config(), {
        let mut dc = drafter_cfg();
        dc.nvd = DV;
        dc.ring = 2432;
        dc
    });
    let dv = c.draft_vocab(&spec);
    assert_eq!(dv.len() as u64, DV);
    assert!(dv[..98176].iter().copied().eq(0..98176));
    assert!(dv[98176..].iter().copied().eq(eos..eos + 128));
    println!(
        "mask id {} is {}in the draft vocabulary",
        c.config().mask_id,
        if dv.contains(&c.config().mask_id) {
            ""
        } else {
            "not "
        }
    );

    for (label, options, count) in [
        ("direct", Options::direct(), 95),
        (
            "full vocabulary, linear caches",
            Options::direct().full_linear(),
            94,
        ),
        (
            "served 4096 tokens, tiles of 2048",
            Options::served(4096, 2048),
            96,
        ),
    ] {
        let c = Checkpoint::open(&draft, &spec, options).unwrap();
        let p = c.plan(&spec, 4).unwrap();
        for rows in [2, 8] {
            assert_eq!(c.plan(&spec, rows).unwrap().storage, p.storage);
        }
        let slab = slab(&p);
        let matrices: BTreeSet<&str> = p.matrices().collect();
        let mut end = slab.address();
        let mut by_kind = BTreeMap::<&str, (usize, u64)>::new();
        let loaded = c
            .stream(files(&c), &p, &spec, Some(full), slab, |name, part, bytes| {
                assert!(part.address() >= end && slab.contains(part), "{name}");
                assert_eq!(part.bytes(), bytes.len() as u64, "{name}");
                end = part.address() + part.bytes();
                let kind = if name == dflash2::DV_HEAD {
                    // Row r of the table is token dv[r] of the target's matrix.
                    for (row, &id) in dv
                        .iter()
                        .enumerate()
                        .step_by(97)
                        .chain([(98303, &dv[98303])])
                    {
                        for channel in (row % 7..HIDDEN).step_by(61) {
                            assert_eq!(
                                at(bytes, channel * DV as usize + row),
                                at(full, id as usize * HIDDEN + channel)
                            );
                        }
                    }
                    "draft readout"
                } else if name == dflash2::DV_IDS {
                    assert!(bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|x| i32::from_le_bytes(*x))
                        .eq(dv.iter().copied()));
                    "draft ids"
                } else if matrices.contains(name) {
                    "matrix"
                } else {
                    "table"
                };
                let e = by_kind.entry(kind).or_default();
                e.0 += 1;
                e.1 += part.bytes();
                Ok(())
            })
            .unwrap();
        assert_eq!(loaded.tensors, count);
        assert_eq!(
            end,
            slab.address() + p.weights().last().map(|(_, o, b)| o + b).unwrap()
        );
        println!(
            "{label}: lmax {} nvd {} ring {} | slab {} = weights {} + caches {} + state {} | wrote {} tensors, {} bytes | {by_kind:?}",
            c.lmax(),
            c.config().nvd,
            c.config().ring,
            p.storage.bytes(),
            p.storage.weights,
            p.storage.caches,
            p.storage.state,
            loaded.tensors,
            loaded.bytes
        );
    }

    // Every matrix of the checkpoint against its own bytes, element by element.
    let c = Checkpoint::open(&draft, &spec, Options::direct().full_linear()).unwrap();
    let p = c.plan(&spec, 4).unwrap();
    let mut checked = 0u64;
    for name in p.matrices() {
        let packed = c.weight(&p, &spec, name, None).unwrap();
        let (file, n, k) = match name.split_once('_') {
            Some(("df", "W_fc")) => ("fc.weight".to_owned(), 2048, 10240),
            Some(("df", "W_hp")) => (
                "candidate_selector.hidden_projection.weight".to_owned(),
                256,
                2048,
            ),
            Some((layer, what)) => {
                let (key, n, k) = match what {
                    "W_q" => ("self_attn.q_proj", 2048, 2048),
                    "W_k" => ("self_attn.k_proj", 256, 2048),
                    "W_v" => ("self_attn.v_proj", 256, 2048),
                    "W_o" => ("self_attn.o_proj", 2048, 2048),
                    "W_gate" => ("mlp.gate_proj", 6144, 2048),
                    "W_up" => ("mlp.up_proj", 6144, 2048),
                    "W_down" => ("mlp.down_proj", 2048, 6144),
                    "W_ac" => ("attention_conv.kernel_projection", 512, 2048),
                    "W_mc" => ("mlp_conv.kernel_projection", 512, 2048),
                    other => panic!("{other}"),
                };
                (format!("layers.{}.{key}.weight", &layer[1..]), n, k)
            }
            None => panic!("{name}"),
        };
        let source = raw(&file);
        assert_eq!(
            (packed.len(), source.len()),
            (2 * n * k, 2 * n * k),
            "{name}"
        );
        for row in 0..n {
            for column in 0..k {
                if at(&packed, column * n + row) != at(source, row * k + column) {
                    panic!("{name} [{row}, {column}]");
                }
            }
        }
        checked += (n * k) as u64;
    }
    assert_eq!(p.matrices().count(), 47);
    println!("47 matrices, {checked} elements equal the checkpoint's");
}
