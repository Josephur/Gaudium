use super::*;
use crate::{
    engine::qwen4::{
        direct::{experts, planner::DecodePlan},
        graphs,
        tests::spec_35b,
    },
    synapse::{ffi::SynDataType, graph::TensorId, ops::u32_params},
};
use g2cf_exec::{
    arena::{Arena, SRAM_BYTES},
    kernel::Kernel,
    packets::PacketError,
    tpc::{Cache, Tensor, KERNEL_BYTES},
};
use std::{collections::BTreeMap, path::PathBuf};

const MODEL: u64 = 0x1001_6000_0000_0000;

// Use the real graph and planner for both state parities. Keep one set of
// arguments per GUID for negative cases and optional release authentication.
fn cases() -> BTreeMap<String, (Program, Vec<Tensor>)> {
    let spec = spec_35b();
    let plan = DecodePlan::build(&spec).unwrap();
    let model = Arena::hbm(MODEL, plan.storage.bytes()).unwrap().backing();
    let bindings = plan.bind_storage(model).unwrap();
    let graph = graphs::build_q4_direct_decode_step_graph(&spec, 4096, 1);
    let mut cases = BTreeMap::new();
    let mut count = 0;
    for node in graph.node_io_views() {
        let sequence = [
            "gaudium_gdn_",
            "gaudium_qsa_",
            "gaudium_attn_",
            "gaudium_ple_",
        ]
        .iter()
        .any(|p| node.guid.starts_with(p));
        let Some(p) = contract(node.guid) else {
            assert!(!sequence, "missing {}", node.guid);
            continue;
        };
        assert!(sequence);
        count += 1;
        let fields = node.inputs.iter().chain(&node.outputs);
        let operands: Vec<_> = fields
            .clone()
            .enumerate()
            .map(|(i, t)| {
                let element = match graph.tensor_dtype(TensorId(t.id)) {
                    SynDataType::Bf16 => Bf16,
                    SynDataType::Float => F32,
                    SynDataType::Int32 => I32,
                    _ => panic!("unexpected dtype for {}", t.name),
                };
                if i < node.inputs.len() {
                    Input(element)
                } else {
                    Output(element)
                }
            })
            .collect();
        assert_eq!(p.spec.operands, operands, "{}", node.name);
        assert_eq!(p.spec.scalar_words, p.scalars.len());
        // The glue augments graph parameters with sizes and derived constants.
        let params = match node.guid {
            "gaudium_gdn_prep" | "gaudium_gdn_post" | "gaudium_ple_conv" => {
                &p.scalars[1..]
            }
            "gaudium_gdn_gate" | "gaudium_gdn_grid" | "gaudium_ple_gate" | "gaudium_attn_post_f32" => &[],
            "gaudium_attn_prep" => &p.scalars[1..2],
            "gaudium_qsa_gather" => &p.scalars[1..3],
            _ => p.scalars,
        };
        assert_eq!(
            graph.node_params(node.name).unwrap(),
            u32_params(params),
            "{}",
            node.name
        );
        let [args, _] = [false, true].map(|parity| {
            let args = fields
                .clone()
                .map(|t| {
                    let span = bindings.tensor(t.name, parity).unwrap();
                    assert_eq!(span.bytes(), t.bytes, "{}", t.name);
                    let dims: Vec<_> = t.dims.iter().map(|&d| u32::try_from(d).unwrap()).collect();
                    Tensor::dense(span, &dims).unwrap()
                })
                .collect::<Vec<_>>();
            (p.spec.validate)(&args, p.scalars, &p.space)
                .unwrap_or_else(|e| panic!("{}: {e}", node.name));
            args
        });
        cases.entry(node.guid.to_owned()).or_insert((p, args));
    }
    assert_eq!((count, cases.len()), (202, 14));
    cases
}

#[test]
fn wave_decode_contracts_reject_altered_views_scalars_partitions_and_code() {
    let cases = cases();
    assert_eq!(
        cases["gaudium_ple_gate"].0.scalars,
        [2048, (1.0 / 2048f32.sqrt()).to_bits()]
    );
    assert_eq!(cases["gaudium_qsa_gather"].0.scalars, [1, 0, 512, 24, 12]);
    assert_eq!(cases["gaudium_attn_prep"].0.scalars, [1, 0, 1, 4096]);
    for (guid, (p, args)) in cases {
        let check = p.spec.validate;
        assert!(p
            .spec
            .authenticate(Kernel::binary(&[0; 32]).unwrap())
            .is_err());
        assert!(check(&args[1..], p.scalars, &p.space).is_err());
        assert!(check(&args, &[], &p.space).is_err());
        for i in 0..p.scalars.len() {
            let mut changed = p.scalars.to_vec();
            changed[i] ^= 1;
            assert!(check(&args, &changed, &p.space).is_err());
        }
        for i in 0..args.len() {
            let mut wrong = args.clone();
            wrong[i].size[0] += 1;
            assert!(check(&wrong, p.scalars, &p.space).is_err());
            wrong[i] = args[i];
            wrong[i].stride[0] += 1;
            assert!(check(&wrong, p.scalars, &p.space).is_err());
            wrong[i] = args[i];
            let b = args[i].buffer;
            let extended = Arena::hbm(MODEL, b.bytes() + 1).unwrap().backing();
            for buffer in [
                b.subspan(0, b.bytes() - 1).unwrap(),
                extended,
                extended.subspan(1, b.bytes()).unwrap(),
            ] {
                wrong[i].buffer = buffer;
                assert!(check(&wrong, p.scalars, &p.space).is_err());
            }
        }
        if matches!(guid.as_str(), "gaudium_qsa_score" | "gaudium_qsa_select") {
            let mut wrong = args.clone();
            wrong[2].buffer = Arena::hbm(MODEL, 4).unwrap().backing();
            assert_ne!(wrong[1], wrong[2]);
            assert!(check(&wrong, p.scalars, &p.space).is_err());
        }
        // Independently check the index geometry returned by the glue.
        let [x, y] = match guid.as_str() {
            "gaudium_gdn_prep" | "gaudium_ple_conv" => [64, 1],
            "gaudium_gdn_grid" => [16, 1],
            "gaudium_gdn_post" => [32, 1],
            "gaudium_ple_gate" => [4, 1],
            "gaudium_attn_prep" => [18, 1],
            "gaudium_qsa_gather" => [1, 24],
            "gaudium_qsa_sp_softmax" | "gaudium_attn_post_f32" => [16, 1],
            "gaudium_qsa_sp_out" => [8, 2],
            _ => [1, 1],
        };
        assert_eq!(p.space.grid, [x, y, 1, 1, 1], "{guid}");
        assert_eq!(p.space.base, [0; 5]);
        assert_eq!(p.space.first_tpc, 0);
        let mut boxes = 1;
        for (dim, width) in p.space.grid.into_iter().zip(p.space.box_size) {
            assert_eq!(dim % width, 0);
            boxes *= dim / width;
        }
        assert!((1..=24).contains(&boxes));
        let mut altered = [p.space; 4];
        altered[0].base[0] += 1;
        altered[1].grid[0] += 1;
        altered[2].box_size[0] += 1;
        altered[3].first_tpc += 1;
        for wrong in altered {
            assert!(check(&args, p.scalars, &wrong).is_err());
        }
    }
}

#[test]
#[ignore = "host only, requires GAUDIUM_KERNELS with the release objects"]
fn release_objects_authenticate_and_require_the_expected_vlm_mode() {
    let dir = PathBuf::from(std::env::var_os("GAUDIUM_KERNELS").unwrap());
    let hbm = Arena::hbm(MODEL, 128 << 30).unwrap().backing();
    let code = hbm
        .subspan(hbm.bytes() - KERNEL_BYTES, KERNEL_BYTES)
        .unwrap();
    let owned = [hbm, Arena::sram(SRAM_BYTES).unwrap().backing()];
    for (guid, (p, args)) in cases() {
        let data = experts::object(&dir, p.file).unwrap();
        let program = experts::checked(&data, p.file, p.spec).unwrap();
        let h6 = !matches!(
            guid.as_str(),
            "gaudium_gdn_grid"
                | "gaudium_qsa_score"
                | "gaudium_qsa_select"
                | "gaudium_qsa_gather"
                | "gaudium_qsa_sp_softmax"
        );
        assert_eq!(program.needs_h6(), h6, "{guid}");
        assert_eq!(program.small_vlm(), h6, "{guid}");
        let launch = program.launch(&owned, code, &args, p.scalars, p.space, Cache::Prefetch);
        if h6 {
            assert!(matches!(launch, Err(PacketError::Sync)));
        } else {
            assert!(!launch.unwrap().small_vlm());
        }
    }
}

#[test]
fn every_legal_context_scores_the_full_indexer_with_one_compact_query() {
    for chunks in 1..=256u32 {
        let ctx = u64::from(chunks) * 4096;
        let score = contract_ctx("gaudium_qsa_score", ctx).unwrap();
        let query = contract_ctx("gaudium_attn_prep", ctx).unwrap();
        assert_eq!(query.scalars, &[1, 0, 1, 4096]);
        assert_eq!(score.space.grid, [chunks, 1, 1, 1, 1]);
        let width = score.space.box_size[0];
        let boxes = chunks.div_ceil(width);
        assert!(boxes <= 24);
        let mut covered = 0;
        for i in 0..boxes {
            assert_eq!(covered, 1024 * i * width);
            covered += 1024 * width.min(chunks - i * width);
        }
        assert_eq!(u64::from(covered), ctx / 4);
        let tensor = |off, dims: &[u32]| {
            let bytes = 4 * dims.iter().copied().map(u64::from).product::<u64>();
            let span = Arena::hbm(MODEL + off, bytes).unwrap().backing();
            Tensor::dense(span, dims).unwrap()
        };
        let cursor = tensor(0, &[1]);
        let args = [
            tensor(4096, &[covered, 4]),
            cursor,
            cursor,
            tensor(8 << 20, &[covered, 1]),
        ];
        let check = score.spec.validate;
        check(&args, score.scalars, &score.space).unwrap();
        if chunks > 1 {
            assert!(check(&args, score.scalars, &ONE).is_err());
        }
        let mut wrong = args;
        wrong[2] = tensor(128, &[1]);
        assert!(check(&wrong, score.scalars, &score.space).is_err());
        wrong = args;
        wrong[3].stride[1] += 1;
        assert!(check(&wrong, score.scalars, &score.space).is_err());
        assert!(check(&args, &[0, 0, 513], &score.space).is_err());
        assert!(check(&args[..3], score.scalars, &score.space).is_err());
    }
    for ctx in [0, 4095, 4097, 12289, 1048576 + 4096, u64::MAX] {
        assert!(contract_ctx("gaudium_qsa_score", ctx).is_none());
    }
}

#[test]
fn every_replay_grid_fits_and_covers_each_real_query_and_history_chunk() {
    for rows in [1, 2, 4, 8, 16, 32, 64] {
        for chunks in 2..=MAX_CHUNKS {
            let ctx = u64::from(CHUNK) * u64::from(chunks);
            let program = replay_ctx("gaudium_qsa_score", rows, ctx).unwrap();
            let s = program.space;
            assert_eq!(s.grid, [chunks, rows as u32, 1, 1, 1]);
            let count = s.grid[0].div_ceil(s.box_size[0]) * s.grid[1].div_ceil(s.box_size[1]);
            assert!((1..=24).contains(&count));
        }
    }
    for rows in [0, 3, 15, 17, 65] {
        assert!(replay_ctx("gaudium_qsa_score", rows, 12288).is_none());
    }
    // Verify multi-chunk validation across all five QSA/attention contracts at 16 rows.
    for chunks in [1u32, 2, 8, 33, 65, 256] {
        let ctx = u64::from(CHUNK) * u64::from(chunks);
        let blocks = chunks * BLOCKS;
        let score = replay_ctx("gaudium_qsa_score", 16, ctx).unwrap();
        assert_eq!(score.space.grid, [chunks, 16, 1, 1, 1]);
        assert_eq!(score.space.box_size, [chunks, 1, 1, 1, 1]);
        let mut arena = Arena::hbm(MODEL, 1 << 30).unwrap();
        let make = |arena: &mut Arena, bytes_per: u64, dims: &[u32]| {
            let total = bytes_per * dims.iter().copied().map(u64::from).product::<u64>();
            Tensor::dense(arena.persistent(total, 128).unwrap(), dims).unwrap()
        };
        let cursor = make(&mut arena, 4, &[1]);
        let args = [
            make(&mut arena, 4, &[blocks, 64]),
            cursor,
            cursor,
            make(&mut arena, 4, &[blocks, 16]),
        ];
        (score.spec.validate)(&args, score.scalars, &score.space).unwrap();
        let mut bad = args;
        bad[3].size[1] = 32;
        assert!((score.spec.validate)(&bad, score.scalars, &score.space).is_err());
        for guid in [
            "gaudium_attn_prep",
            "gaudium_qsa_prep",
            "gaudium_qsa_select",
            "gaudium_qsa_gather",
        ] {
            let p = replay_ctx(guid, 16, ctx).unwrap();
            let count: u32 = p
                .space
                .grid
                .into_iter()
                .zip(p.space.box_size)
                .map(|(g, b)| g.div_ceil(b))
                .product();
            assert!((1..=24).contains(&count), "{guid} chunks={chunks}");
        }
    }
}

#[test]
fn slot_replay_fails_closed_outside_two_slot_4k_ring4_geometry() {
    for rows in [1u64, 4u64] {
        for guid in [
            "gaudium_gdn_prep",
            "gaudium_gdn_gate",
            "gaudium_gdn_grid",
            "gaudium_ple_conv",
            "gaudium_attn_prep",
            "gaudium_qsa_prep",
            "gaudium_qsa_score",
            "gaudium_qsa_select",
            "gaudium_qsa_gather",
            "gaudium_qsa_sp_softmax",
            "gaudium_qsa_sp_out",
            "gaudium_attn_post_f32",
            "gaudium_accept_t",
        ] {
            assert!(slot_replay(guid, rows, 4, 4096).is_some(), "{guid} r={rows}");
            assert!(slot_replay(guid, rows, 64, 4096).is_none());
            assert!(slot_replay(guid, rows, 4, 8192).is_none());
            assert!(slot_replay(guid, rows, 4, 2048).is_none());
        }
        // Shared sequence ops must never bind through per-slot replay.
        assert!(slot_replay("gaudium_gdn_post", rows, 4, 4096).is_none());
        assert!(slot_replay("gaudium_ple_gate", rows, 4, 4096).is_none());
        assert!(slot_replay("gaudium_gdn_f32v", rows, 4, 4096).is_none());
    }
    for bad_rows in [0, 2, 3, 8, 32, 64] {
        assert!(slot_replay("gaudium_gdn_grid", bad_rows, 4, 4096).is_none());
    }
}
