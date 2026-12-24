use super::{contract, embed, Rows, RESIDUAL_ROW};
use crate::{
    engine::qwen4::{
        direct::{experts, point, Program},
        graphs,
        tests::spec_35b,
    },
    synapse::{
        ffi::SynDataType,
        graph::{GraphBuilder, TensorId},
        ops::u32_params,
    },
};
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE, SRAM_BYTES},
    kernel::Kernel,
    packets::PacketError,
    tpc::{
        Cache,
        Element::{Bf16, F32, I32},
        Operand::{Input, Output},
        Tensor, KERNEL_BYTES,
    },
};
use std::{collections::BTreeMap, path::PathBuf};

const HBM: u64 = 0x1001_6000_0000_0000;

// The greedy batched step is the reference for `rows` lanes of one token.
fn graph(rows: Rows) -> GraphBuilder {
    let lanes = u64::from(rows.get());
    graphs::build_q4_batched_decode_step_graph_mode(
        &spec_35b(),
        4096,
        1,
        lanes,
        true,
        false,
        true,
        &[],
    )
}

// Bind every operand of the real graph to its own cache-aligned span.
fn cases(rows: Rows) -> BTreeMap<String, (Program, Vec<Tensor>)> {
    let graph = graph(rows);
    let r = rows.get();
    let mut arena = Arena::hbm(HBM, 1 << 34).unwrap();
    let mut spans: BTreeMap<String, Span> = BTreeMap::new();
    let mut cases = BTreeMap::new();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for n in graph.node_io_views() {
        let Some(p) = contract(n.guid, rows) else {
            continue;
        };
        let params: &[u32] = match n.guid {
            "silu_fwd_bf16" => &[],
            "gaudium_moe_act" => &[512, 256],
            "argmax_fwd_bf16" => &[0],
            _ => panic!("unexpected point operation {}", n.guid),
        };
        assert_eq!(graph.node_params(n.name).unwrap(), u32_params(params));
        // The same file, text digest, operand order and scalars as one row.
        let one = point::contract(n.guid).unwrap();
        assert_eq!(
            (p.file, p.spec.text_sha384, p.spec.operands, p.scalars),
            (
                one.file,
                one.spec.text_sha384,
                one.spec.operands,
                one.scalars
            ),
        );
        assert_eq!(p.spec.scalar_words, p.scalars.len());
        let mut args = vec![];
        let mut ops = vec![];
        for (index, t) in n.inputs.iter().chain(&n.outputs).enumerate() {
            let element = match graph.tensor_dtype(TensorId(t.id)) {
                SynDataType::Bf16 => Bf16,
                SynDataType::Float => F32,
                SynDataType::Int32 => I32,
                _ => panic!("unexpected type for {}", t.name),
            };
            ops.push(if index < n.inputs.len() {
                Input(element)
            } else {
                Output(element)
            });
            let span = *spans.entry(t.name.to_owned()).or_insert_with(|| {
                let size = t.bytes.next_multiple_of(CACHE_LINE);
                let line = arena.persistent(size, CACHE_LINE).unwrap();
                line.subspan(0, t.bytes).unwrap()
            });
            let mut dims: Vec<_> = t.dims.iter().map(|&d| u32::try_from(d).unwrap()).collect();
            // Each graph operand has one dense column per token row.
            assert_eq!(dims.last(), Some(&r), "{}", t.name);
            if n.guid == "silu_fwd_bf16" {
                assert_eq!(dims, [256, r]);
                dims = vec![256 * r, 1];
            }
            args.push(Tensor::dense(span, &dims).unwrap());
        }
        assert_eq!(ops, p.spec.operands);
        (p.spec.validate)(&args, p.scalars, &p.space).unwrap_or_else(|e| panic!("{}: {e}", n.name));
        *counts.entry(n.guid.to_owned()).or_default() += 1;
        cases.entry(n.guid.to_owned()).or_insert((p, args));
    }
    let count = |guid: &str| counts.get(guid).copied().unwrap_or(0);
    assert_eq!(
        [
            count("silu_fwd_bf16"),
            count("gaudium_moe_act"),
            count("argmax_fwd_bf16")
        ],
        [81, 40, 1]
    );
    assert_eq!(cases.len(), 3);
    cases
}

#[test]
fn only_admitted_widths_have_contracts() {
    for rows in [0, 1, 3, 5, 6, 7, 9, 15, 17, 33, 65, u64::MAX] {
        assert!(Rows::new(rows).is_err(), "{rows}");
    }
    assert_eq!(Rows::new(2), Ok(Rows::TWO));
    assert_eq!(Rows::new(4), Ok(Rows::FOUR));
    assert_eq!(Rows::new(16), Ok(Rows::SIXTEEN));
    assert_eq!(Rows::ALL.map(Rows::get), [2, 4, 8, 16, 32, 64]);
    assert_eq!(Rows::FOUR.bytes(2048, 2), 16384);
    for rows in Rows::ALL {
        // Routes stay with their one-row contracts and their own planner.
        for guid in [
            "gather_fwd_bf16",
            "gaudium_moe_route",
            "gaudium_moe_wave_plan",
            "gaudium_moe_mgather",
            "gaudium_moe_wave_plan_fp8",
            "concat",
        ] {
            assert!(contract(guid, rows).is_none(), "{guid}");
        }
    }
}

#[test]
fn row_contracts_accept_only_the_batched_graph_shapes_and_grids() {
    let mut all = vec![];
    for rows in Rows::ALL {
        let r = rows.get();
        for (guid, (p, args)) in cases(rows) {
            let check = p.spec.validate;
            assert!(p
                .spec
                .authenticate(Kernel::binary(&[0; 32]).unwrap())
                .is_err());
            assert!(check(&args[1..], p.scalars, &p.space).is_err());
            let mut wrong = p.scalars.to_vec();
            wrong.push(0);
            assert!(check(&args, &wrong, &p.space).is_err());
            for i in 0..p.scalars.len() {
                let mut changed = p.scalars.to_vec();
                changed[i] ^= 1;
                assert!(check(&args, &changed, &p.space).is_err());
            }
            // One whole box per TPC in a single round, at most 24 boxes.
            let mut grid = experts::ONE;
            match guid.as_str() {
                "silu_fwd_bf16" => grid.grid[0] = 2 * r,
                "gaudium_moe_act" => grid.grid[1] = r,
                "argmax_fwd_bf16" => grid.grid[0] = r,
                _ => unreachable!(),
            }
            if r >= 16 {
                match guid.as_str() {
                    "silu_fwd_bf16" => grid.box_size[0] = r / 8,
                    "gaudium_moe_act" => grid.box_size[1] = r / 16,
                    "argmax_fwd_bf16" => grid.box_size[0] = r / 16,
                    _ => unreachable!(),
                }
            }
            assert_eq!(p.space, grid);
            let boxes: u32 = (0..5)
                .map(|i| p.space.grid[i].div_ceil(p.space.box_size[i]))
                .product();
            assert!(boxes <= 24);
            for axis in 0..2 {
                grid = p.space;
                grid.base[axis] = 1;
                assert!(check(&args, p.scalars, &grid).is_err());
                grid = p.space;
                grid.grid[axis] += 1;
                assert!(check(&args, p.scalars, &grid).is_err());
                grid = p.space;
                grid.box_size[axis] += 1;
                assert!(check(&args, p.scalars, &grid).is_err());
            }
            grid = p.space;
            grid.first_tpc = 1;
            assert!(check(&args, p.scalars, &grid).is_err());
            // The one-row grid would leave every later row unwritten.
            let one = point::contract(&guid).unwrap();
            assert!(check(&args, p.scalars, &one.space).is_err());
            assert!((one.spec.validate)(&args, one.scalars, &one.space).is_err());
            assert!((one.spec.validate)(&args, p.scalars, &p.space).is_err());
            for (i, arg) in args.iter().enumerate() {
                let mut malformed = args.clone();
                malformed[i].stride[0] = 2;
                assert!(check(&malformed, p.scalars, &p.space).is_err());
                malformed[i] = *arg;
                malformed[i].size[1] += 1;
                assert!(check(&malformed, p.scalars, &p.space).is_err());
                malformed[i] = *arg;
                malformed[i].size[0] -= 1;
                assert!(check(&malformed, p.scalars, &p.space).is_err());
                malformed[i] = *arg;
                let bytes = arg.buffer.bytes();
                malformed[i].buffer = arg.buffer.subspan(0, bytes - 1).unwrap();
                assert!(check(&malformed, p.scalars, &p.space).is_err());
                malformed[i].buffer = Arena::hbm(HBM + (1 << 35) + 4, bytes).unwrap().backing();
                assert!(check(&malformed, p.scalars, &p.space).is_err());
                // A pitched row view is not the dense activation.
                if arg.size[1] > 1 {
                    malformed[i] = *arg;
                    malformed[i].stride[1] += 64;
                    assert!(check(&malformed, p.scalars, &p.space).is_err());
                }
            }
            // SRAM placements satisfy the same contract.
            let mut sram = Arena::sram(SRAM_BYTES).unwrap();
            let moved: Vec<_> = args
                .iter()
                .map(|a| Tensor {
                    buffer: sram
                        .scratch(a.buffer.bytes().next_multiple_of(CACHE_LINE), CACHE_LINE)
                        .and_then(|s| s.subspan(0, a.buffer.bytes()))
                        .unwrap_or(a.buffer),
                    ..*a
                })
                .collect();
            check(&moved, p.scalars, &p.space).unwrap();
            all.push((rows, guid, p, args));
        }
    }
    // Arguments of one row count never satisfy the other row count.
    for (rows, guid, p, _) in &all {
        for (other, name, _, args) in &all {
            if name == guid && other != rows {
                assert!((p.spec.validate)(args, p.scalars, &p.space).is_err());
            }
        }
    }
}

#[test]
fn every_embedding_row_is_one_checked_single_token_launch() {
    let table = Arena::hbm(HBM, 2 * 2048 * u64::from(point::TABLE_ROWS)).unwrap().backing();
    for rows in Rows::ALL {
        let r = u64::from(rows.get());
        let mut hbm = Arena::hbm(HBM + (1 << 32), 1 << 20).unwrap();
        let ids = hbm.persistent(r * CACHE_LINE, CACHE_LINE).unwrap();
        let mut sram = Arena::sram(SRAM_BYTES).unwrap();
        let residual = sram.scratch(r * RESIDUAL_ROW, CACHE_LINE).unwrap();
        let (program, launches) = embed(rows, table, ids, residual).unwrap();
        let one = point::lookup();
        assert_eq!(program.file, one.file);
        assert_eq!(program.space, one.space);
        assert_eq!(launches.len() as u64, r);
        let whole = Tensor::dense(residual, &[8192, rows.get()]).unwrap();
        let mut end = residual.address();
        for (row, [weights, id, out]) in launches.iter().enumerate() {
            let row = row as u64;
            (one.spec.validate)(&[*weights, *id, *out], one.scalars, &one.space).unwrap();
            assert_eq!(weights.buffer, table);
            assert_eq!(id.buffer.address(), ids.address() + row * CACHE_LINE);
            assert_eq!(id.buffer.bytes(), 4);
            // Row `t` of the dense `[8192, rows]` residual, nothing else.
            assert_eq!(out.buffer.address(), end);
            assert_eq!(
                out.buffer.address() - residual.address(),
                2 * row * u64::from(whole.stride[1])
            );
            assert_eq!(out.buffer.bytes(), RESIDUAL_ROW);
            assert!(residual.contains(out.buffer));
            end += out.buffer.bytes();
            for [_, other_id, other] in &launches[..row as usize] {
                assert!(!other.buffer.overlaps(out.buffer));
                assert!(!other_id.buffer.overlaps(id.buffer));
            }
        }
        assert_eq!(end, residual.address() + residual.bytes());
        let job = Err(PacketError::Job);
        // Token IDs packed as one `[rows]` vector cannot start a tensor each.
        let packed = ids.subspan(0, 4 * r).unwrap();
        assert_eq!(embed(rows, table, packed, residual).map(|_| ()), job);
        let long = hbm.persistent((r + 1) * CACHE_LINE, CACHE_LINE).unwrap();
        assert_eq!(embed(rows, table, long, residual).map(|_| ()), job);
        let short = residual
            .subspan(0, residual.bytes() - RESIDUAL_ROW)
            .unwrap();
        assert_eq!(embed(rows, table, ids, short).map(|_| ()), job);
        let odd = Arena::hbm(ids.address() + (1 << 16) + 4, ids.bytes()).unwrap();
        assert!(embed(rows, table, odd.backing(), residual).is_err());
        let small = table.subspan(0, table.bytes() - 2).unwrap();
        assert!(embed(rows, small, ids, residual).is_err());
    }
}

#[test]
#[ignore = "host only, requires GAUDIUM_KERNELS with the release objects"]
fn release_objects_authenticate_and_table_free_rows_encode_launches() {
    let dir = PathBuf::from(std::env::var_os("GAUDIUM_KERNELS").unwrap());
    let code = Arena::hbm(HBM + (1 << 36), KERNEL_BYTES).unwrap().backing();
    for rows in Rows::ALL {
        for (guid, (p, args)) in cases(rows) {
            let data = experts::object(&dir, p.file).unwrap();
            let kernel = experts::checked(&data, p.file, p.spec).unwrap();
            let h6 = guid != "argmax_fwd_bf16";
            assert_eq!(kernel.needs_h6(), h6, "{guid}");
            assert_eq!(kernel.small_vlm(), h6, "{guid}");
            let mut owned: Vec<_> = args.iter().map(|a| a.buffer).collect();
            owned.push(code);
            let launch = kernel.launch(&owned, code, &args, p.scalars, p.space, Cache::Prefetch);
            // Lookup kernels are encoded only by the session that owns H6.
            assert_eq!(launch.is_ok(), !h6, "{guid}");
        }
        let table = Arena::hbm(HBM, 2 * 2048 * u64::from(point::TABLE_ROWS)).unwrap().backing();
        let mut hbm = Arena::hbm(HBM + (1 << 32), 1 << 20).unwrap();
        let ids = hbm
            .persistent(u64::from(rows.get()) * CACHE_LINE, CACHE_LINE)
            .unwrap();
        let residual = Arena::sram(SRAM_BYTES)
            .unwrap()
            .scratch(u64::from(rows.get()) * RESIDUAL_ROW, CACHE_LINE)
            .unwrap();
        let (p, launches) = embed(rows, table, ids, residual).unwrap();
        let data = experts::object(&dir, p.file).unwrap();
        let kernel = experts::checked(&data, p.file, p.spec).unwrap();
        assert!(!kernel.needs_h6());
        for args in launches {
            kernel
                .launch(
                    &[table, ids, residual, code],
                    code,
                    &args,
                    p.scalars,
                    p.space,
                    Cache::Prefetch,
                )
                .unwrap();
        }
    }
}
