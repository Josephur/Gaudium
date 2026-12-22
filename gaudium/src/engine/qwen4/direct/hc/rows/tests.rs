use super::{contract, injection_bytes, inventory, reserve, Operand, INJECTION, INJECTION_PITCH};
use crate::engine::qwen4::{
    direct::{
        experts::{self, ONE},
        hc::{self, Kind, Node, KINDS},
        point::rows::Rows,
    },
    graphs,
    tests::spec_35b,
};
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE, SRAM_BYTES},
    kernel::Kernel,
    packets::PacketError,
    tpc::{Cache, Tensor, KERNEL_BYTES},
};
use std::{collections::BTreeMap, path::PathBuf};

const HBM: u64 = 0x1001_6000_0000_0000;

fn nodes(rows: Rows) -> Vec<Node> {
    let lanes = u64::from(rows.get());
    let spec = spec_35b();
    let g = graphs::build_q4_batched_decode_step_graph_mode(
        &spec,
        4096,
        1,
        lanes,
        true,
        false,
        true,
        &[],
    );
    let mut nodes = vec![];
    for n in g.node_io_views() {
        // The one-row constructor never accepts a multi-row operand.
        if Kind::for_guid(n.guid).is_some() {
            assert!(Node::from_graph(&g, &n).is_err(), "{}", n.name);
        }
        nodes.extend(Node::from_rows(&g, &n, rows).unwrap());
    }
    inventory(&nodes).unwrap();
    assert!(inventory(&nodes[1..]).is_err());
    nodes
}

// Every activation and weight gets its own cache-aligned reservation.
fn bind<'a>(
    arena: &mut Arena,
    spans: &mut BTreeMap<String, Span>,
    operands: &[Operand<'a>],
) -> Vec<Tensor> {
    let bind = |o: &Operand<'a>| {
        let size = 2 * u64::from(o.dims[0]) * u64::from(o.dims[1]);
        let span = *spans.entry(o.name.to_owned()).or_insert_with(|| {
            let whole = arena
                .persistent(reserve(o.dims, o.dims[0]), CACHE_LINE)
                .unwrap();
            whole.subspan(0, size).unwrap()
        });
        assert_eq!(span.bytes(), size, "{}", o.name);
        Tensor::dense(span, &o.dims).unwrap()
    };
    operands.iter().map(bind).collect()
}

#[test]
fn row_programs_accept_only_the_batched_graph_operands() {
    for rows in Rows::ALL {
        let r = rows.get();
        let mut arena = Arena::hbm(HBM, 1 << 34).unwrap();
        let mut spans = BTreeMap::new();
        let mut writers = BTreeMap::new();
        for (index, n) in nodes(rows).iter().enumerate() {
            let (p, operands) = n.rows(rows);
            let one = hc::contract(match n.kind {
                Kind::Norm => "gaudium_hc_norm",
                Kind::Combine => "gaudium_hc_comb_norm",
                Kind::Mix => "gaudium_hc_mix",
            })
            .unwrap();
            // Same object, digest, operand order and scalars as one row.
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
            assert_eq!(operands.len(), p.spec.operands.len());
            for (i, o) in operands.iter().enumerate() {
                assert_eq!(o.weight, n.kind.weight() == Some(i));
                assert_eq!(o.output, i >= n.kind.inputs());
                assert_eq!(o.dims[1], if o.weight { 4 } else { r }, "{}", o.name);
                // Every produced row has exactly one producer in the step.
                if o.output {
                    assert!(writers.insert(o.name.to_owned(), index).is_none());
                }
            }
            let args = bind(&mut arena, &mut spans, &operands);
            let check = p.spec.validate;
            check(&args, p.scalars, &p.space).unwrap_or_else(|e| panic!("{e}"));

            // One complete round. No TPC receives more than one box.
            let (members, width) = match (n.kind, r) {
                (Kind::Mix, 16 | 32 | 64) => (8, 8),
                (_, 16 | 32 | 64) => (4, 4),
                (Kind::Mix, 8) => (8, 4),
                (Kind::Mix, 4) => (8, 2),
                (Kind::Mix, _) => (8, 1),
                (_, 8) => (4, 2),
                _ => (4, 1),
            };
            let mut space = ONE;
            space.grid[..2].copy_from_slice(&[members, r]);
            space.box_size[0] = width;
            space.box_size[1] = r.div_ceil(16);
            assert_eq!(p.space, space);
            assert!(members / width * r.div_ceil(space.box_size[1]) <= 24);

            assert!(check(&args, &[], &p.space).is_err());
            assert!(check(&args, p.scalars, &ONE).is_err());
            assert!(check(&args, p.scalars, &one.space).is_err());
            assert!(check(&args[1..], p.scalars, &p.space).is_err());
            assert!((one.spec.validate)(&args, one.scalars, &one.space).is_err());
            assert!((one.spec.validate)(&args, p.scalars, &p.space).is_err());
            let other = if rows == Rows::TWO {
                Rows::FOUR
            } else {
                Rows::TWO
            };
            let (q, _) = n.rows(other);
            assert!((q.spec.validate)(&args, q.scalars, &q.space).is_err());
            assert!((q.spec.validate)(&args, p.scalars, &p.space).is_err());
            for axis in 0..2 {
                for change in 0..3 {
                    let mut wrong = p.space;
                    [&mut wrong.base, &mut wrong.grid, &mut wrong.box_size][change][axis] += 1;
                    assert!(check(&args, p.scalars, &wrong).is_err());
                }
            }
            if index % 16 != 0 {
                continue;
            }
            for i in 0..args.len() {
                let mut wrong = args.clone();
                wrong[i].stride[0] = 2;
                assert!(check(&wrong, p.scalars, &p.space).is_err());
                wrong[i] = args[i];
                wrong[i].size[1] -= 1;
                assert!(check(&wrong, p.scalars, &p.space).is_err());
                wrong[i] = args[i];
                wrong[i].stride[1] += 1;
                assert!(check(&wrong, p.scalars, &p.space).is_err());
                wrong[i] = args[i];
                let bytes = args[i].buffer.bytes();
                wrong[i].buffer = args[i].buffer.subspan(0, bytes - 2).unwrap();
                assert!(check(&wrong, p.scalars, &p.space).is_err());
                wrong[i].buffer = Arena::hbm(HBM + (1 << 35) + 64, bytes).unwrap().backing();
                assert!(check(&wrong, p.scalars, &p.space).is_err());
            }
            // The same contract holds for rows placed in SRAM.
            let mut sram = Arena::sram(SRAM_BYTES).unwrap();
            let mut local = BTreeMap::new();
            let moved = bind(&mut sram, &mut local, &operands);
            check(&moved, p.scalars, &p.space).unwrap();
        }
        assert_eq!(writers.len(), 4 + 2 * 80 + 81);
    }
}

#[test]
fn injection_rows_are_dense_or_own_one_vector_each() {
    for rows in Rows::ALL {
        let r = rows.get();
        let all = nodes(rows);
        let node = all.iter().find(|n| n.kind == Kind::Combine).unwrap();
        let (p, operands) = node.rows(rows);
        let mut arena = Arena::hbm(HBM, 1 << 30).unwrap();
        let mut args = bind(&mut arena, &mut BTreeMap::new(), &operands);
        let check = p.spec.validate;
        assert_eq!(operands[INJECTION].dims, [4, r]);
        assert_eq!(injection_bytes(rows, 4), 8 * u64::from(r));
        assert_eq!(args[INJECTION].buffer.bytes(), injection_bytes(rows, 4));
        check(&args, p.scalars, &p.space).unwrap();

        // A dense buffer cannot back the wider pitch and the reverse.
        args[INJECTION].stride[1] = INJECTION_PITCH;
        assert_eq!(check(&args, p.scalars, &p.space), Err(PacketError::Job));
        let bytes = injection_bytes(rows, INJECTION_PITCH);
        assert_eq!(bytes, 256 * u64::from(r - 1) + 8);
        let wide = arena
            .persistent(reserve([4, r], INJECTION_PITCH), CACHE_LINE)
            .unwrap();
        assert_eq!(wide.bytes(), 256 * u64::from(r));
        args[INJECTION].buffer = wide.subspan(0, bytes).unwrap();
        check(&args, p.scalars, &p.space).unwrap();
        args[INJECTION].stride[1] = 4;
        assert!(check(&args, p.scalars, &p.space).is_err());
        for pitch in [5, 8, 64, 127, 129, 256] {
            args[INJECTION].stride[1] = pitch;
            args[INJECTION].buffer = arena
                .persistent(reserve([4, r], pitch), CACHE_LINE)
                .unwrap()
                .subspan(0, injection_bytes(rows, pitch))
                .unwrap();
            assert!(check(&args, p.scalars, &p.space).is_err(), "{pitch}");
        }
        // No other operand of any program may be pitched.
        for n in all.iter().step_by(40) {
            let (p, operands) = n.rows(rows);
            let dense = bind(&mut arena, &mut BTreeMap::new(), &operands);
            for i in (0..dense.len()).filter(|&i| (n.kind, i) != (Kind::Combine, INJECTION)) {
                let mut args = dense.clone();
                args[i].stride[1] = INJECTION_PITCH.max(args[i].size[0]) * 2;
                assert!((p.spec.validate)(&args, p.scalars, &p.space).is_err());
            }
        }
    }
}

#[test]
fn reservations_keep_every_last_row_vector_in_bounds() {
    for rows in Rows::ALL {
        let r = rows.get();
        // Whole-vector rows need no padding. Short rows keep one vector.
        assert_eq!(reserve([8192, r], 8192), 16384 * u64::from(r));
        assert_eq!(reserve([2048, r], 2048), 4096 * u64::from(r));
        assert_eq!(reserve([4, r], 4), if r == 64 { 768 } else { 512 });
        assert_eq!(reserve([4, r], INJECTION_PITCH), 256 * u64::from(r));
        for (dims, pitch) in [([4, r], 4), ([4, r], INJECTION_PITCH), ([2048, r], 2048)] {
            let last = 2 * u64::from(r - 1) * u64::from(pitch);
            assert!(last + 256 <= reserve(dims, pitch));
        }
    }
    assert_eq!(reserve([4, 1], 4), 256);
    assert_eq!(reserve([2048, 4], 2048), 16384);
}

#[test]
fn one_row_graph_nodes_are_refused() {
    let g = graphs::build_q4_decode_step_graph_mode(&spec_35b(), 4096, 1, true, true, &[]);
    let mut seen = 0;
    for n in g.node_io_views() {
        if Kind::for_guid(n.guid).is_none() {
            assert_eq!(Node::from_rows(&g, &n, Rows::TWO), Ok(None));
            continue;
        }
        assert!(Node::from_graph(&g, &n).unwrap().is_some());
        for rows in Rows::ALL {
            assert!(Node::from_rows(&g, &n, rows).is_err());
        }
        seen += 1;
    }
    assert_eq!(seen, 165);
    for rows in Rows::ALL {
        assert!(contract("gaudium_hc_comb_norm_fp8", rows).is_none());
        assert!(contract("concat", rows).is_none());
        for k in KINDS {
            let image = Kernel::binary(&[0; 32]).unwrap();
            assert!(k.row_spec(rows).authenticate(image).is_err());
        }
    }
}

#[test]
#[ignore = "host only, requires GAUDIUM_KERNELS with the release objects"]
fn release_objects_authenticate_for_rows_and_need_the_h6_owner() {
    let dir = PathBuf::from(std::env::var_os("GAUDIUM_KERNELS").unwrap());
    let code = Arena::hbm(HBM + (1 << 36), KERNEL_BYTES).unwrap().backing();
    for rows in Rows::ALL {
        let all = nodes(rows);
        for kind in KINDS {
            let node = all.iter().find(|n| n.kind == kind).unwrap();
            let (p, operands) = node.rows(rows);
            let data = experts::object(&dir, p.file).unwrap();
            let kernel = experts::checked(&data, p.file, p.spec).unwrap();
            assert!(kernel.needs_h6() && kernel.small_vlm());
            let mut arena = Arena::hbm(HBM, 1 << 30).unwrap();
            let args = bind(&mut arena, &mut BTreeMap::new(), &operands);
            let mut owned: Vec<_> = args.iter().map(|a| a.buffer).collect();
            owned.push(code);
            // Only the session that installed H6 can encode these launches.
            let launch = kernel.launch(&owned, code, &args, p.scalars, p.space, Cache::Prefetch);
            assert_eq!(launch.err(), Some(PacketError::Sync));
        }
    }
}
