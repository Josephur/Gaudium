use super::{contract, SLICE};
use crate::{
    engine::qwen4::{
        direct::{experts, planner::DecodePlan, Program},
        graphs,
        tests::spec_35b,
    },
    graph::{ops::u32_params, DataType as SynDataType, TensorId},
};
use crate::synapse::graph::GraphBuilder;
use g2cf_exec::{
    arena::Arena,
    kernel::Kernel,
    tpc::{
        Element::{Bf16, F32, I32, U32},
        Operand::{Input, Output},
        Tensor,
    },
};
use std::{collections::BTreeMap, path::PathBuf};

// Use the actual model and activation spans. Only the compact route buffer
// belongs to a separate firmware allocation in place of the graph's rtr_out.
fn cases() -> BTreeMap<String, (Program, Vec<Tensor>)> {
    let spec = spec_35b();
    let graph = GraphBuilder::from(graphs::build_q4_direct_decode_step_graph(&spec, 4096, 1));
    let plan = DecodePlan::build(&spec).unwrap();
    let model = Arena::hbm(0x1001_6000_0000_0000, plan.storage.bytes()).unwrap();
    let bindings = plan.bind_storage(model.backing()).unwrap();
    let compact = Arena::hbm(0x1001_6018_0000_0000, 16 * 4).unwrap().backing();
    let nodes = graph.node_io_views();
    let mut cases = BTreeMap::new();
    let mut count = 0;
    for (i, n) in nodes.iter().enumerate() {
        let Some(p) = contract(n.guid) else { continue };
        let (scalars, params): (&[u32], &[u32]) = match n.guid {
            "gaudium_moe_route" => (&[8, 1], &[1]),
            "gaudium_moe_act" => (&[512, 256], &[512, 256]),
            "gaudium_moe_wave_plan" => (&[0], &[256, 1]),
            "gaudium_moe_mgather" => (&[8], &[]),
            "gather_fwd_bf16" => (&[], &[1]),
            "silu_fwd_bf16" => (&[], &[]),
            "argmax_fwd_bf16" => (&[], &[0]),
            _ => panic!("unexpected point operation {}", n.guid),
        };
        assert_eq!(graph.node_params(n.name).unwrap(), u32_params(params));
        assert_eq!(p.scalars, scalars);
        assert_eq!(p.spec.scalar_words, scalars.len());
        let mut inputs = n.inputs.as_slice();
        let mut outputs = n.outputs.as_slice();
        if n.guid == "gather_fwd_bf16" {
            let expand = &nodes[i + 1];
            assert_eq!((expand.guid, expand.name), ("concat", "hc_expand"));
            assert_eq!(expand.inputs.len(), 4);
            assert!(expand.inputs.iter().all(|t| t.id == n.outputs[0].id));
            outputs = &expand.outputs;
        }
        let wave = n.guid == "gaudium_moe_wave_plan";
        if wave {
            inputs = &inputs[..1];
        }
        let mut args = vec![];
        let mut ops = vec![];
        for (index, t) in inputs.iter().chain(outputs).enumerate() {
            if wave && index == 2 {
                args.push(Tensor::dense(compact, &[16]).unwrap());
                ops.push(Output(U32));
                continue;
            }
            let element = match graph.tensor_dtype(TensorId(t.id)) {
                SynDataType::Bf16 => Bf16,
                SynDataType::Float => F32,
                SynDataType::Int32 => I32,
                _ => panic!("unexpected type for {}", t.name),
            };
            ops.push(if index < inputs.len() {
                Input(element)
            } else {
                Output(element)
            });
            let span = bindings.tensor(t.name, false).unwrap();
            assert_eq!(span.bytes(), t.bytes, "{}", t.name);
            let dims: Vec<_> = t.dims.iter().map(|&d| u32::try_from(d).unwrap()).collect();
            args.push(Tensor::dense(span, &dims).unwrap());
        }
        assert_eq!(ops, p.spec.operands);
        (p.spec.validate)(&args, scalars, &p.space).unwrap_or_else(|e| panic!("{}: {e}", n.name));
        count += 1;
        cases.entry(n.guid.to_owned()).or_insert((p, args));
    }
    assert_eq!((count, cases.len()), (243, 7));
    cases
}

#[test]
fn only_the_single_token_graph_shapes_and_grids_are_accepted() {
    assert!(contract("gaudium_moe_wave_plan_fp8").is_none());
    assert!(contract("concat").is_none());
    for (guid, (p, args)) in cases() {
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
        let mut grid = experts::ONE;
        grid.grid[0] = match guid.as_str() {
            "gather_fwd_bf16" => 2048 / 128,
            "silu_fwd_bf16" => 256 / 128,
            _ => 1,
        };
        assert_eq!(p.space, grid);
        grid.base[0] = 1;
        assert!(check(&args, p.scalars, &grid).is_err());
        grid = p.space;
        grid.grid[0] += 1;
        assert!(check(&args, p.scalars, &grid).is_err());
        grid = p.space;
        grid.box_size[0] += 1;
        assert!(check(&args, p.scalars, &grid).is_err());
        for (i, arg) in args.iter().enumerate() {
            let mut malformed = args.clone();
            malformed[i].stride[0] = 2;
            assert!(check(&malformed, p.scalars, &p.space).is_err());
            malformed[i] = *arg;
            malformed[i].size[1] += 1;
            assert!(check(&malformed, p.scalars, &p.space).is_err());
            malformed[i] = *arg;
            let bytes = arg.buffer.bytes();
            malformed[i].buffer = arg.buffer.subspan(0, bytes - 1).unwrap();
            assert!(check(&malformed, p.scalars, &p.space).is_err());
            malformed[i].buffer = Arena::hbm(0x1001_6018_0000_0004, bytes).unwrap().backing();
            assert!(check(&malformed, p.scalars, &p.space).is_err());
        }
    }
}

#[test]
#[ignore = "host only, requires GAUDIUM_KERNELS with the release objects"]
fn release_text_pins_and_special_function_requirements() {
    let dir = PathBuf::from(std::env::var_os("GAUDIUM_KERNELS").unwrap());
    for (guid, (p, _)) in cases() {
        let data = experts::object(&dir, p.file).unwrap();
        let kernel = experts::checked(&data, p.file, p.spec).unwrap();
        let h6 = matches!(
            guid.as_str(),
            "gaudium_moe_route" | "gaudium_moe_act" | "silu_fwd_bf16"
        );
        assert_eq!(kernel.needs_h6(), h6, "{guid}");
        assert_eq!(kernel.small_vlm(), h6, "{guid}");
    }
}

#[test]
fn only_exact_route_slices_fit_the_aligned_descriptor() {
    let (p, mut args) = cases().remove("gaudium_moe_wave_plan").unwrap();
    let parent = Arena::hbm(0x1001_6018_0000_0000, 512).unwrap().backing();
    for word in 0..64 {
        let target = parent.subspan(4 * word, 64).unwrap();
        let (tensor, offset) = SLICE.descriptor(parent, target).unwrap();
        assert_eq!(offset, (word % 32) as u32);
        assert_eq!(
            tensor.buffer.address() + u64::from(offset) * 4,
            target.address()
        );
        assert_eq!(tensor.buffer.bytes(), 64 + u64::from(offset) * 4);
        args[2] = tensor;
        let check = p.spec.validate;
        assert!(check(&args, &[offset], &p.space).is_ok());
        for bad in [offset ^ 1, 32, u32::MAX] {
            assert!(check(&args, &[bad], &p.space).is_err());
        }
    }
    for bad in [
        parent.subspan(1, 64),
        parent.subspan(0, 60),
        parent.subspan(0, 68),
    ] {
        assert!(SLICE.descriptor(parent, bad.unwrap()).is_err());
    }
}
