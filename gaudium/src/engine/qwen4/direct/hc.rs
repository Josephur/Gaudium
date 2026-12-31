//! The hyper-connection programs of one row: which kernels they use, and the
//! operands of the step graph they accept.
use super::experts::ONE;
use crate::graph::{DataType as SynDataType, GraphBuilder, NodeIoView, TensorId};
use g2cf_exec::{
    packets::PacketError,
    tpc::{
        Element::Bf16,
        IndexSpace, KernelSpec,
        Operand::{Input, Output},
        Tensor,
    },
};
type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Norm,
    Combine,
    Mix,
}
const KINDS: [Kind; 3] = [Kind::Norm, Kind::Combine, Kind::Mix];

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Node {
    kind: Kind,
    fields: Vec<String>,
}

pub(super) fn contract(guid: &str) -> Option<super::Program> {
    let kind = Kind::for_guid(guid)?;
    Some(super::Program {
        file: kind.file(),
        spec: kind.spec(),
        scalars: kind.scalars(),
        space: kind.space(),
    })
}

/// The texts of the three programs, which [`super::multi`] pins too.
pub(super) const NORM_TEXT: [u8; 48] = super::abi::pin(
    "033227cd6c52b8009de5ad33f548b0a1ececce41a0cb0efee44f4e9a90f07bb25dbdb4d8e6e2355ef3e1bfb2b476faeb",
);
pub(super) const COMBINE_TEXT: [u8; 48] = super::abi::pin(
    "b8b924bc7c9f7449425cbdb21b3e839a5388713efda02fe553c154db20490619b8ec840874918bd66c252c7bc22145bf",
);
pub(super) const MIX_TEXT: [u8; 48] = super::abi::pin(
    "105d4cbd1cfaf50c3e00367a2abc80e921500ab69a8dea0136af14e6a6dfc273489114987f0036d630bec79b8f411f7c",
);

impl Kind {
    fn for_guid(guid: &str) -> Option<Self> {
        Some(match guid {
            "gaudium_hc_norm" => Kind::Norm,
            "gaudium_hc_comb_norm" => Kind::Combine,
            "gaudium_hc_mix" => Kind::Mix,
            _ => return None,
        })
    }

    fn file(self) -> &'static str {
        match self {
            Self::Norm => "hc_norm_gaudi2.o",
            Self::Combine => "hc_comb_norm_gaudi2.o",
            Self::Mix => "hc_mix_gaudi2.o",
        }
    }
    fn dims(self) -> &'static [[u32; 2]] {
        match self {
            Self::Norm => &[[8192, 1], [2048, 4], [8192, 1]],
            Self::Combine => &[
                [8192, 1],
                [2048, 1],
                [4, 1],
                [2048, 4],
                [8192, 1],
                [8192, 1],
            ],
            Self::Mix => &[[8192, 1], [8192, 1], [2048, 1]],
        }
    }
    fn weight(self) -> Option<usize> {
        match self {
            Self::Norm => Some(1),
            Self::Combine => Some(3),
            Self::Mix => None,
        }
    }
    fn inputs(self) -> usize {
        if self == Self::Combine {
            4
        } else {
            2
        }
    }
    fn scalars(self) -> &'static [u32] {
        if self == Self::Norm {
            &[2048]
        } else {
            &[2048, 4]
        }
    }
    fn space(self) -> IndexSpace {
        IndexSpace {
            grid: [if self == Self::Mix { 8 } else { 4 }, 1, 1, 1, 1],
            ..ONE
        }
    }

    // TODO(proof #1217): Only the audited BF16 shapes, scalar widths and complete grid may use each pinned program.
    fn check(
        self,
        args: &[Tensor],
        scalars: &[u32],
        grid: &IndexSpace,
    ) -> std::result::Result<(), PacketError> {
        if scalars != self.scalars() || *grid != self.space() || args.len() != self.dims().len() {
            return Err(PacketError::Job);
        }
        for (arg, dims) in args.iter().zip(self.dims()) {
            if *arg != Tensor::dense(arg.buffer, dims)? || arg.buffer.bytes() != bytes(*dims) {
                return Err(PacketError::Job);
            }
        }
        Ok(())
    }
    fn spec(self) -> KernelSpec<'static> {
        let normal = &[Input(Bf16), Input(Bf16), Output(Bf16)];
        match self {
            Self::Norm => KernelSpec {
                text_sha384: NORM_TEXT,
                operands: normal,
                scalar_words: 1,
                validate: |a, s, g| Kind::Norm.check(a, s, g),
            },
            Self::Combine => KernelSpec {
                text_sha384: COMBINE_TEXT,
                operands: &[
                    Input(Bf16),
                    Input(Bf16),
                    Input(Bf16),
                    Input(Bf16),
                    Output(Bf16),
                    Output(Bf16),
                ],
                scalar_words: 2,
                validate: |a, s, g| Kind::Combine.check(a, s, g),
            },
            Self::Mix => KernelSpec {
                text_sha384: MIX_TEXT,
                operands: normal,
                scalar_words: 2,
                validate: |a, s, g| Kind::Mix.check(a, s, g),
            },
        }
    }
}

fn bytes([w, h]: [u32; 2]) -> u64 {
    2 * u64::from(w) * u64::from(h)
}

impl Node {
    pub(super) fn from_graph(g: &GraphBuilder, n: &NodeIoView<'_>) -> Result<Option<Self>> {
        let Some(kind) = Kind::for_guid(n.guid) else {
            return Ok(None);
        };
        if n.inputs.len() != kind.inputs() || n.outputs.len() + n.inputs.len() != kind.dims().len()
        {
            return Err(format!("unexpected HC arity at {}", n.name));
        }
        let mut fields = Vec::new();
        for (i, (t, dim)) in n
            .inputs
            .iter()
            .chain(&n.outputs)
            .zip(kind.dims())
            .enumerate()
        {
            if t.dims != dim.map(u64::from)
                || t.bytes != bytes(*dim)
                || g.tensor_dtype(TensorId(t.id)) != SynDataType::Bf16
                || t.persistent != (kind.weight() == Some(i))
            {
                return Err(format!("unexpected HC operand {}", t.name));
            }
            fields.push(t.name.to_owned());
        }
        Ok(Some(Self { kind, fields }))
    }
}

pub(super) mod rows;

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::{Arena, CACHE_LINE};

    #[test]
    fn one_row_programs_accept_only_the_operands_of_the_graph() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let g = crate::engine::qwen4::graphs::build_q4_direct_decode_step_graph(&spec, 4096, 1);
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 1 << 30).unwrap();
        let mut seen = [0; KINDS.len()];
        for view in g.node_io_views() {
            let Some(n) = Node::from_graph(&g, &view).unwrap() else { continue };
            seen[n.kind as usize] += 1;
            let args = n
                .kind
                .dims()
                .iter()
                .map(|d| Tensor::dense(arena.persistent(bytes(*d), CACHE_LINE).unwrap(), d).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(n.fields.len(), args.len());
            let check = n.kind.spec().validate;
            check(&args, n.kind.scalars(), &n.kind.space()).unwrap();
            assert!(check(&args, &[], &n.kind.space()).is_err());
            assert!(check(&args, n.kind.scalars(), &ONE).is_err());
            assert!(check(&args[1..], n.kind.scalars(), &n.kind.space()).is_err());
            let mut wrong = args.clone();
            wrong[0].stride[0] = 2;
            assert!(check(&wrong, n.kind.scalars(), &n.kind.space()).is_err());
        }
        assert_eq!(seen, [4, 80, 81]);
        for k in KINDS {
            let image = g2cf_exec::kernel::Kernel::binary(&[0; 32]).unwrap();
            assert!(k.spec().authenticate(image).is_err());
        }
    }
}
