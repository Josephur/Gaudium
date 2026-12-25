//! Synchronous target readout. Index zero of the sampled output
//! predicts the token immediately after the first input row.
use super::{
    abi::{pin, signature, space},
    catalog::Entry,
};
use crate::{
    engine::direct_row_list,
    synapse::{ffi::SynDataType, graph::GraphBuilder},
};
use g2cf_exec::tpc::{
    Element::*,
    Operand::{Input, Output},
};

pub(super) fn graph(rows: u32, vocab: u64) -> GraphBuilder {
    use crate::engine::sampler::{append_sampler, SamplerAt, SAMP_POS0};
    let mut g = GraphBuilder::new(&format!("g_direct_sample_T{rows}"));
    let logits = g.add_persistent_tensor("logits", SynDataType::Bf16, &[vocab, rows as u64]);
    let base = g.add_persistent_tensor(SAMP_POS0, SynDataType::Int32, &[1]);
    append_sampler(
        &mut g,
        logits,
        vocab,
        rows as u64,
        &SamplerAt {
            base,
            off: 0,
            role: 0,
        },
        "tokens",
    );
    g
}
/// The lists of the best scores of `rows` rows ([`direct_row_list`]), for a request whose tokens the parent picks.
pub(super) fn lists(rows: u32, vocab: u64) -> GraphBuilder {
    let mut g = GraphBuilder::new(&format!("g_direct_row_lists_T{rows}"));
    let logits = g.add_persistent_tensor("logits", SynDataType::Bf16, &[vocab, rows as u64]);
    let plane = direct_row_list::LANES as u64;
    let lists = g.add_persistent_tensor(LISTS, SynDataType::Bf16, &[plane, direct_row_list::LIST_BYTES / (2 * plane), rows as u64]);
    g.add_node(ROW_LIST, "row_lists", &[logits], &[lists], &[]);
    g
}
/// The lists of a step's rows, as many as the widest reply step has.
pub(super) const LISTS: &str = "row_lists";
const ROW_LIST: &str = "gaudium_row_list";
/// Whether a program that begins with this node reads what a step left, and is no step itself.
pub(super) fn reads_out(guid: &str) -> bool {
    matches!(guid, "gaudium_samp_bmax" | ROW_LIST)
}
pub(crate) fn supported(p: &crate::engine::GenParams) -> bool {
    p.temperature > 0.
        && p.temperature.is_finite()
        && p.temperature.recip().is_finite()
        && p.top_p.is_finite()
        && p.min_p.is_finite()
        && !p.host_picked()
        && p.force_tokens.is_none()
        && p.logprobs.is_none()
}
const BMAX_PIN:[u8;48]=pin("a68784693a720c2fc0337492918e8a03ae712259faf8bde18fe50ecfb674926f412acfeb52f91e656667e4df0aea9a8f");
const INIT_PIN:[u8;48]=pin("ba70b333236de062561dceecdd0400389898a9ab4549fd501e655aaf2ff3a60b307d7c66bd01d29d7c3cd0c13a69e4bd");
const PART_PIN:[u8;48]=pin("d1f90ac8c7c1ee0e323997a729e34e683a7c20d7959ea268fc2750f180259f11347b68b442e51d2be9570d1e4ac8a0ac");
const RED_PIN:[u8;48]=pin("76d69edf1e17f250ea86bdf0bd616895aa8ca58175f4c55e704df10d6a6b1ea9807445b6d5477847523f002c3c1d3fdd");
const GUMBEL_PIN:[u8;48]=pin("0ae2981ba94aa18aca871e316f4ff40f2de1401ba1b19bcc138de6d85d8138e738b2d7fa1542e9f33d2eabc9afc33a13");
const FINAL_PIN:[u8;48]=pin("24ba087e0206579bc68d3713e34e5b05cdfff071e187997d03c0e736d451407157b85c1449939f24433cf1fb59b09e21");

// Eight radix passes, each reading the preceding prefix state. The
// launch geometry is fixed for each concrete verify width.
macro_rules! sampler_passes {
    ($rows:literal, $box_x:literal, $box_y:literal, [$($pass:literal),+]) => {
        &[
            Entry {
                guid: "gaudium_samp_bmax",
                params: &[],
                program: signature!("samp_bmax_gaudi2.o",BMAX_PIN,space([243,$rows,1,1,1],[$box_x,$box_y,1,1,1]),[],
                    Input(Bf16) => [248320,$rows],
                    Input(I32) => [1],
                    Output(F32) => [64,243,$rows]),
            },
            Entry {
                guid: "gaudium_samp_init",
                params: &[],
                program: signature!("samp_init_gaudi2.o",INIT_PIN,space([$rows,1,1,1,1],[1,1,1,1,1]),[],
                    Input(F32) => [64,243,$rows],
                    Output(F32) => [64,8,$rows]),
            },
            $(
            Entry {
                guid: "gaudium_samp_part",
                params: &[$pass, 0],
                program: signature!("samp_part_gaudi2.o",PART_PIN,space([243,$rows,1,1,1],[$box_x,$box_y,1,1,1]),[$pass, 0],
                    Input(Bf16) => [248320,$rows],
                    Input(I32) => [1],
                    Input(F32) => [8],
                    Input(I32) => [8],
                    Input(F32) => [64,8,$rows],
                    Input(F32) => [64,243,$rows],
                    Output(F32) => [64,243,$rows]),
            },
            Entry {
                guid: "gaudium_samp_red",
                params: &[$pass, 0],
                program: signature!("samp_red_gaudi2.o",RED_PIN,space([$rows,1,1,1,1],[1,1,1,1,1]),[$pass, 0],
                    Input(F32) => [64,243,$rows],
                    Input(F32) => [8],
                    Input(I32) => [8],
                    Input(F32) => [64,8,$rows],
                    Output(F32) => [64,8,$rows]),
            },
            )+
            Entry {
                guid: "gaudium_samp_gumbel",
                params: &[0, 0, 1],
                program: signature!("samp_gumbel_gaudi2.o",GUMBEL_PIN,space([243,$rows,1,1,1],[$box_x,$box_y,1,1,1]),[0, 0, 1],
                    Input(Bf16) => [248320,$rows],
                    Input(I32) => [1],
                    Input(I32) => [1],
                    Input(F32) => [8],
                    Input(I32) => [8],
                    Input(F32) => [64,8,$rows],
                    Input(F32) => [64,243,$rows],
                    Output(F32) => [64,2,243,$rows]),
            },
            Entry {
                guid: "gaudium_samp_final",
                params: &[],
                program: signature!("samp_final_gaudi2.o",FINAL_PIN,space([$rows,1,1,1,1],[1,1,1,1,1]),[],
                    Input(F32) => [64,2,243,$rows],
                    Input(I32) => [1],
                    Output(I32) => [1,$rows]),
            },
        ]
    };
}
static READOUTS: &[&[Entry]] = &[
    sampler_passes!(1, 11, 1, [0, 1, 2, 3, 4, 5, 6, 7]),
    sampler_passes!(8, 81, 1, [0, 1, 2, 3, 4, 5, 6, 7]),
    sampler_passes!(16, 81, 2, [0, 1, 2, 3, 4, 5, 6, 7]),
];
/// The contract of a sampler node over another vocabulary: the listed one's text, operands and
/// scalars, with one step per 1,024 tokens (and row).
// TODO(rusty-bends-overhaul): the blocks of a contract made here cover the whole vocabulary, the
// last one stopping at its end.
pub(super) fn rule(guid: &str, params: &[u32], dims: &[&[u32]]) -> Option<super::catalog::made::Shape> {
    if guid == ROW_LIST {
        let &[scores, rows] = *dims.first()? else { return None };
        if !params.is_empty() || !matches!(rows, 1..=24) || !direct_row_list::lists(scores) {
            return None;
        }
        let (own, scalars) = direct_row_list::operands(scores, rows);
        return own.iter().map(|o| &o.1[..]).eq(dims.iter().copied()).then(|| super::catalog::made::Shape {
            file: direct_row_list::FILE, text: direct_row_list::ROW_LIST_PIN, ops: direct_row_list::OPS, scalars, space: direct_row_list::steps(rows),
        });
    }
    let listed = READOUTS[0].iter().find(|e| e.guid == guid && e.params == params)?.program;
    // the vocabulary and the rows, from the first operand that has them
    let (blocks, rows) = match (guid, dims) {
        ("gaudium_samp_bmax" | "gaudium_samp_part" | "gaudium_samp_gumbel", [&[v, r], ..]) if v > 0 && v.is_multiple_of(128) => (v.div_ceil(1024), r),
        ("gaudium_samp_init" | "gaudium_samp_red", [&[64, b, r], ..]) | ("gaudium_samp_final", [&[64, 2, b, r], ..]) => (b, r),
        _ => return None,
    };
    if !matches!(rows, 1..=24) || blocks == 0 || dims.len() != listed.sig.dims.len() {
        return None;
    }
    // every other operand is the listed one's with these blocks and rows
    let own = |want: &[u32], at: usize| -> Vec<u32> {
        let mut out: Vec<u32> = want.iter().map(|&d| if d == LISTED_BLOCKS { blocks } else { d }).collect();
        if at > 0 && want.len() > 1 {
            *out.last_mut().unwrap() = rows;
        }
        out
    };
    let same = listed.sig.dims.iter().zip(dims).enumerate().skip(1).all(|(i, (want, d))| own(want, i) == *d);
    let space = if listed.sig.space.grid[0] == LISTED_BLOCKS {
        let by = if rows < 8 { 1 } else { rows.div_ceil(8) };
        space([blocks, rows, 1, 1, 1], [blocks.div_ceil(24 / rows.div_ceil(by)), by, 1, 1, 1])
    } else {
        space([rows, 1, 1, 1, 1], [1, 1, 1, 1, 1])
    };
    same.then(|| super::catalog::made::Shape { file: listed.file, text: listed.spec.text_sha384, ops: listed.sig.ops, scalars: listed.sig.scalars.to_vec(), space })
}
/// The blocks of 1,024 tokens of the listed vocabulary.
const LISTED_BLOCKS: u32 = 243;
pub(super) fn entries() -> impl Iterator<Item = &'static Entry> {
    READOUTS.iter().flat_map(|items| items.iter())
}
