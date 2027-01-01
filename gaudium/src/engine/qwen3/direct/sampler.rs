//! Synchronous target readout. Index zero of the sampled output
//! predicts the token immediately after the first input row.
use super::{
    abi::{pin, signature, space},
    catalog::Entry,
};
use crate::{
    engine::direct_row_list,
    graph::{DataType, GraphBuilder},
};
use g2cf_exec::tpc::{
    Element::*,
    Operand::{Input, Output},
};

pub(super) fn graph(rows: u32, vocab: u64) -> GraphBuilder {
    use crate::engine::sampler::{append_sampler, SamplerAt, SAMP_POS0};
    let mut g = GraphBuilder::new(&format!("g_direct_sample_T{rows}"));
    let logits = g.add_persistent_tensor("logits", DataType::Bf16, &[vocab, rows as u64]);
    let base = g.add_persistent_tensor(SAMP_POS0, DataType::Int32, &[1]);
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
    let logits = g.add_persistent_tensor("logits", DataType::Bf16, &[vocab, rows as u64]);
    let plane = direct_row_list::LANES as u64;
    let lists = g.add_persistent_tensor(LISTS, DataType::Bf16, &[plane, direct_row_list::LIST_BYTES / (2 * plane), rows as u64]);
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
/// Whether the card draws the tokens of a request. `tail`: the model has rows behind its
/// vocabulary. The card's sampler has no count of tokens: it weighs every row it reads, and a low
/// score still has a weight there. So the host draws every such request, from the scores of the
/// tokens alone (`lm_head::add_best`).
// TODO(proof #1217): a request the card draws is of a model whose rows are all tokens.
pub(crate) fn supported(p: &crate::engine::GenParams, tail: bool) -> bool {
    !tail
        && p.temperature > 0.
        && p.temperature.is_finite()
        && p.temperature.recip().is_finite()
        && p.top_p.is_finite()
        && p.min_p.is_finite()
        && !p.host_picked()
        && p.force_tokens.is_none()
        && p.logprobs.is_none()
}
const BMAX_PIN:[u8;48]=pin("e8550e6cc52e78788c0af854b4c7988b713b4f5932d0a641593d73204f6e507d0a5ddcc89485a03fa0a8a7aea7d5e3ca");
const INIT_PIN:[u8;48]=pin("b341c7577a0dfd51a40754f7caa219bd06e166f8dff4d455de847577cc21765f3e818d49e688b4bf68e112b153f85086");
const PART_PIN:[u8;48]=pin("bcb4ed95450bb6772dbed978e3f648d737480d4e57fabfaac5de1bd627a03313866cb68fc16fec906d1e4ea9ae74c201");
const RED_PIN:[u8;48]=pin("54788281cca0dcfe45ef40bb2867bbf6b9a345431fc103330aa77bb876801eb1ba8f324f6d276417fa8fbcaefc262675");
const GUMBEL_PIN:[u8;48]=pin("624c01bc04395e28f5de2e991eae6695b7790da751c0d334f70213696424b49effc9dfe4377b093e5f65a5a302b883c7");
const FINAL_PIN:[u8;48]=pin("646f0ad682aa83ef705bc2493a3fd9644c3d5e459142977c6c0185e9299a35ae807d9e7115ce83d0942a8cd9cafdcf1f");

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
// TODO(proof #1217): the blocks of a contract made here cover the whole vocabulary, the
// last one stopping at its end.
pub(super) fn rule(guid: &str, params: &[u32], dims: &[&[u32]]) -> Option<super::catalog::made::Shape> {
    if guid == ROW_LIST {
        let &[scores, rows] = *dims.first()? else { return None };
        if !params.is_empty() || !matches!(rows, 1..=24) || !direct_row_list::lists(scores) {
            return None;
        }
        let (own, scalars) = direct_row_list::operands(scores, rows);
        return own.iter().map(|o| &o.1[..]).eq(dims.iter().copied()).then(|| super::catalog::made::Shape {
            file: direct_row_list::FILE, text: direct_row_list::ROW_LIST_PIN, ops: direct_row_list::OPS, scalars, space: direct_row_list::steps(rows), views: vec![],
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
    same.then(|| super::catalog::made::Shape { file: listed.file, text: listed.spec.text_sha384, ops: listed.sig.ops, scalars: listed.sig.scalars.to_vec(), space, views: vec![] })
}
/// The blocks of 1,024 tokens of the listed vocabulary.
const LISTED_BLOCKS: u32 = 243;
pub(super) fn entries() -> impl Iterator<Item = &'static Entry> {
    READOUTS.iter().flat_map(|items| items.iter())
}
