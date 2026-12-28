//! Prompts read together by several cards ([`crate::engine::multi_card::relay`]). A block is a 512-row
//! tile, and blocks take turns between the two banks of the recurrent state. A load that reads two such
//! tiles one layer apart has pairs for blocks, which leave the state where they found it.
use super::{layout::Layout, reuse, runtime::Runner, step, Result};
use crate::engine::{
    direct_state::PromptState,
    multi_card::{relay::*, rotation::Uses, Together},
};
use g2cf_exec::{arena::Span, runtime::dag::ResidentBuffer};

const TILE: usize = 512;
/// Rows behind which the state is in the bank of the first row again.
const BOTH: usize = 2 * TILE;

/// What the launches of a block read and write: of one tile for each bank, or of a pair.
#[derive(Clone)]
pub(super) enum Blocks {
    Tiles([Vec<Uses>; 2]),
    Pairs(Vec<Uses>),
}

impl Blocks {
    fn rows(&self) -> usize {
        match self {
            Self::Tiles(_) => TILE,
            Self::Pairs(_) => BOTH,
        }
    }

    /// The tiles whose programs are `sections` for each bank, without the drafter's.
    pub(super) fn tiles(lib: &step::Library, sections: [&[step::Section]; 2]) -> Result<Self> {
        let of = |tile: &[step::Section]| tile.iter().map(|s| s.uses(lib)).collect::<Result<Vec<_>>>();
        Ok(Self::Tiles([of(sections[0])?, of(sections[1])?]))
    }
}

/// What a tile from bank `odd` leaves, in blocks of `rows` rows.
fn left_by(l: &Layout, slab: Span, odd: bool, rows: usize) -> Result<Leaves> {
    let caches = reuse::saved_rows(l, slab)?.ok_or("no caches of a long context")?;
    let state = reuse::frame(l, slab, odd, false)?;
    let drafter = reuse::copied_kv(l)?.into_iter().map(|(_, offset, bytes)| Ok(slab.subspan(offset, bytes)?)).collect::<Result<_>>()?;
    let rows_of = caches.iter().flat_map(|form| form.caches.iter().copied().zip(l.geom.attention.iter().copied()));
    let recurrent: Vec<usize> = l.geom.recurrent().collect();
    let parts: Vec<(Span, usize)> = rows_of.chain(state.iter().copied().zip(recurrent.into_iter().cycle())).collect();
    let all = PromptState { what: "Qwen3 Direct", rows: caches, chunk_rows: super::KV_CHUNK, state, drafter, every: BOTH as u64, group: TILE as u64, packed: None };
    Ok(Leaves::of(&all, rows as u64, &parts)?)
}

/// The same for the blocks of a load.
fn leaves(l: &Layout, slab: Span, blocks: &Blocks) -> Result<Leaves> {
    let of = |odd| left_by(l, slab, odd, blocks.rows());
    match blocks {
        Blocks::Tiles(_) => Ok(of(false)?.in_turn_with(of(true)?)?),
        Blocks::Pairs(_) => of(true),
    }
}

/// Joins the other cards of `group`, once every part of the load is there. Waits for all of them.
pub(super) fn join(l: &Layout, slab: Span, group: &Group, blocks: &Blocks) -> Result<Relay> {
    let uses = match blocks {
        Blocks::Tiles(both) => both.to_vec(),
        Blocks::Pairs(one) => vec![one.clone()],
    };
    Relay::open(group, leaves(l, slab, blocks)?, &uses)
}

/// The blocks of a prompt on this card.
struct Tiles<'r, 'a> {
    owner: &'r mut Runner<'a>,
    areas: [ResidentBuffer; 1],
    pos: usize,
}

impl Reader for Tiles<'_, '_> {
    type Card<'c> = Card<'c> where Self: 'c;

    fn card(&mut self) -> Card<'_> {
        Card { session: self.owner.s, areas: &self.areas }
    }

    fn skip(&mut self, block: &[i32]) -> Result<()> {
        self.pos += block.len();
        Ok(())
    }

    fn read(&mut self, block: &[i32], _: Option<[&[i32]; 2]>, turn: &mut Turn<'_>, stop: &dyn Fn() -> bool) -> Result<bool> {
        if stop() {
            return Ok(false);
        }
        let ids: Vec<u32> = block.iter().map(|&t| t as u32).collect();
        self.owner.read_block(&ids, self.pos, turn)?;
        self.pos += block.len();
        Ok(true)
    }
}

/// The rows of a prompt of `len` tokens that cards read together. Every card counts the same.
// TODO(rusty-bends-overhaul): they end in front of the prompt's last row, where one card also ends a tile,
// with the state in the bank a kept position has it in.
fn shared(len: usize, context: usize, early: bool) -> usize {
    let rows = len.saturating_sub(1).min(context) / BOTH * BOTH;
    if early && rows >= 2 * BOTH { rows } else { 0 }
}

/// Reads the blocks of `prompt`, whose first row is on no card yet, with the others ([`Relay::read`]).
/// `drafts`: the drafter reads what its rings hold behind the last one.
#[allow(clippy::too_many_arguments)]
pub(super) fn read(owner: &mut Runner<'_>, relay: &mut Relay, prompt: &[u32], drafts: bool, who: Together, cancelled: &dyn Fn() -> bool, progress: &dyn Fn(usize) -> Result<bool>) -> Result<Read> {
    let rows = shared(prompt.len(), owner.layout.context() as usize, super::runtime::early_tiles());
    if rows == 0 {
        return Ok(if who.goes_on { Read::Alone } else { Read::Elsewhere });
    }
    // TODO(rusty-bends-overhaul): every card leaves out the context of the same rows, all of which rows of
    // these blocks overwrite.
    let from = if drafts { super::runtime::skipped_context(owner.draft_ring(), rows) } else { 0 };
    let before = owner.leave_out(from);
    let tokens: Vec<i32> = prompt[..rows].iter().map(|&t| t as i32).collect();
    let areas = [owner.slab];
    let asked = Asked { tokens: &tokens, first: 0, drafts: drafts.then_some(from), who };
    let read = relay.read(&mut Tiles { owner: &mut *owner, areas, pos: 0 }, &asked, cancelled, progress)?;
    match read {
        Read::Here(rows) => owner.arrived(rows / TILE % 2 == 1),
        Read::Alone | Read::Elsewhere => _ = owner.leave_out(before),
    }
    Ok(read)
}

#[cfg(test)]
mod tests {
    use super::super::{commands::Attention, drafter_graphs, layout, tests};
    use super::*;
    use crate::engine::{direct_experts::routes, multi_card::rotation::Goes};
    use g2cf_exec::arena::Arena;
    use std::{ops::Range, path::Path};

    const CTX: u64 = 262_144;
    const BASE: u64 = 0x1001_6000_8000_0000;

    /// What a block reads before it writes it is handed on by the block before, or the host writes it for
    /// every block; the next card's layer starts soon after this one's.
    fn hands_on_all(l: &Layout, slab: Span, blocks: &Blocks, inputs: &[&str]) {
        let leaves = leaves(l, slab, blocks).unwrap();
        let kinds = match blocks {
            Blocks::Tiles(both) => both.to_vec(),
            Blocks::Pairs(one) => vec![one.clone()],
        };
        let moves = Moves::new(&leaves, &kinds).unwrap();
        let of = |goes: Goes| moves.moves.iter().enumerate().filter(move |(_, m)| m.goes == goes);
        let bytes = |goes: Goes| of(goes).map(|(i, _)| moves.bytes[i]).sum::<usize>();
        let lag = moves.moves.iter().filter(|m| m.before < moves.launches).map(|m| m.after + 1 - m.before.min(m.after + 1)).max().unwrap();
        println!("{} rows, {} launches, lag {lag}: {} states of {} B, {} sets of rows of {} B, drafter {} B", moves.rows, moves.launches, of(Goes::Next).count(), bytes(Goes::Next), of(Goes::All).count(), bytes(Goes::All), leaves.drafter.iter().map(|r| r.end - r.start).sum::<u64>());
        assert!(lag * 8 < moves.launches, "{lag} of {} launches", moves.launches);
        assert_eq!(of(Goes::All).count(), l.geom.attention.len());
        let state = slab.address() + l.weight_bytes..slab.address() + l.state_end;
        let here = |name: &str| l.fields.get(name).map(|f| slab.address() + f.offset..slab.address() + f.offset + f.bytes);
        let written_by_the_host: Vec<Range<u64>> = inputs.iter().filter_map(|n| here(n)).collect();
        for (kind, uses) in kinds.iter().enumerate() {
            // (what the block of the other kind left, or that of the one there is)
            let before = &moves.carried[(kind + 1) % kinds.len()];
            let mut there: Vec<Range<u64>> = before.iter().map(|c| c.to.clone()).chain(written_by_the_host.iter().cloned()).collect();
            for (n, [reads, writes]) in uses.iter().enumerate() {
                for r in reads.iter().filter(|r| state.contains(&r.start)) {
                    let name = || l.fields.iter().find(|(_, f)| f.offset <= r.start - slab.address() && r.start - slab.address() < f.offset + f.bytes).map(|f| f.0.clone());
                    assert!(there.iter().any(|t| t.start <= r.start && r.start < t.end) || writes.iter().any(|t| t.start <= r.start && r.start < t.end), "launch {n} of a block of kind {kind} reads {:?}, which nobody left", name());
                }
                there.extend(writes.iter().cloned());
            }
        }
    }

    fn tile(l: &Layout, slab: Span, lib: &mut step::Library, g: &crate::synapse::graph::GraphBuilder, views: impl Fn(&mut layout::Views<'_>), odd: bool) -> Vec<step::Section> {
        let mut v = l.bind(slab, 512, odd).unwrap();
        v.attention = Attention::Full;
        views(&mut v);
        let mut parts = step::lower(g, v, lib, Path::new(""), false).unwrap();
        parts.truncate(parts.len() - step::draft_sections(&l.geom, 512).len());
        parts
    }

    #[test]
    fn a_tile_of_the_mixture_hands_on_all_that_the_next_one_reads() {
        for fp8 in [false, true] {
            let (gs, l) = tests::load_35b(fp8, CTX, true).unwrap();
            let slab = Arena::hbm(BASE, l.bytes).unwrap().backing();
            let mut lib = step::Library::unread();
            lib.route_into(routes::Routes::new(Arena::hbm(BASE + (100 << 30), routes::ROUTE_ARENA).unwrap().backing()));
            let g = &gs.iter().find(|g| g.0 == 512).unwrap().1;
            let [a, b] = [false, true].map(|odd| tile(&l, slab, &mut lib, g, |_| {}, odd));
            let blocks = Blocks::tiles(&lib, [&a, &b]).unwrap();
            assert_eq!(blocks.rows(), 512);
            hands_on_all(&l, slab, &blocks, &["ids", "cursor", super::super::runtime::TILE_ROWS]);
        }
    }

    #[test]
    fn a_pair_of_tiles_hands_on_all_that_the_next_one_reads() {
        let (spec, _) = tests::model(true);
        let gs = drafter_graphs(&spec, &tests::dflash2_27b(CTX), CTX);
        let l = Layout::plan_ctx(&gs, true, CTX, false).unwrap();
        assert!(super::super::runtime::tall_pairs(&l));
        let slab = Arena::hbm(BASE, l.bytes).unwrap().backing();
        let mut sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap();
        let local = sram.persistent(layout::Local::bytes(true, l.half_attention()), 128).unwrap();
        let scores = sram.persistent(step::pages::score_sram(l.geom.heads()), 128).unwrap();
        let mut lib = step::Library::unread();
        let g = &gs.iter().find(|g| g.0 == 512).unwrap().1;
        let [a, b] = [false, true].map(|odd| {
            let mut v = l.bind(slab, 512, false).unwrap();
            (v.pair, v.odd) = (true, odd);
            v.local = (!odd).then(|| layout::Local::new(local, true, l.half_attention(), &l.geom).unwrap().rows(512).unwrap());
            let mut parts = step::lower(g, v, &mut lib, Path::new(""), false).unwrap();
            if step::pages::tall_glue() && l.half_attention() {
                let calls = step::pages::glue(&l, v, &mut lib, Path::new(""), Some(scores)).unwrap();
                step::tall::attach(&mut parts, calls).unwrap();
            }
            parts
        });
        let caches = |layer: usize| -> Result<Vec<Range<u64>>> {
            Ok(["kcache", "vcache"].iter().map(|kind| {
                let f = &l.fields[&format!("L{layer}_{kind}")];
                slab.address() + f.offset..slab.address() + f.offset + f.bytes
            }).collect())
        };
        let mut uses = vec![];
        for stage in step::tall::plan_for(a, b, false).unwrap() {
            uses.extend(stage.uses(&lib, 1, caches).unwrap());
        }
        uses.truncate(uses.len() - 2);
        hands_on_all(&l, slab, &Blocks::Pairs(uses), &["ids", "cursor", super::super::runtime::TILE_ROWS, "#late.ids", "#late.cursor", super::super::runtime::LATE_ROWS]);
    }

    #[test]
    fn cards_share_whole_pairs_of_tiles_in_front_of_the_last_row() {
        assert_eq!([0, 2048, 2049, 8192, 8193, 125_000].map(|n| shared(n, 131_072, true)), [0, 0, 2048, 7168, 8192, 124_928]);
        assert_eq!((shared(9000, 4096, true), shared(125_000, 131_072, false)), (4096, 0));
    }
}
