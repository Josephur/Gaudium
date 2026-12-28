//! Prompts read together by several cards ([`crate::engine::multi_card::relay`]): a block is a pair of
//! 512-row tiles, and leaves the rings of the sliding window and its rows of the full-attention layers.
use super::{
    layout::ModelLayout,
    prompt::{state, TILE},
    runtime::{pair_group, ResidentModel, Stream},
    spec::{pf_context_update, pf_context_update_b},
    Result, N_LAYERS, PREFILL_ROWS,
};
use crate::engine::multi_card::{relay::*, rotation::Uses, Together};
use g2cf_exec::runtime::dag::ResidentBuffer;

/// The caches each stage of a prompt pair reads and writes.
fn uses(layout: &ModelLayout) -> Vec<Uses> {
    let rows = |layer: Option<usize>| {
        let caches = layer.into_iter().flat_map(|l| [layout.layers[l].k_cache, layout.layers[l].v_cache]);
        caches.map(|s| s.address()..s.address() + s.bytes()).collect::<Vec<_>>()
    };
    let program = |streams: [Stream; 2]| -> Uses {
        let [a, b] = streams.map(Stream::rows);
        [0, 1].map(|i| [rows(a[i]), rows(b[i])].concat())
    };
    let mut all: Vec<Uses> = vec![Default::default(); 2];
    for g in 0..N_LAYERS / 4 {
        let [first @ .., last] = pair_group(g).map(program);
        let pages: Uses = [rows(Some(4 * g + 3)), vec![]];
        all.extend(first);
        all.extend([pages.clone(), last, pages]);
    }
    all.push(Default::default());
    all
}

fn leaves(layout: &ModelLayout) -> Result<Leaves> {
    let parts: Vec<_> = layout.layers.iter().enumerate().flat_map(|(l, s)| [(s.k_cache, l), (s.v_cache, l)]).collect();
    Ok(Leaves::of(&state(layout), TILE as u64, &parts)?)
}

/// Joins the other cards of `group`, once every part of the load is there. Waits for all of them.
pub(super) fn join(resident: &mut ResidentModel, group: &Group) -> Result<()> {
    if !resident.has_prefill_pair() {
        return Err("cards read prompts together in pairs of tiles, and this load has none".into());
    }
    resident.relay = Some(Relay::open(group, leaves(&resident.layout)?, &[uses(&resident.layout)])?);
    Ok(())
}

/// The blocks of a prompt on this card.
struct Pairs<'r> {
    resident: &'r mut ResidentModel,
    areas: [ResidentBuffer; 1],
    pos: usize,
}

impl Reader for Pairs<'_> {
    type Card<'c> = Card<'c> where Self: 'c;

    fn card(&mut self) -> Card<'_> {
        Card { session: &mut self.resident.session, areas: &self.areas }
    }

    fn skip(&mut self, block: &[i32]) -> Result<()> {
        self.pos += block.len();
        Ok(())
    }

    fn read(&mut self, block: &[i32], _: Option<[&[i32]; 2]>, turn: &mut Turn<'_>, stop: &dyn Fn() -> bool) -> Result<bool> {
        if stop() {
            return Ok(false);
        }
        let (a, b) = block.split_at(PREFILL_ROWS as usize);
        let tile = |ids: &[i32]| -> Result<[u32; PREFILL_ROWS as usize]> { Ok(ids.iter().map(|&t| t as u32).collect::<Vec<_>>().try_into().map_err(|_| "a block is two whole tiles")?) };
        self.resident.prefill_pair_tiles(&tile(a)?, &tile(b)?, self.pos as u32, Some(&mut *turn))?;
        if turn.drafts() {
            turn.before_drafter(&mut self.card())?;
            pf_context_update(self.resident)?;
            pf_context_update_b(self.resident)?;
            turn.behind_drafter(&mut self.card())?;
        }
        self.pos += block.len();
        Ok(true)
    }
}

/// The rows of a prompt of `len` tokens that cards read together: its whole pairs, but for the row whose
/// scores are read. Every card counts the same.
// TODO(rusty-bends-overhaul): they end at a position the prefix table keeps, in front of the last row and
// inside the caches.
fn shared(len: usize, max_kv: usize) -> usize {
    let rows = len.saturating_sub(1).min(max_kv) / TILE * TILE;
    if rows >= 2 * TILE { rows } else { 0 }
}

/// Reads the blocks of `ids`, whose first row is on no card yet, with the others ([`Relay::read`]).
pub(super) fn read(resident: &mut ResidentModel, ids: &[i32], who: Together, cancelled: &dyn Fn() -> bool, progress: &dyn Fn(usize)) -> Result<Read> {
    let tokens = &ids[..shared(ids.len(), resident.layout.max_kv_tokens() as usize)];
    let Some(mut relay) = resident.relay.take().filter(|_| !tokens.is_empty()) else {
        return Ok(if who.goes_on { Read::Alone } else { Read::Elsewhere });
    };
    let drafts = resident.draft_dags.is_some().then_some(0);
    let areas = [resident.hbm];
    let progress = |rows: usize| -> Result<bool> {
        progress(rows);
        Ok(cancelled())
    };
    let done = relay.read(&mut Pairs { resident: &mut *resident, areas, pos: 0 }, &Asked { tokens, first: 0, drafts, who }, cancelled, &progress);
    resident.relay = Some(relay);
    done
}

#[cfg(test)]
mod tests {
    use super::super::layout::{Drafter, WeightMode};
    use super::*;
    use crate::engine::multi_card::rotation::Goes;

    #[test]
    fn a_pair_hands_on_the_whole_state_and_the_next_card_starts_soon() {
        for (mode, drafter) in [(WeightMode::Bf16, Drafter::Absent), (WeightMode::Fp8, Drafter::Fp8)] {
            let bytes = ModelLayout::required_hbm_bytes_for_ctx(drafter, mode, None, 65_536);
            let l = ModelLayout::build_for_ctx(0x1001_6000_8000_0000, bytes, drafter, mode, None, 65_536).unwrap();
            let (leaves, uses) = (leaves(&l).unwrap(), uses(&l));
            assert_eq!((uses.len(), leaves.drafter.len()), (super::super::runtime::PAIR_STAGES, usize::from(drafter.present())));
            let moves = Moves::new(&leaves, &[uses]).unwrap();
            let of = |goes| moves.moves.iter().filter(move |m| m.goes == goes);
            assert_eq!((of(Goes::Next).count(), of(Goes::All).count()), (39, 13));
            // a window layer's ring crosses between the programs of its attention
            assert!(of(Goes::Next).all(|m| m.after == m.before + 1), "{:?}", moves.moves);
            // the rows of the others come in front of the first pages, and go behind the program with tile B's
            assert!(of(Goes::All).all(|m| m.after == m.before + 1), "{:?}", moves.moves);
            let rings: usize = moves.moves.iter().zip(&moves.bytes).filter(|(m, _)| m.goes == Goes::Next).map(|(_, b)| b).sum();
            assert_eq!(rings as u64, l.rings[0].bytes());
        }
    }

    #[test]
    fn every_program_of_a_pair_follows_its_tile() {
        // each tile runs every layer once, in order, and tile B never before tile A
        let mut seen: [Vec<Option<usize>>; 2] = [vec![Some(0)], vec![]];
        for g in 0..N_LAYERS / 4 {
            for streams in pair_group(g) {
                for (seen, s) in seen.iter_mut().zip(streams) {
                    if let Stream::Between(from, to) = s {
                        assert_eq!(from, seen.last().copied().flatten());
                        seen.push(to);
                    }
                }
                assert!(seen[1].len() <= seen[0].len());
            }
        }
        let layers: Vec<_> = (0..N_LAYERS).map(Some).collect();
        assert_eq!(seen[0], [&layers[..], &[None]].concat());
        assert_eq!(seen[1], layers);
    }

    #[test]
    fn cards_share_whole_pairs_in_front_of_the_last_row() {
        assert_eq!([0, 2048, 2049, 8192, 8193, 125_000].map(|n| shared(n, 131_072)), [0, 0, 2048, 7168, 8192, 124_928]);
        assert_eq!(shared(9000, 4096), 4096);
    }
}
