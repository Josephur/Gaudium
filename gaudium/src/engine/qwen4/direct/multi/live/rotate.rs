//! Prompt blocks in rotation over several cards ([`crate::engine::multi_card::relay`]): what a block of
//! this family leaves for the next one is what [`settle`] copies behind it, and the rows it appended to
//! the caches.
use super::super::super::planner::Layout;
use super::super::block::Step;
use super::speculate::Device;
use super::*;
use crate::engine::multi_card::{relay::*, rotation::*, Together};
use std::ops::Range;

/// What a block writes and reads outside its workspace, launch by launch. An attention core reads the
/// caches that the program in front of it wrote.
pub(super) fn uses<'s>(model: Span, layout: &Layout, steps: impl Iterator<Item = (&'s Step, usize)>) -> Result<Vec<Uses>> {
    let own = model.subspan(layout.weights, layout.own_bytes())?;
    let own = own.address()..own.address() + own.bytes();
    let caches: Vec<_> = layout.row_caches().iter().map(|&(at, n)| model.address() + at..model.address() + at + n).collect();
    let mut out = Vec::new();
    let mut written = Vec::new();
    for (step, launches) in steps {
        let mut all: Uses = Default::default();
        match step {
            Step::Core { .. } => all[0].clone_from(&written),
            Step::Program { ops, .. } => {
                // (a routed product touches the experts' workspace and weights alone)
                for op in ops.iter().filter(|op| !matches!(op, Work::Routed(..))) {
                    for (all, own_part) in all.iter_mut().zip(op.operands()) {
                        all.extend(own_part.into_iter().filter(|r| r.start < own.end && own.start < r.end));
                    }
                }
                let now: Vec<_> = caches.iter().filter(|c| all[1].iter().any(|w| w.start < c.end && c.start < w.end)).cloned().collect();
                if !now.is_empty() {
                    written = now;
                }
            }
        }
        out.extend(std::iter::repeat_n(all, launches));
    }
    Ok(out)
}

/// What a block leaves for the next one, in a model at `model`.
// TODO(rusty-bends-overhaul): these are all bytes behind the weights that a block at slot 0 reads
// before it writes them, but for its step inputs.
fn leaves(model: Span, layout: &Layout, [heads, max_ctx, rows]: [u64; 3], drafter: Option<Range<u64>>) -> Result<Leaves> {
    let at = |offset: u64, bytes: u64| model.address() + offset..model.address() + offset + bytes;
    let layer = |offset: u64| layout.layer_at(offset).map_or("?".into(), |l| l.to_string());
    let mut carried = Vec::new();
    for c in layout.commits(0)?.into_iter().chain(layout.chunk_commits()?) {
        let name = format!("the state of layer {}", layer(c.from));
        carried.extend((0..c.rows).map(|r| r * c.pitch).map(|r| (Carried { goes: Goes::Next, from: at(c.from + r, c.bytes), to: at(c.to + r, c.bytes) }, name.clone())));
    }
    carried.extend(layout.row_caches().into_iter().map(|(offset, bytes)| (Carried { goes: Goes::All, from: at(offset, bytes), to: at(offset, bytes) }, format!("the K/V rows of layer {}", layer(offset)))));
    Ok(Leaves { what: "Qwen4 Direct", rows, carried: vec![carried], saved: kept::saved_rows(model, layout, heads, max_ctx)?, drafter: drafter.into_iter().collect() })
}

/// The card's part in the prompts all cards read, of a load with these `uses` of a block.
pub(super) fn open(group: &Group, model: Span, layout: &Layout, shape: [u64; 3], uses: &[Uses], drafter: Option<Range<u64>>) -> Result<Relay> {
    Relay::open(group, leaves(model, layout, shape, drafter)?, &[uses.to_vec()])
}

/// The blocks of a prompt on a lane of this card.
struct Blocks<'r, 's, 'a, 'b> {
    session: &'r mut Session<'a, 'b>,
    lane: &'r mut Lane,
    draft: Option<&'s Device>,
    areas: Vec<ResidentBuffer>,
}

impl Reader for Blocks<'_, '_, '_, '_> {
    type Card<'c> = Card<'c> where Self: 'c;

    fn card(&mut self) -> Card<'_> {
        Card { session: self.session.s, areas: &self.areas }
    }

    fn skip(&mut self, block: &[i32]) -> Result<()> {
        self.lane.ctx.advance(block);
        self.lane.pos += block.len();
        Ok(())
    }

    fn read(&mut self, block: &[i32], next: Option<[&[i32]; 2]>, turn: &mut Turn<'_>, stop: &dyn Fn() -> bool) -> Result<bool> {
        let (s, l, rows) = (&mut *self.session, &mut *self.lane, block.len());
        let next = next.map(|[between, tokens]| (between, tokens.to_vec()));
        let Some(read) = s.read_block_in(l, block, next, &stop, Some(turn))? else { return Ok(false) };
        if let Some(draft) = self.draft {
            turn.before_drafter(&mut Card { session: s.s, areas: &self.areas })?;
            draft.propose(s, l, &read, rows, true, true)?;
            turn.behind_drafter(&mut Card { session: s.s, areas: &self.areas })?;
        }
        drop(read);
        l.advance(block, rows)?;
        s.settle(l, rows)?;
        s.live.prefill_progress(l.pos as u64);
        Ok(true)
    }
}

impl Session<'_, '_> {
    /// Reads `tokens`, whole blocks from the lane's cursor on, together with the other cards
    /// ([`Relay::read`]). `draft`: the drafter, if it reads them too.
    // TODO(rusty-bends-overhaul): the lane goes on only on the card that has the state and the rows of
    // all blocks.
    pub(super) fn read_together(&mut self, l: &mut Lane, tokens: &[i32], draft: Option<&Device>, who: Together, cancelled: &impl Fn() -> bool, progress: &impl Fn(usize) -> Result<bool>) -> Result<Read> {
        if !l.settled() {
            return Err("cards read blocks together from a settled state".into());
        }
        let mut relay = self.rotate.take().ok_or("this card reads alone")?;
        let mut areas = vec![self.buf.model];
        if let Some(draft) = draft {
            areas.push(draft.state()?.0);
        }
        let asked = Asked { tokens, first: l.pos, drafts: draft.map(|_| l.pos), who };
        let done = relay.read(&mut Blocks { session: self, lane: l, draft, areas }, &asked, cancelled, progress);
        self.rotate = Some(relay);
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::{block::Plan, offline};
    use crate::engine::multi_card::relay::Moves;

    /// Everything a block reads of the lane before it writes it is handed on by the block before, or
    /// is one of the few lines the host writes for every block.
    #[test]
    fn a_block_gets_all_it_reads_of_the_blocks_before_it() {
        const CTX: u64 = 32_768;
        let spec = crate::engine::qwen4::tests::spec_35b();
        let tile = RowsPlan::build_wide_prompt_ctx(&spec, 512, CTX).unwrap();
        let block = Plan::new(&tile, 4).unwrap();
        let desk = offline::Desk::new(&tile, block.bytes).unwrap();
        let (steps, _) = block.lower(desk.model, desk.scratch, desk.words, desk.routes).unwrap();
        let uses = uses(desk.model, &tile.layout, steps.iter().map(|s| (s, 1))).unwrap();
        assert_eq!(uses.len(), steps.len());
        let moves = Moves::new(&leaves(desk.model, &tile.layout, [spec.n_kv_heads, CTX, 2048], None).unwrap(), std::slice::from_ref(&uses)).unwrap();
        let of = |goes: Goes| moves.moves.iter().enumerate().filter(move |(_, m)| m.goes == goes);
        // one set of rows for each attention layer, in the order of the layers
        assert_eq!(of(Goes::All).count(), LAYERS / 4);
        // (a block runs no attention core in the last layer: its rows are for the step behind it)
        let inside = || moves.moves.iter().filter(|m| m.before < steps.len());
        assert_eq!(inside().count() + 1, moves.moves.len());
        assert!(inside().all(|m| m.before <= m.after), "a block takes what it hands on before it changes it");
        // (the next card's layer starts soon after this one's: the lag is a small part of a block)
        let lag = inside().map(|m| m.after - m.before).max().unwrap();
        assert!(lag * 8 < steps.len(), "{lag} of {} launches", steps.len());
        let bytes = |goes| of(goes).map(|(i, _)| moves.bytes[i]).sum::<usize>();
        let pieces = |goes| of(goes).map(|(i, _)| moves.leaves(i, 0).unwrap().len()).sum::<usize>();
        println!("pieces: states {}, rows {}", pieces(Goes::Next), pieces(Goes::All));
        println!("states {} B in {}, rows {} B in {}, lag {lag} of {}", bytes(Goes::Next), of(Goes::Next).count(), bytes(Goes::All), of(Goes::All).count(), steps.len());
        for (m, at) in moves.moves.iter().enumerate() {
            for pos in [0, 2048, 4096 + 128, CTX - 2048] {
                let [from, to] = [moves.leaves(m, pos).unwrap(), moves.arrives(m, pos).unwrap()];
                assert!(from.iter().map(|r| r.end - r.start).eq(to.iter().map(|r| r.end - r.start)));
                assert_eq!(at.goes == Goes::All, from == to);
            }
        }
        // nothing else crosses: what the block reads first and never wrote
        let mut there: Vec<Range<u64>> = moves.carried[0].iter().map(|c| c.to.clone()).collect();
        let mut missing = BTreeSet::new();
        for [reads, writes] in &uses {
            for r in reads {
                // (a kernel's buffer can be a whole ring of which it reads the first row)
                if !there.iter().any(|t| t.start <= r.start && r.start < t.end) {
                    missing.insert((r.start - desk.model.address(), r.end - r.start));
                }
            }
            there.extend(writes.iter().cloned());
        }
        assert!(missing.iter().all(|&(at, bytes)| at >= tile.layout.weights + tile.layout.kv + tile.layout.recurrent && bytes <= 4 * CACHE_LINE), "{missing:?}");
    }
}
