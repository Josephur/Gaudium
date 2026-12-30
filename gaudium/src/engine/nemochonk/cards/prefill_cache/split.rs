//! Mixers of a tile wider than 1,024 rows whose programs run once for each piece of it
//! ([`MixerSplit`](super::MixerSplit)). A loop copies a piece to fixed buffers, runs its body and
//! copies the result back.
use super::layout::{
    NextReadSpec, PlannedPrefillDag, PlannedSplitLoop, PrefillCtrlLayout,
    PrefillDagKind, PrefillProgramKey, SplitCopySpec,
};
use super::options::PrefillOptions;
use super::plan_dsa::emit_sparse_mqa_mixer_chunk;
use super::plan_gdp::emit_gdp_mixer_chunk;
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::{MixerInput, PinnedLauncher};
use crate::engine::nemochonk::cards::direct_stage::{ScratchBump, PREFILL_MIXER_CHUNK_ROWS as PIECE_ROWS};
use crate::engine::nemochonk::cards::stage_loader::{GdpWeightsPlan, SparseMqaWeightsPlan, StageBlockPlan};
use crate::engine::nemochonk::recurrent::{GdpGeometry, GDP_DV};
use crate::engine::nemochonk::sparse::DsaGeometry;
use crate::engine::nemochonk::spec::DsaSharing;
use crate::engine::nemochonk::state::{BoundGdpBlock, BoundSparseBlock};
use g2cf_exec::{arena::Span, tpc::Element};

type OnPinned<'a> = &'a mut dyn FnMut(&Pinned) -> Result<(), String>;

/// The tile a mixer runs on, in whole pieces of 1,024 rows.
#[derive(Clone, Copy)]
pub(super) struct Tile<'a> {
    pub ctrl: &'a PrefillCtrlLayout,
    pub key: PrefillProgramKey,
    pub options: PrefillOptions,
    pub d: u32,
    pub s: u32,
    pub pieces: u32,
    pub norm_eps: f32,
    pub max_forget: f32,
    pub arena_base: Span,
    pub sram: Option<Span>,
    pub block_in: Span,
    pub post_mixer: Span,
}

impl Tile<'_> {
    fn stream_row_bytes(&self) -> u64 {
        u64::from(self.d) * u64::from(self.s) * 2
    }

    // TODO(proof #1217): the pieces of a buffer are equal, disjoint and cover it.
    fn piece(&self, full: Span, i: u32) -> Result<Span, String> {
        let (n, bytes) = (u64::from(self.pieces), full.bytes());
        if i >= self.pieces || !bytes.is_multiple_of(n) {
            return Err(format!("internal: no piece {i} of {n} in {bytes} bytes"));
        }
        full.subspan(u64::from(i) * (bytes / n), bytes / n).map_err(|e| e.to_string())
    }
}

/// A buffer of the whole tile and the one that holds a piece of it inside the loop.
#[derive(Clone, Copy)]
struct Staged {
    full: Span,
    piece: Span,
    kind: Element,
}

const fn staged(full: Span, piece: Span, kind: Element) -> Staged {
    Staged { full, piece, kind }
}

/// `body` once for each piece. With `cursor` the position the kernels read moves with the pieces and
/// is back at the start of the tile afterwards.
// TODO(proof #1217): pass i reads piece i of every input, writes piece i of every output and
// sees position cursor + i * 1024; after the last pass the cursor is the one the tile started with.
fn split_loop(tile: &Tile, into: &[Staged], out: &[Staged], cursor: bool, body: Vec<PlannedPrefillDag>) -> Result<PlannedPrefillDag, String> {
    let line = |i: u32| SplitCopySpec { src: tile.ctrl.s_chunk_cur_lines[i as usize], dst: tile.ctrl.s_cur_line, kind: Element::F32 };
    let (mut before, mut after) = (Vec::new(), Vec::new());
    for i in 0..tile.pieces {
        let load = |s: &Staged| Ok(SplitCopySpec { src: tile.piece(s.full, i)?, dst: s.piece, kind: s.kind });
        let store = |s: &Staged| Ok(SplitCopySpec { src: s.piece, dst: tile.piece(s.full, i)?, kind: s.kind });
        let mut loads = into.iter().map(load).collect::<Result<Vec<_>, String>>()?;
        let mut stores = out.iter().map(store).collect::<Result<Vec<_>, String>>()?;
        if cursor {
            loads.push(line(i));
            stores.extend((i + 1 == tile.pieces).then(|| line(0)));
        }
        for copy in loads.iter().chain(&stores) {
            copy.to_node()?;
        }
        before.push(loads);
        after.push(stores);
    }
    let l = PlannedSplitLoop { #[cfg(test)] chunks: tile.pieces, per_chunk_in_copies: before, body, per_chunk_out_copies: after };
    Ok(PlannedPrefillDag::of(PrefillDagKind::SplitLoop(l), Vec::new(), Vec::new()))
}

/// Where a loop over whole mixers and dense layers keeps the piece it works on.
#[derive(Clone, Copy)]
pub(super) struct Staging {
    streams_in: Span,
    streams_out: Span,
    positions: Span,
    pub work: Span,
}

impl Staging {
    // TODO(proof #1217): the parts are disjoint and inside `block_work`.
    pub(super) fn take(block_work: Span, d: u32, s: u32, topk: u32) -> Result<Self, String> {
        let mut sc = ScratchBump::new(block_work);
        Ok(Self {
            streams_in: sc.take(d * s, PIECE_ROWS, 2)?,
            streams_out: sc.take(d * s, PIECE_ROWS, 2)?,
            positions: sc.take(topk, PIECE_ROWS, 4)?,
            work: sc.remaining_span()?,
        })
    }

    /// A layer that reads the streams `from` and writes them `to`. `body` gets the buffers of a piece.
    pub(super) fn stream_loop(
        &self,
        tile: &Tile,
        [from, to]: [Span; 2],
        body: impl FnOnce([Span; 2], Span) -> Result<Vec<PlannedPrefillDag>, String>,
    ) -> Result<PlannedPrefillDag, String> {
        let body = body([self.streams_in, self.streams_out], self.work)?;
        let (load, store) = (staged(from, self.streams_in, Element::Bf16), staged(to, self.streams_out, Element::Bf16));
        split_loop(tile, &[load], &[store], false, body)
    }
}

/// A recurrent mixer as a loop. `input` are buffers for the rows of a piece.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_gdp_loop(
    launcher: &dyn PinnedLauncher,
    tile: &Tile,
    block: &StageBlockPlan,
    gp: &GdpWeightsPlan,
    state: BoundGdpBlock,
    geom: GdpGeometry,
    staging: &Staging,
    gdp_sram: Option<Span>,
    input: MixerInput,
    dags: &mut Vec<PlannedPrefillDag>,
    mut on_pinned: OnPinned,
) -> Result<(), String> {
    let gw = gp.bind(tile.arena_base.subspan(block.mixer_slice.offset, gp.total_bytes).map_err(|e| e.to_string())?)?;
    let key = tile.key;
    let done = staging.stream_loop(tile, [tile.block_in, tile.post_mixer], |[from, to], work| {
        let mut body = Vec::new();
        let (parity, conv) = emit_gdp_mixer_chunk(
            launcher, gp, &gw, state, geom, tile.ctrl, tile.d, tile.s, geom.heads, geom.conv_channels,
            geom.heads * GDP_DV, PIECE_ROWS, key.state_parity, key.conv_slot_in, tile.norm_eps, tile.max_forget, from,
            to, work, gdp_sram, input, false, NextReadSpec::None, tile.options.head_pingpong, &mut body, &mut on_pinned,
        )?;
        same_state(block, state, key, parity.into(), conv)?;
        Ok(body)
    })?;
    dags.push(done);
    Ok(())
}

/// A pass must leave the recurrent state where the next one, with the same addresses, looks for it.
// TODO(proof #1217): 1,024 rows advance the state by a multiple of its slots, and an even
// number of waves ends in the convolution slot the first one read.
fn same_state(block: &StageBlockPlan, state: BoundGdpBlock, key: PrefillProgramKey, parity: u32, conv: u32) -> Result<(), String> {
    let first = u32::from(key.state_parity) % state.slots;
    if parity % state.slots != first || (state.conv_side() > 0 && conv != key.conv_slot_in) {
        return Err(format!(
            "block {} cannot run in a loop: 1,024 rows move its state from slot {first} to {parity} of {} and its convolution from {} to {conv}",
            block.block_idx, state.slots, key.conv_slot_in
        ));
    }
    Ok(())
}

/// A sparse attention mixer as a loop. `input` are buffers for the rows of a piece.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_sparse_loop(
    launcher: &dyn PinnedLauncher,
    tile: &Tile,
    block: &StageBlockPlan,
    sp: &SparseMqaWeightsPlan,
    state: BoundSparseBlock,
    geom: DsaGeometry,
    staging: &Staging,
    positions: Span,
    input: MixerInput,
    dags: &mut Vec<PlannedPrefillDag>,
    mut on_pinned: OnPinned,
) -> Result<(), String> {
    let sw = sp.bind(tile.arena_base.subspan(block.mixer_slice.offset, sp.total_bytes).map_err(|e| e.to_string())?)?;
    let shared = matches!(state.sharing, DsaSharing::Shared);
    let mut body = Vec::new();
    emit_sparse_mqa_mixer_chunk(
        launcher, sp, &sw, tile.sram, state.cache, shared, tile.key.ctx_bucket.min(state.cache.max_len), geom,
        tile.options, tile.ctrl, tile.d, tile.s, geom.q_heads, PIECE_ROWS, 0, tile.norm_eps,
        tile.max_forget, u64::from(tile.d) * 2, tile.stream_row_bytes(),
        sw.mixer_read_logit.ok_or("trunk Sparse MQA missing mixer_read_logit")?,
        sw.mixer_write_logit.ok_or("trunk Sparse MQA missing mixer_write_logit")?,
        sw.mixer_retention_logit.ok_or("trunk Sparse MQA missing mixer_retention_logit")?,
        staging.streams_in, staging.streams_out, staging.work, staging.positions, input, false, NextReadSpec::None,
        &mut body, &mut on_pinned,
    )?;
    let mut into = vec![staged(tile.block_in, staging.streams_in, Element::Bf16)];
    let mut out = vec![staged(tile.post_mixer, staging.streams_out, Element::Bf16)];
    if shared { &mut into } else { &mut out }.push(staged(positions, staging.positions, Element::F32));
    dags.push(split_loop(tile, &into, &out, true, body)?);
    Ok(())
}
